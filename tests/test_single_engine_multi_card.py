"""One engine driving several cards: per-card batch sizes and the encoder admission budget in images."""

from types import SimpleNamespace

import pytest

from vllm_mblt.mblt_platform import (
    resolve_encoder_input_tokens_per_step,
    resolve_model_max_batch_size,
    single_engine_card_batch_kwargs,
    single_engine_card_count,
)


def _vlm_config(extra: dict, *, data_parallel_size: int = 1, max_pixels: int | None = 230400) -> SimpleNamespace:
    """A Qwen3-VL Batch16 release: text batch 16 per card, 16-pixel patches merged 2x2."""
    hf_config = SimpleNamespace(
        model_type="mobilint-qwen3_vl",
        text_config={"max_batch_size": 16},
        vision_config={"patch_size": 16, "spatial_merge_size": 2},
    )
    mm_kwargs = {"max_pixels": max_pixels} if max_pixels is not None else {}
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=data_parallel_size, data_parallel_size_local=data_parallel_size
        ),
        model_config=SimpleNamespace(
            hf_config=hf_config, multimodal_config=SimpleNamespace(mm_processor_kwargs=mm_kwargs)
        ),
        load_config=SimpleNamespace(model_loader_extra_config=extra),
    )


def test_a_dev_no_list_takes_the_compiled_batch_per_card() -> None:
    config = _vlm_config({"dev_no": [1, 2, 3]})
    assert single_engine_card_count(config) == 3
    assert resolve_model_max_batch_size(config) == 48
    assert single_engine_card_batch_kwargs(config) == {"text_max_batch_size": 48, "vision_max_batch_size": 3}


def test_one_card_keeps_the_compiled_batch() -> None:
    for extra in ({}, {"dev_no": 1}, {"dev_no": [2]}):
        config = _vlm_config(extra)
        assert single_engine_card_count(config) == 1
        assert resolve_model_max_batch_size(config) == 16
        assert single_engine_card_batch_kwargs(config) == {}


def test_an_explicit_batch_size_is_the_total_across_cards() -> None:
    config = _vlm_config({"dev_no": [1, 2, 3], "text_max_batch_size": 32})
    assert single_engine_card_count(config) == 1
    assert resolve_model_max_batch_size(config) == 32
    assert single_engine_card_batch_kwargs(config) == {}


def test_an_explicit_vision_batch_size_is_kept() -> None:
    config = _vlm_config({"dev_no": [1, 2, 3], "vision_max_batch_size": 1})
    assert single_engine_card_batch_kwargs(config) == {"text_max_batch_size": 48}


@pytest.mark.parametrize("source", ["model_kwargs", "hf_overrides"])
def test_a_batch_size_from_model_kwargs_or_hf_overrides_is_the_total(source: str) -> None:
    config = _vlm_config({"dev_no": [0, 1, 2]})
    setattr(config.model_config, source, {"text_max_batch_size": 16, "vision_max_batch_size": 1})
    assert single_engine_card_count(config) == 1
    assert single_engine_card_batch_kwargs(config) == {}


def test_a_dev_no_list_from_hf_overrides_counts() -> None:
    config = _vlm_config({})
    config.model_config.hf_overrides = {"dev_no": [0, 1]}
    assert single_engine_card_count(config) == 2


def test_data_parallel_gives_each_engine_one_card() -> None:
    config = _vlm_config({"dev_no": [1, 2, 3]}, data_parallel_size=3)
    assert single_engine_card_count(config) == 1
    assert resolve_model_max_batch_size(config) == 16


def test_a_data_parallel_engine_reads_the_recorded_layout() -> None:
    config = _vlm_config({"dev_no": [1, 2, 3]})
    config.additional_config = {"mblt_data_parallel": {"size": 3, "size_local": 3}}
    assert single_engine_card_count(config) == 1


def test_a_scalar_text_dev_no_overrides_the_shared_list() -> None:
    config = _vlm_config({"dev_no": [0, 1, 2], "text_dev_no": 0})
    assert single_engine_card_count(config) == 1
    assert resolve_model_max_batch_size(config) == 16
    assert single_engine_card_batch_kwargs(config) == {}
    assert single_engine_card_count(_vlm_config({"dev_no": 0, "text_dev_no": [0, 1]})) == 2


def test_vision_models_follow_the_vision_placement() -> None:
    assert single_engine_card_batch_kwargs(_vlm_config({"dev_no": [0, 1, 2], "vision_dev_no": 0})) == {
        "text_max_batch_size": 48
    }
    assert single_engine_card_batch_kwargs(_vlm_config({"dev_no": [0, 1, 2], "vision_dev_no": [1, 2]})) == {
        "text_max_batch_size": 48,
        "vision_max_batch_size": 2,
    }


@pytest.mark.parametrize(
    "model_type", ["mobilint-qwen3-eagle3", "mobilint-qwen3_5-dflash", "mobilint-qwen3_moe"]
)
def test_single_sequence_families_keep_one_card(model_type: str) -> None:
    config = _vlm_config({"dev_no": [0, 1, 2]})
    config.model_config.hf_config = SimpleNamespace(model_type=model_type, base_max_batch_size=1, max_batch_size=1)
    assert single_engine_card_count(config) == 1
    assert single_engine_card_batch_kwargs(config) == {}


def test_encoder_images_per_step_sizes_the_budget_from_max_pixels(monkeypatch) -> None:
    for name in ("VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP", "VLLM_MBLT_ENCODER_IMAGES_PER_STEP"):
        monkeypatch.delenv(name, raising=False)
    # 230400 pixels over 32x32-pixel merged patches: at most 225 tokens an image.
    assert resolve_encoder_input_tokens_per_step(_vlm_config({"encoder_images_per_step": 3})) == 675
    monkeypatch.setenv("VLLM_MBLT_ENCODER_IMAGES_PER_STEP", "2")
    assert resolve_encoder_input_tokens_per_step(_vlm_config({"encoder_images_per_step": 3})) == 450


def test_a_token_budget_wins_over_images(monkeypatch) -> None:
    for name in ("VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP", "VLLM_MBLT_ENCODER_IMAGES_PER_STEP"):
        monkeypatch.delenv(name, raising=False)
    config = _vlm_config({"encoder_images_per_step": 3, "encoder_input_tokens_per_step": 1})
    assert resolve_encoder_input_tokens_per_step(config) == 1


@pytest.mark.parametrize("extra", [{"encoder_images_per_step": 3}, {"encoder_images_per_step": "x"}])
def test_images_per_step_without_a_pixel_bound_is_ignored(monkeypatch, extra) -> None:
    for name in ("VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP", "VLLM_MBLT_ENCODER_IMAGES_PER_STEP"):
        monkeypatch.delenv(name, raising=False)
    config = _vlm_config(extra, max_pixels=None if extra["encoder_images_per_step"] == 3 else 230400)
    assert resolve_encoder_input_tokens_per_step(config) is None
