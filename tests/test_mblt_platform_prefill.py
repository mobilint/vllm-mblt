import json
import logging
from types import SimpleNamespace

from vllm_mblt.mblt_platform import (
    MbltPlatform,
    resolve_effective_npu_prefill_chunk_size,
    resolve_encoder_input_tokens_per_step,
    resolve_model_max_batch_size,
    resolve_npu_prefill_chunk_size,
)


def _make_vllm_config(
    npu_prefill_chunk_size,
    *,
    loader_core_mode=None,
    loader_extra_config=None,
    hf_config=None,
    hf_core_mode=None,
    hf_model_type="qwen2",
    max_batch_size=None,
    text_config=None,
    scheduler_max_num_batched_tokens=2048,
    scheduler_max_num_seqs=None,
    scheduler_max_num_partial_prefills=1,
    scheduler_max_long_partial_prefills=1,
    scheduler_long_prefill_token_threshold=0,
):
    if loader_extra_config is None:
        loader_extra_config = {"core_mode": loader_core_mode} if loader_core_mode is not None else {}
    if hf_config is None:
        hf_config = SimpleNamespace(
            model_type=hf_model_type,
            npu_prefill_chunk_size=npu_prefill_chunk_size,
            max_batch_size=max_batch_size,
            text_config=text_config,
            core_mode=hf_core_mode,
        )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(worker_cls=None),
        cache_config=SimpleNamespace(block_size=None, enable_prefix_caching=None),
        scheduler_config=SimpleNamespace(
            chunked_prefill_enabled=False,
            max_num_batched_tokens=scheduler_max_num_batched_tokens,
            max_num_seqs=scheduler_max_num_seqs,
            max_num_partial_prefills=scheduler_max_num_partial_prefills,
            max_long_partial_prefills=scheduler_max_long_partial_prefills,
            long_prefill_token_threshold=scheduler_long_prefill_token_threshold,
        ),
        model_config=SimpleNamespace(hf_config=hf_config),
        load_config=SimpleNamespace(model_loader_extra_config=loader_extra_config),
    )


class _ToDictConfig:
    def __init__(self, values):
        self._values = values

    def to_dict(self):
        return self._values


class TestMbltPlatformPrefill:
    def test_resolves_direct_integer_chunk_size(self) -> None:
        config = _make_vllm_config(192, loader_core_mode="global4")
        assert resolve_npu_prefill_chunk_size(config) == 192

    def test_prefers_loader_core_mode_over_hf_core_mode(self) -> None:
        config = _make_vllm_config({"single": 64, "global4": 256}, loader_core_mode="global4", hf_core_mode="single")
        assert resolve_npu_prefill_chunk_size(config) == 256

    def test_prefers_json_string_loader_core_mode_over_hf_core_mode(self) -> None:
        config = _make_vllm_config(
            {"single": 64, "global4": 256},
            loader_extra_config=json.dumps({"core_mode": "global4"}),
            hf_core_mode="single",
        )
        assert resolve_npu_prefill_chunk_size(config) == 256

    def test_prefers_loader_text_core_mode_for_prefill_chunk_size(self) -> None:
        config = _make_vllm_config(
            {"single": 64, "global4": 256},
            loader_extra_config={"core_mode": "global4", "text_core_mode": "single"},
            hf_model_type="mobilint-qwen3_vl",
        )

        assert resolve_npu_prefill_chunk_size(config) == 64

    def test_platform_uses_loader_text_core_mode_for_scheduler_prefill_limit(self) -> None:
        config = _make_vllm_config(
            {"single": 64, "global4": 256},
            loader_extra_config={"core_mode": "global4", "text_core_mode": "single"},
            hf_model_type="mobilint-qwen3_vl",
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_batched_tokens == 64

    def test_text_only_uses_shared_core_mode_for_scheduler_prefill_limit(self) -> None:
        config = _make_vllm_config(
            {"single": 64, "global4": 96},
            loader_extra_config={"core_mode": "global4", "text_core_mode": "single"},
            hf_model_type="qwen2",
        )

        MbltPlatform.check_and_update_config(config)

        assert resolve_npu_prefill_chunk_size(config) == 96
        assert config.scheduler_config.max_num_batched_tokens == 96

    def test_resolves_json_string_loader_max_batch_size_override(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config=json.dumps({"core_mode": "global4", "max_batch_size": 16}),
            max_batch_size=32,
        )
        assert resolve_model_max_batch_size(config) == 16

    def test_prefers_loader_text_max_batch_size_override(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={"core_mode": "global4", "max_batch_size": 16, "text_max_batch_size": 4},
            hf_model_type="mobilint-qwen3_vl",
            max_batch_size=32,
        )

        assert resolve_model_max_batch_size(config) == 4

    def test_resolves_vlm_text_config_max_batch_size_without_top_level_value(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={},
            hf_model_type="mobilint-qwen3_vl",
            text_config=SimpleNamespace(max_batch_size=16),
        )

        assert resolve_model_max_batch_size(config) == 16

    def test_platform_uses_vlm_text_config_max_batch_size_for_scheduler_limit(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={},
            hf_model_type="mobilint-qwen3_vl",
            text_config=SimpleNamespace(max_batch_size=16),
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_seqs == 16

    def test_resolves_vlm_text_config_prefill_chunk_size_without_top_level_value(self) -> None:
        config = _make_vllm_config(
            None,
            loader_extra_config={},
            hf_model_type="mobilint-qwen3_vl",
            text_config=SimpleNamespace(npu_prefill_chunk_size=32),
        )

        assert resolve_npu_prefill_chunk_size(config) == 32

    def test_resolves_vlm_text_config_core_mode_for_prefill_chunk_size_mapping(self) -> None:
        config = _make_vllm_config(
            None,
            loader_extra_config={},
            hf_model_type="mobilint-qwen3_vl",
            text_config=SimpleNamespace(
                core_mode="single",
                npu_prefill_chunk_size={"single": 32},
            ),
        )

        assert resolve_npu_prefill_chunk_size(config) == 32

    def test_platform_uses_vlm_text_config_prefill_chunk_size_for_scheduler_limit(self) -> None:
        config = _make_vllm_config(
            None,
            loader_extra_config={},
            hf_model_type="mobilint-qwen3_vl",
            text_config=SimpleNamespace(
                max_batch_size=16,
                npu_prefill_chunk_size=32,
            ),
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_batched_tokens == 32 * 16
        assert config.scheduler_config.long_prefill_token_threshold == 32

    def test_resolves_vlm_dict_text_config_prefill_chunk_size_without_top_level_value(self) -> None:
        config = _make_vllm_config(
            None,
            loader_extra_config={},
            hf_config={
                "model_type": "mobilint-qwen3_vl",
                "text_config": {"npu_prefill_chunk_size": 32},
            },
        )

        assert resolve_npu_prefill_chunk_size(config) == 32

    def test_resolves_vlm_dict_text_config_core_mode_for_prefill_chunk_size_mapping(self) -> None:
        config = _make_vllm_config(
            None,
            loader_extra_config={},
            hf_config={
                "model_type": "mobilint-qwen3_vl",
                "text_config": {
                    "core_mode": "single",
                    "npu_prefill_chunk_size": {"single": 32},
                },
            },
        )

        assert resolve_npu_prefill_chunk_size(config) == 32

    def test_resolves_vlm_dict_text_config_max_batch_size_without_top_level_value(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={},
            hf_config={"model_type": "mobilint-qwen3_vl", "text_config": {"max_batch_size": 16}},
        )

        assert resolve_model_max_batch_size(config) == 16

    def test_resolves_vlm_to_dict_text_config_npu_max_batch_size_without_top_level_value(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={},
            hf_config=_ToDictConfig({"model_type": "mobilint-qwen3_vl", "text_config": {"npu_max_batch_size": 16}}),
        )

        assert resolve_model_max_batch_size(config) == 16

    def test_uses_loader_text_core_mode_for_max_batch_size_mapping(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={"core_mode": "global4", "text_core_mode": "single"},
            hf_model_type="mobilint-qwen3_vl",
            max_batch_size={"single": 4, "global4": 16},
        )

        assert resolve_model_max_batch_size(config) == 4

    def test_falls_back_to_shared_core_mode_for_max_batch_size_mapping(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={"core_mode": "global4"},
            max_batch_size={"single": 4, "global4": 16},
        )

        assert resolve_model_max_batch_size(config) == 16

    def test_platform_uses_loader_text_max_batch_size_for_scheduler_limit(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={"core_mode": "global4", "max_batch_size": 16, "text_max_batch_size": 4},
            hf_model_type="mobilint-qwen3_vl",
            max_batch_size=32,
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_seqs == 4

    def test_platform_uses_loader_text_core_mode_for_scheduler_batch_limit(self) -> None:
        config = _make_vllm_config(
            {"global4": 256},
            loader_extra_config={"core_mode": "global4", "text_core_mode": "single"},
            hf_model_type="mobilint-qwen3_vl",
            max_batch_size={"single": 4, "global4": 16},
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_seqs == 4

    def test_text_only_uses_shared_runtime_keys_for_scheduler_batch_limit(self) -> None:
        config = _make_vllm_config(
            {"global4": 96},
            loader_extra_config={"core_mode": "global4", "max_batch_size": 16, "text_max_batch_size": 4},
            hf_model_type="qwen2",
            max_batch_size=32,
        )

        MbltPlatform.check_and_update_config(config)

        assert resolve_model_max_batch_size(config) == 16
        assert config.scheduler_config.max_num_seqs == 16

    def test_text_only_uses_shared_core_mode_for_scheduler_batch_mapping(self) -> None:
        config = _make_vllm_config(
            {"global4": 96},
            loader_extra_config={"core_mode": "global4", "text_core_mode": "single"},
            hf_model_type="qwen2",
            max_batch_size={"single": 4, "global4": 16},
        )

        MbltPlatform.check_and_update_config(config)

        assert resolve_model_max_batch_size(config) == 16
        assert config.scheduler_config.max_num_seqs == 16

    def test_falls_back_to_hf_core_mode(self) -> None:
        config = _make_vllm_config({"single": 64, "global8": 512}, hf_core_mode="global8")
        assert resolve_npu_prefill_chunk_size(config) == 512

    def test_supports_default_fallback_key(self) -> None:
        config = _make_vllm_config({"default": 160}, loader_core_mode="multi")
        assert resolve_npu_prefill_chunk_size(config) == 160

    def test_returns_none_for_missing_core_mode_mapping(self) -> None:
        config = _make_vllm_config({"single": 64}, loader_core_mode="global4")
        assert resolve_npu_prefill_chunk_size(config) is None

    def test_keeps_batch_model_prefill_value(self) -> None:
        config = _make_vllm_config({"single": 256}, hf_core_mode="single", max_batch_size=32)
        assert resolve_effective_npu_prefill_chunk_size(config) == 256

    def test_keeps_non_batch_model_prefill_value(self) -> None:
        config = _make_vllm_config({"single": 256}, hf_core_mode="single")
        assert resolve_effective_npu_prefill_chunk_size(config) == 256

    def test_keeps_non_single_batch_model_prefill_value(self) -> None:
        config = _make_vllm_config({"global4": 256}, loader_core_mode="global4", max_batch_size=32)
        assert resolve_effective_npu_prefill_chunk_size(config) == 256

    def test_platform_sizes_scheduler_prefill_from_batch_model_chunk(self) -> None:
        config = _make_vllm_config({"single": 256}, hf_core_mode="single", max_batch_size=32)
        MbltPlatform.check_and_update_config(config)
        assert config.scheduler_config.chunked_prefill_enabled
        assert config.scheduler_config.max_num_batched_tokens == 256 * 32
        assert config.scheduler_config.max_num_seqs == 32
        assert config.scheduler_config.max_num_partial_prefills == 32
        assert config.scheduler_config.max_long_partial_prefills == 32
        assert config.scheduler_config.long_prefill_token_threshold == 256

    def test_platform_scales_scheduler_prefill_budget_for_batch_model(self) -> None:
        config = _make_vllm_config({"single": 256}, hf_core_mode="single", max_batch_size=16)
        MbltPlatform.check_and_update_config(config)
        assert config.scheduler_config.chunked_prefill_enabled
        assert config.scheduler_config.max_num_batched_tokens == 256 * 16
        assert config.scheduler_config.max_num_seqs == 16
        assert config.scheduler_config.max_num_partial_prefills == 16
        assert config.scheduler_config.max_long_partial_prefills == 16
        assert config.scheduler_config.long_prefill_token_threshold == 256

    def test_platform_keeps_aggregate_budget_and_per_request_worker_cap_for_batch_model(self) -> None:
        config = _make_vllm_config({"single": 256}, hf_core_mode="single", max_batch_size=16)
        MbltPlatform.check_and_update_config(config)
        assert config.scheduler_config.max_num_batched_tokens == 256 * 16
        assert config.scheduler_config.long_prefill_token_threshold == 256

    def test_platform_scales_scheduler_prefill_budget_for_user_seq_limit(self) -> None:
        config = _make_vllm_config(
            {"single": 256},
            hf_core_mode="single",
            max_batch_size=16,
            scheduler_max_num_seqs=8,
        )
        MbltPlatform.check_and_update_config(config)
        assert config.scheduler_config.chunked_prefill_enabled
        assert config.scheduler_config.max_num_batched_tokens == 256 * 8
        assert config.scheduler_config.max_num_seqs == 8
        assert config.scheduler_config.max_num_partial_prefills == 8
        assert config.scheduler_config.max_long_partial_prefills == 8
        assert config.scheduler_config.long_prefill_token_threshold == 256

    def test_platform_overrides_batch_long_prefill_threshold_to_chunk_size(self) -> None:
        config = _make_vllm_config(
            {"single": 256},
            hf_core_mode="single",
            max_batch_size=16,
            scheduler_long_prefill_token_threshold=4096,
        )
        MbltPlatform.check_and_update_config(config)
        assert config.scheduler_config.long_prefill_token_threshold == 256

    def test_platform_warns_when_max_num_seqs_exceeds_model_batch_size(self, caplog) -> None:
        caplog.set_level(logging.WARNING, logger="vllm_mblt.mblt_platform")
        config = _make_vllm_config(
            {"single": 256},
            hf_core_mode="single",
            max_batch_size=32,
            scheduler_max_num_seqs=64,
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_seqs == 32
        assert "Clamping scheduler max_num_seqs from 64 to model-configured max batch size 32." in caplog.text

    def test_platform_keeps_smaller_user_max_num_seqs_without_warning(self, caplog) -> None:
        caplog.set_level(logging.WARNING, logger="vllm_mblt.mblt_platform")
        config = _make_vllm_config(
            {"single": 256},
            hf_core_mode="single",
            max_batch_size=32,
            scheduler_max_num_seqs=8,
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_seqs == 8
        assert "Clamping scheduler max_num_seqs" not in caplog.text

    def test_platform_keeps_equal_user_max_num_seqs_without_warning(self, caplog) -> None:
        caplog.set_level(logging.WARNING, logger="vllm_mblt.mblt_platform")
        config = _make_vllm_config(
            {"single": 256},
            hf_core_mode="single",
            max_batch_size=32,
            scheduler_max_num_seqs=32,
        )

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_seqs == 32
        assert "Clamping scheduler max_num_seqs" not in caplog.text

    def test_auto_core_mode_resolves_the_only_compiled_chunk_size_entry(self) -> None:
        # A batch LLM compiled at a global scheme advertises core_mode "auto"
        # and ships one core-mode entry: the mode it was actually compiled for.
        config = _make_vllm_config({"global8": 512}, hf_core_mode="auto")

        assert resolve_npu_prefill_chunk_size(config) == 512

    def test_auto_core_mode_from_loader_extra_config_resolves_single_entry(self) -> None:
        config = _make_vllm_config({"global8": 512}, loader_core_mode="auto")

        assert resolve_npu_prefill_chunk_size(config) == 512

    def test_auto_core_mode_prefers_an_explicit_default_entry(self) -> None:
        config = _make_vllm_config({"global8": 512, "default": 256}, hf_core_mode="auto")

        assert resolve_npu_prefill_chunk_size(config) == 256

    def test_auto_core_mode_does_not_guess_between_multiple_entries(self, caplog) -> None:
        caplog.set_level(logging.WARNING, logger="vllm_mblt.mblt_platform")
        config = _make_vllm_config({"global8": 512, "single": 128}, hf_core_mode="auto")

        assert resolve_npu_prefill_chunk_size(config) is None
        assert "Could not resolve npu_prefill_chunk_size" in caplog.text

    def test_explicit_core_mode_does_not_borrow_another_modes_chunk_size(self, caplog) -> None:
        caplog.set_level(logging.WARNING, logger="vllm_mblt.mblt_platform")
        config = _make_vllm_config({"global8": 512}, hf_core_mode="global4")

        assert resolve_npu_prefill_chunk_size(config) is None
        assert "Could not resolve npu_prefill_chunk_size" in caplog.text

    def test_auto_core_mode_batch_model_uses_its_only_chunk_entry(self) -> None:
        config = _make_vllm_config({"global8": 256}, hf_core_mode="auto", max_batch_size=16)

        assert resolve_npu_prefill_chunk_size(config) == 256
        assert resolve_effective_npu_prefill_chunk_size(config) == 256

    def test_platform_reports_pin_memory_unavailable(self, monkeypatch) -> None:
        from vllm.utils.platform_utils import is_pin_memory_available

        # The base Platform answers False under WSL for unrelated reasons, so
        # force the non-WSL branch: that is the plain-Linux NPU server, where
        # the base implementation used to answer True and vLLM then built
        # pinned tensors on a host with no NVIDIA driver.
        monkeypatch.setattr("vllm.platforms.interface.in_wsl", lambda: False)
        # is_pin_memory_available() is @cache'd; drop the memoized WSL answer.
        is_pin_memory_available.cache_clear()
        monkeypatch.setattr(
            is_pin_memory_available,
            "cache_clear",
            is_pin_memory_available.cache_clear,
            raising=False,
        )

        try:
            assert MbltPlatform.is_pin_memory_available() is False
            # Also assert through the helper vLLM actually calls, so the
            # override is proven to be wired into current_platform.
            assert is_pin_memory_available() is False
        finally:
            is_pin_memory_available.cache_clear()


class TestMbltPlatformProcessorCache:
    @staticmethod
    def _config(model_type: str, mm_processor_cache_gb: float, max_model_len: int = 65536) -> SimpleNamespace:
        config = _make_vllm_config(None, hf_model_type=model_type)
        config.model_config.multimodal_config = SimpleNamespace(mm_processor_cache_gb=mm_processor_cache_gb)
        config.model_config.max_model_len = max_model_len
        return config

    def test_platform_disables_the_processor_cache_for_qwen3_asr(self) -> None:
        config = self._config("mobilint-qwen3_asr", 4)

        MbltPlatform.check_and_update_config(config)

        assert config.model_config.multimodal_config.mm_processor_cache_gb == 0

    def test_platform_keeps_the_processor_cache_for_other_multimodal_models(self) -> None:
        config = self._config("mobilint-qwen3_vl", 4)

        MbltPlatform.check_and_update_config(config)

        assert config.model_config.multimodal_config.mm_processor_cache_gb == 4

    def test_platform_clamps_max_model_len_only_for_qwen3_asr(self) -> None:
        for model_type, configured, expected in [
            ("mobilint-qwen3_asr", 65536, 2048),
            ("mobilint-qwen3_asr", 1024, 1024),
            ("mobilint-qwen3_vl", 65536, 65536),
            ("qwen2", 65536, 65536),
        ]:
            config = self._config(model_type, 4, max_model_len=configured)

            MbltPlatform.check_and_update_config(config)

            assert config.model_config.max_model_len == expected, model_type


class TestEncoderInputTokensPerStep:
    def _config(self, loader_extra_config):
        config = _make_vllm_config(
            {"auto": 256},
            loader_extra_config=loader_extra_config,
            hf_model_type="mobilint-qwen3_vl",
            max_batch_size=16,
        )
        config.scheduler_config.max_num_encoder_input_tokens = 2048
        return config

    def test_default_keeps_vllm_budget(self, monkeypatch) -> None:
        monkeypatch.delenv("VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP", raising=False)
        config = self._config({})

        assert resolve_encoder_input_tokens_per_step(config) is None
        MbltPlatform.check_and_update_config(config)
        assert config.scheduler_config.max_num_encoder_input_tokens == 2048

    def test_loader_key_limits_encoder_budget(self, monkeypatch) -> None:
        monkeypatch.delenv("VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP", raising=False)
        config = self._config({"encoder_input_tokens_per_step": 1})

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_encoder_input_tokens == 1

    def test_env_wins_over_loader_key(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP", "512")
        config = self._config({"encoder_input_tokens_per_step": 1})

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.max_num_encoder_input_tokens == 512

    def test_platform_installs_mblt_scheduler(self) -> None:
        config = self._config({})
        config.scheduler_config.scheduler_cls = None

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.scheduler_cls == "vllm_mblt.scheduler.MbltScheduler"

    def test_platform_keeps_user_scheduler(self) -> None:
        config = self._config({})
        config.scheduler_config.scheduler_cls = "my.Scheduler"

        MbltPlatform.check_and_update_config(config)

        assert config.scheduler_config.scheduler_cls == "my.Scheduler"

    def test_invalid_value_is_ignored(self, monkeypatch, caplog) -> None:
        monkeypatch.setenv("VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP", "zero")
        config = self._config({"encoder_input_tokens_per_step": "-4"})

        with caplog.at_level(logging.WARNING):
            assert resolve_encoder_input_tokens_per_step(config) is None
        assert "VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP" in caplog.text
        MbltPlatform.check_and_update_config(config)
        assert config.scheduler_config.max_num_encoder_input_tokens == 2048
