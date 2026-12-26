import json
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import CacheConfig, ParallelConfig, SchedulerConfig, VllmConfig

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.platforms import Platform, PlatformEnum

from vllm_mblt.data_parallel import (
    QBRUNTIME_VISIBLE_DEVICES_ENV,
    collect_placement_kwargs,
    data_parallel_layout,
    export_card_list_for_ranks,
    record_data_parallel_layout,
)

logger = init_logger(f"vllm.{__name__}")

_MULTIMODAL_HF_MODEL_TYPES = frozenset(
    {
        "mobilint-qwen2_vl",
        "mobilint-qwen3_vl",
        "mobilint-qwen3_5",
    }
)
# Qwen3.5 language MXQs keep each sequence's Gated DeltaNet recurrent state and convolution history on the device
# (FixedTailCache buffers next to the KV). The state only moves forward: a cache row can continue from the length it
# was last written at or start over from 0, never resume from a shorter prefix.
_RECURRENT_STATE_HF_MODEL_TYPES = frozenset({"mobilint-qwen3_5", "mobilint-qwen3_5_text"})
# A static Qwen3.5 vision-language release: one image of the compiled size per prompt, at the compiled KV slots.
_QWEN3_5_STATIC_VL_HF_MODEL_TYPE = "mobilint-qwen3_5"
# MoE releases cannot be compiled as batch MXQs, so they serve one sequence at a time.
_MIXTURE_OF_EXPERTS_HF_MODEL_TYPES = frozenset({"mobilint-qwen3_moe"})
# KV capacity (max_cache_size) of the released Qwen3-30B-A3B shared MXQs; the artifact config declares 40960.
# The worker checks the loaded MXQs against max_model_len, so a release compiled smaller still fails at startup.
_MIXTURE_OF_EXPERTS_MAX_MODEL_LEN = 4096
# Qwen3-ASR audio past this token can stall the NPU; the artifact config declares 65536.
_QWEN3_ASR_MAX_MODEL_LEN = 2048
# EAGLE-3 releases run speculative rounds through transformers-mblt, one sequence per base MXQ slot.
_EAGLE3_HF_MODEL_TYPES = frozenset({"mobilint-llama-eagle3", "mobilint-qwen2-eagle3", "mobilint-qwen3-eagle3"})
# DFlash releases pair a target and a block-draft MXQ that hold a single sequence on the NPU.
_DFLASH_HF_MODEL_TYPES = frozenset({"mobilint-qwen3_5-dflash"})
_TRUE_ENV_VALUES = {"1", "true", "TRUE", "True"}
# A batch LLM compiled at a global scheme mixes core modes inside one mxq (the
# collective segments target the cluster GlobalCore, the iterative ones Core0),
# so qbruntime only accepts it under CoreMode.Auto. Such a package declares
# core_mode "auto" and therefore cannot name a key in a core-mode-indexed map
# like npu_prefill_chunk_size.
AUTO_CORE_MODE = "auto"


def _mblt_debug_enabled() -> bool:
    return os.getenv("VLLM_MBLT_DEBUG", "0") in _TRUE_ENV_VALUES


def _coerce_positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            parsed = int(stripped)
            return parsed if parsed > 0 else None
    return None


def _coerce_config_dict(value: object) -> dict | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return None
    return value if isinstance(value, dict) else None


def _get_model_loader_extra_config(vllm_config: "VllmConfig") -> dict | None:
    load_config = getattr(vllm_config, "load_config", None)
    return _coerce_config_dict(getattr(load_config, "model_loader_extra_config", None))


def _get_hf_config(vllm_config: "VllmConfig") -> object:
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "hf_config", None)


MBLT_SCHEDULER_CLS = "vllm_mblt.scheduler.MbltScheduler"
ENCODER_INPUT_TOKENS_PER_STEP_ENV = "VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP"
ENCODER_INPUT_TOKENS_PER_STEP_KEY = "encoder_input_tokens_per_step"
ENCODER_IMAGES_PER_STEP_ENV = "VLLM_MBLT_ENCODER_IMAGES_PER_STEP"
ENCODER_IMAGES_PER_STEP_KEY = "encoder_images_per_step"


def resolve_encoder_input_tokens_per_step(vllm_config: "VllmConfig") -> int | None:
    """Multimodal encoder tokens the scheduler may admit per step, or ``None`` to keep vLLM's default.

    Read from ``VLLM_MBLT_ENCODER_INPUT_TOKENS_PER_STEP``, else from the ``encoder_input_tokens_per_step`` loader
    key. vLLM raises the budget to the largest single item, so ``1`` admits one image per step.

    ``encoder_images_per_step`` (or ``VLLM_MBLT_ENCODER_IMAGES_PER_STEP``) names the budget in images instead:
    one engine that drives N cards encodes up to N images at once, so ``N`` keeps the first answers streaming
    without leaving cards idle. It needs ``--mm-processor-kwargs`` with ``max_pixels``, which bounds the tokens of
    an image; a token budget, when also given, wins.
    """
    images = _encoder_images_per_step_budget(vllm_config)
    value: object = os.environ.get(ENCODER_INPUT_TOKENS_PER_STEP_ENV)
    source = ENCODER_INPUT_TOKENS_PER_STEP_ENV
    if value in (None, ""):
        extra_config = _get_model_loader_extra_config(vllm_config) or {}
        value = extra_config.get(ENCODER_INPUT_TOKENS_PER_STEP_KEY)
        source = ENCODER_INPUT_TOKENS_PER_STEP_KEY
    if value in (None, ""):
        return images
    resolved = _coerce_positive_int(value)
    if resolved is None:
        logger.warning("Ignoring %s=%r: expected a positive integer.", source, value)
    return resolved


def _encoder_images_per_step_budget(vllm_config: "VllmConfig") -> int | None:
    """The token budget for ``encoder_images_per_step`` images, or ``None`` when it is not set or cannot be sized."""
    value: object = os.environ.get(ENCODER_IMAGES_PER_STEP_ENV)
    source = ENCODER_IMAGES_PER_STEP_ENV
    if value in (None, ""):
        value = (_get_model_loader_extra_config(vllm_config) or {}).get(ENCODER_IMAGES_PER_STEP_KEY)
        source = ENCODER_IMAGES_PER_STEP_KEY
    if value in (None, ""):
        return None
    images = _coerce_positive_int(value)
    if images is None:
        logger.warning("Ignoring %s=%r: expected a positive integer.", source, value)
        return None
    tokens = _max_image_tokens(vllm_config)
    if tokens is None:
        logger.warning(
            "Ignoring %s=%r: the tokens of an image are unknown; pass --mm-processor-kwargs with max_pixels "
            "or use encoder_input_tokens_per_step.",
            source,
            value,
        )
        return None
    # Images of up to ``tokens`` each: ``images`` fit, one more does not.
    return images * tokens


def _max_image_tokens(vllm_config: "VllmConfig") -> int | None:
    """Most visual tokens one image can have: ``max_pixels`` over the pixels of one merged patch."""
    model_config = getattr(vllm_config, "model_config", None)
    kwargs = getattr(getattr(model_config, "multimodal_config", None), "mm_processor_kwargs", None)
    if not kwargs:
        kwargs = getattr(model_config, "mm_processor_kwargs", None)
    max_pixels = _coerce_positive_int((kwargs or {}).get("max_pixels"))
    vision_config = getattr(_get_hf_config(vllm_config), "vision_config", None)
    patch = _coerce_positive_int(_get_config_field_value(vision_config, "patch_size"))
    merge = _coerce_positive_int(_get_config_field_value(vision_config, "spatial_merge_size")) or 1
    if max_pixels is None or patch is None:
        return None
    return max(1, max_pixels // (patch * merge) ** 2)


def _to_config_dict(config: object) -> dict | None:
    if isinstance(config, dict):
        return config

    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        try:
            config_dict = to_dict()
        except Exception:
            return None
        return config_dict if isinstance(config_dict, dict) else None

    return None


def _get_config_field_value(config: object, field_name: str) -> object:
    if config is None:
        return None

    if isinstance(config, dict) and field_name in config:
        return config[field_name]

    value = getattr(config, field_name, None)
    if value is not None:
        return value

    config_dict = _to_config_dict(config)
    if isinstance(config_dict, dict) and field_name in config_dict:
        return config_dict[field_name]

    return None


def _is_multimodal_hf_config(hf_config: object) -> bool:
    model_type = _get_config_field_value(hf_config, "model_type")
    return isinstance(model_type, str) and model_type in _MULTIMODAL_HF_MODEL_TYPES


def _is_mixture_of_experts_hf_config(hf_config: object) -> bool:
    return _get_config_field_value(hf_config, "model_type") in _MIXTURE_OF_EXPERTS_HF_MODEL_TYPES


def _is_eagle3_hf_config(hf_config: object) -> bool:
    return _get_config_field_value(hf_config, "model_type") in _EAGLE3_HF_MODEL_TYPES


def _is_dflash_hf_config(hf_config: object) -> bool:
    return _get_config_field_value(hf_config, "model_type") in _DFLASH_HF_MODEL_TYPES


def _round_model_label(hf_config: object) -> str | None:
    """``"EAGLE-3"`` or ``"DFlash"`` for a release served through speculative rounds, else ``None``."""
    if _is_eagle3_hf_config(hf_config):
        return "EAGLE-3"
    if _is_dflash_hf_config(hf_config):
        return "DFlash"
    return None


def _unsupported_round_sampling(params: object, *, seeded: bool = False) -> list[str]:
    """The sampling options a request sets that speculative rounds cannot honor.

    A round samples with temperature, top-k and top-p only and returns no logprobs. EAGLE-3 draws from the global
    torch generator; DFlash takes a per-request generator, so it honors ``seed`` (``seeded``).
    """
    checks = (
        ("logprobs", getattr(params, "logprobs", None) is not None),
        ("prompt_logprobs", getattr(params, "prompt_logprobs", None) is not None),
        ("presence_penalty", getattr(params, "presence_penalty", 0.0) != 0.0),
        ("frequency_penalty", getattr(params, "frequency_penalty", 0.0) != 0.0),
        ("repetition_penalty", getattr(params, "repetition_penalty", 1.0) != 1.0),
        ("min_p", getattr(params, "min_p", 0.0) > 0.0),
        ("min_tokens", getattr(params, "min_tokens", 0) > 0),
        ("seed", not seeded and getattr(params, "seed", None) is not None),
        ("logit_bias", bool(getattr(params, "logit_bias", None))),
        ("allowed_token_ids", getattr(params, "allowed_token_ids", None) is not None),
        ("bad_words", bool(getattr(params, "bad_words", None))),
        ("logits_processors", bool(getattr(params, "logits_processors", None))),
        ("structured_outputs", getattr(params, "structured_outputs", None) is not None),
    )
    return [name for name, is_set in checks if is_set]


def has_recurrent_state(hf_config: object) -> bool:
    """Whether the model's sequences carry an on-device recurrent state that cannot be rewound (Qwen3.5)."""
    return _get_config_field_value(hf_config, "model_type") in _RECURRENT_STATE_HF_MODEL_TYPES


def resolve_qwen3_5_image_slots(hf_config: object) -> tuple[int, int]:
    """``(offset, length)``: the KV slots a static Qwen3.5 release's image placeholders must take.

    The language MXQ bakes the M-RoPE table of that one prompt layout, so the values come from the release's
    ``config.json`` (``static_image_token_offset``, ``static_image_token_length``) as transformers-mblt reads them,
    without loader overrides.
    """
    values = []
    for name, minimum in (("static_image_token_offset", 0), ("static_image_token_length", 1)):
        value = _get_config_field_value(hf_config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(
                f"A static Qwen3.5 release must set {name} in config.json: its language MXQ bakes the M-RoPE table "
                f"of one image layout. Got {value!r}."
            )
        values.append(value)
    return values[0], values[1]


def _is_qwen3_asr_hf_config(hf_config: object) -> bool:
    return _get_config_field_value(hf_config, "model_type") == "mobilint-qwen3_asr"


def _prefer_text_runtime(vllm_config: "VllmConfig") -> bool:
    return _is_multimodal_hf_config(_get_hf_config(vllm_config))


def _resolve_core_mode(vllm_config: "VllmConfig", *, prefer_text_core_mode: bool = False) -> str | None:
    extra_config = _get_model_loader_extra_config(vllm_config)
    if extra_config is not None:
        if prefer_text_core_mode:
            configured_text_core_mode = extra_config.get("text_core_mode")
            if isinstance(configured_text_core_mode, str) and configured_text_core_mode:
                return configured_text_core_mode

        configured_core_mode = extra_config.get("core_mode")
        if isinstance(configured_core_mode, str) and configured_core_mode:
            return configured_core_mode

    if prefer_text_core_mode:
        configured_text_core_mode = _get_text_model_config_value(
            vllm_config,
            "core_mode",
            "text_core_mode",
        )
        if isinstance(configured_text_core_mode, str) and configured_text_core_mode:
            return configured_text_core_mode

    hf_config = _get_hf_config(vllm_config)
    configured_core_mode = getattr(hf_config, "core_mode", None)
    if isinstance(configured_core_mode, str) and configured_core_mode:
        return configured_core_mode

    return None


def _get_model_config_value(vllm_config: "VllmConfig", *field_names: str) -> object:
    hf_config = _get_hf_config(vllm_config)
    if hf_config is None:
        return None

    for field_name in field_names:
        value = _get_config_field_value(hf_config, field_name)
        if value is not None:
            return value

    return None


def _get_text_model_config_value(vllm_config: "VllmConfig", *field_names: str) -> object:
    text_config = _get_config_field_value(_get_hf_config(vllm_config), "text_config")
    if text_config is None:
        return None

    for field_name in field_names:
        value = _get_config_field_value(text_config, field_name)
        if value is not None:
            return value
    return None


def _resolve_model_config_positive_int(
    vllm_config: "VllmConfig",
    raw_value: object,
    *,
    field_name: str,
    prefer_text_core_mode: bool = False,
) -> int | None:
    if raw_value is None:
        return None

    direct_chunk_size = _coerce_positive_int(raw_value)
    if direct_chunk_size is not None:
        return direct_chunk_size

    if not isinstance(raw_value, dict):
        return None

    core_mode = _resolve_core_mode(vllm_config, prefer_text_core_mode=prefer_text_core_mode)
    if core_mode is not None:
        chunk_size = _coerce_positive_int(raw_value.get(core_mode))
        if chunk_size is not None:
            return chunk_size

    for fallback_key in ("default", "DEFAULT"):
        chunk_size = _coerce_positive_int(raw_value.get(fallback_key))
        if chunk_size is not None:
            return chunk_size

    if core_mode is None or core_mode == AUTO_CORE_MODE:
        # "auto" is a real core mode for global-scheme batch artifacts, but it
        # is never a key of a core-mode-indexed map. When the map describes a
        # single compiled mode, that entry is the artifact's own value; falling
        # through to the generic default would silently shrink the prefill
        # chunk size instead.
        usable_entries = {
            str(key): value for key, value in raw_value.items() if _coerce_positive_int(value) is not None
        }
        if len(usable_entries) == 1:
            only_key, only_value = next(iter(usable_entries.items()))
            resolved = _coerce_positive_int(only_value)
            logger.info(
                "Resolved %s=%s from the only core-mode entry %r for core_mode=%s.",
                field_name,
                resolved,
                only_key,
                core_mode,
            )
            return resolved

    logger.warning(
        "Could not resolve %s from model config for core_mode=%s: %r",
        field_name,
        core_mode,
        raw_value,
    )
    return None


def resolve_npu_prefill_chunk_size(vllm_config: "VllmConfig") -> int | None:
    prefer_text_runtime = _prefer_text_runtime(vllm_config)
    if prefer_text_runtime:
        raw_text_chunk_size = _get_text_model_config_value(
            vllm_config,
            "npu_prefill_chunk_size",
        )
        resolved_text_chunk_size = _resolve_model_config_positive_int(
            vllm_config,
            raw_text_chunk_size,
            field_name="text_config.npu_prefill_chunk_size",
            prefer_text_core_mode=True,
        )
        if resolved_text_chunk_size is not None:
            return resolved_text_chunk_size

    raw_chunk_size = _get_model_config_value(vllm_config, "npu_prefill_chunk_size")
    return _resolve_model_config_positive_int(
        vllm_config,
        raw_chunk_size,
        field_name="npu_prefill_chunk_size",
        prefer_text_core_mode=prefer_text_runtime,
    )


def resolve_effective_npu_prefill_chunk_size(vllm_config: "VllmConfig") -> int:
    """The prefill step the scheduler sizes: the artifact's own chunk for its core mode.

    A batch MXQ's chunk is the step it was compiled for (its maxCoreDataLength), so it is
    used as written, not clamped; only an artifact that declares none falls back to 128.
    """
    resolved_chunk_size = resolve_npu_prefill_chunk_size(vllm_config)
    if resolved_chunk_size is None:
        return 128
    return resolved_chunk_size


def resolve_model_max_batch_size(
    vllm_config: "VllmConfig",
    *,
    prefer_text_runtime: bool | None = None,
) -> int | None:
    if prefer_text_runtime is None:
        prefer_text_runtime = _prefer_text_runtime(vllm_config)

    extra_config = _get_model_loader_extra_config(vllm_config)
    if extra_config is not None:
        if prefer_text_runtime:
            text_override = _coerce_positive_int(extra_config.get("text_max_batch_size"))
            if text_override is not None:
                return text_override

        override = _coerce_positive_int(extra_config.get("max_batch_size"))
        if override is not None:
            return override

    if prefer_text_runtime:
        raw_text_max_batch_size = _get_text_model_config_value(
            vllm_config,
            "max_batch_size",
            "npu_max_batch_size",
        )
        resolved_text_max_batch_size = _resolve_model_config_positive_int(
            vllm_config,
            raw_text_max_batch_size,
            field_name="text_config.max_batch_size",
            prefer_text_core_mode=True,
        )
        if resolved_text_max_batch_size is not None:
            return resolved_text_max_batch_size * single_engine_card_count(vllm_config)

    # An EAGLE-3 or DFlash release sizes its base (target), draft and FC MXQs separately; the base MXQ holds the
    # sequences.
    raw_max_batch_size = _get_model_config_value(
        vllm_config,
        *(("base_max_batch_size",) if _round_model_label(_get_hf_config(vllm_config)) else ()),
        "max_batch_size",
        "npu_max_batch_size",
    )
    resolved = _resolve_model_config_positive_int(
        vllm_config,
        raw_max_batch_size,
        field_name="max_batch_size",
        prefer_text_core_mode=prefer_text_runtime,
    )
    return None if resolved is None else resolved * single_engine_card_count(vllm_config)


def single_engine_card_count(vllm_config: "VllmConfig") -> int:
    """The cards one engine spreads its batch over: the ``dev_no`` list when no data parallel and no batch size is set.

    A ``dev_no`` list without ``--data-parallel-size`` used to load one model on the first card unless the loader
    config also gave the total ``max_batch_size``. Now the compiled batch of the release is taken per card: one
    engine loads one model per listed card and the scheduler runs the sum of their batches. An explicit
    ``max_batch_size`` / ``text_max_batch_size`` keeps its meaning (the total across cards), and data parallel gives
    each engine its own card instead.

    EAGLE-3, DFlash and Mixture-of-Experts releases serve one sequence at a time, and their device lists place
    their MXQs rather than adding capacity, so they always count one card. A ``text_dev_no`` set to one card
    overrides a shared ``dev_no`` list, as it does when the model loads.
    """
    hf_config = _get_hf_config(vllm_config)
    if _round_model_label(hf_config) or _is_mixture_of_experts_hf_config(hf_config):
        return 1
    extra_config = _model_kwargs_sources(vllm_config)
    if any(extra_config.get(key) is not None for key in ("max_batch_size", "text_max_batch_size")):
        return 1
    if data_parallel_layout(vllm_config)[0] > 1:
        return 1
    return _role_card_count(extra_config, "text_dev_no")


def _model_kwargs_sources(vllm_config: "VllmConfig") -> dict:
    """The loader config, model kwargs and HF overrides merged in the order ``MbltWorker.load_model`` merges them.

    A later source wins, so a ``max_batch_size`` or ``dev_no`` given through ``hf_overrides`` counts the same here as
    in the kwargs the model is loaded with.
    """
    merged: dict = {}
    model_config = getattr(vllm_config, "model_config", None)
    for root in (
        _get_model_loader_extra_config(vllm_config),
        _coerce_config_dict(getattr(model_config, "model_kwargs", None)),
        _coerce_config_dict(getattr(model_config, "hf_overrides", None)),
    ):
        if root:
            merged.update(root)
    return merged


def _role_card_count(extra_config: dict, role_key: str) -> int:
    """Cards a role loads on: its own ``*_dev_no`` when set (one card for a scalar), else the shared ``dev_no``."""
    for key in (role_key, "dev_no"):
        cards = extra_config.get(key)
        if cards is None:
            continue
        return max(1, len(cards)) if isinstance(cards, (list, tuple)) else 1
    return 1


def single_engine_card_batch_kwargs(vllm_config: "VllmConfig") -> dict[str, int]:
    """Model kwargs that load one model per card for :func:`single_engine_card_count` cards, or ``{}``.

    The decoder gets the total batch the scheduler runs. A vision-language model also gets one vision model per
    card its vision role loads on (the vision MXQ encodes one image per infer), unless the loader config sets
    ``vision_max_batch_size``; a ``vision_dev_no`` of one card keeps one vision model.
    """
    cards = single_engine_card_count(vllm_config)
    if cards == 1:
        return {}
    total = resolve_model_max_batch_size(vllm_config)
    if total is None:
        return {}
    if not _prefer_text_runtime(vllm_config):
        return {"max_batch_size": total}
    kwargs = {"text_max_batch_size": total}
    extra_config = _model_kwargs_sources(vllm_config)
    vision_cards = _role_card_count(extra_config, "vision_dev_no")
    if extra_config.get("vision_max_batch_size") is None and vision_cards > 1:
        kwargs["vision_max_batch_size"] = vision_cards
    return kwargs


def resolve_static_image_position(vllm_config: "VllmConfig") -> tuple[int, int]:
    """Read the artifact's compiled static image placeholder position from loader settings or model config."""
    loader = _get_model_loader_extra_config(vllm_config) or {}
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = _get_hf_config(vllm_config)
    values = []
    for name in ("static_image_token_offset", "static_image_token_length"):
        value = loader.get(name)
        if value is None:
            for root in (getattr(model_config, "model_kwargs", None), getattr(model_config, "hf_overrides", None)):
                if isinstance(root, dict) and name in root:
                    value = root[name]
                    break
        if value is None:
            value = getattr(hf_config, name, None)
        minimum = 1 if name.endswith("length") else 0
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(
                f"Split-static Qwen3-VL batch requires {name} as an integer in model-loader-extra-config "
                "or the model config, matching the compiled prompt layout."
            )
        values.append(value)
    return values[0], values[1]


def _has_static_image_position(vllm_config: "VllmConfig") -> bool:
    """A static position explicitly declared by the artifact or caller opts into frontend validation.

    The frontend cannot inspect the NPU MXQ signature, and an absent dynamic-vision flag is not proof of a static
    decoder. The worker separately rejects split-static batch MXQs without a complete position at model load.
    """
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = _get_hf_config(vllm_config)
    roots = (
        _get_model_loader_extra_config(vllm_config),
        getattr(model_config, "model_kwargs", None),
        getattr(model_config, "hf_overrides", None),
    )
    names = ("static_image_token_offset", "static_image_token_length")
    return any(isinstance(root, dict) and any(root.get(name) is not None for name in names) for root in roots) or any(
        getattr(hf_config, name, None) is not None for name in names
    )


def _holds_one_image_at(processed_inputs: object, expected: tuple[int, int]) -> bool:
    """Whether a rendered prompt holds exactly one image, all of whose tokens sit at ``expected`` (offset, length)."""
    inputs = processed_inputs if isinstance(processed_inputs, dict) else {}
    placeholders = inputs.get("mm_placeholders") or {}
    images = placeholders.get("image", [])
    if len(images) != 1 or any(items for kind, items in placeholders.items() if kind != "image"):
        return False
    image = images[0]
    mask = getattr(image, "is_embed", None)
    return (int(image.offset), int(image.length)) == expected and (mask is None or bool(mask.all()))


class MbltPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_type = "cpu"
    device_name = "cpu"
    # With --data-parallel-size N, vLLM 0.32 records each engine's entry of this variable (the parent's list, or
    # 0..N-1 when unset) in parallel_config.assigned_physical_gpu_ids; the worker narrows the variable to it.
    device_control_env_var = QBRUNTIME_VISIBLE_DEVICES_ENV
    # vLLM compiles small sampling helpers (e.g. the logprob rank count) with this backend. The sampling runs on the
    # host; inductor would compile C++ at runtime and fail the engine where the host toolchain is unusable.
    simple_compile_backend = "eager"
    # The data parallel engines all-reduce their unfinished-request state over a CPU process group.
    dist_backend = "gloo"
    # "EAGLE-3" or "DFlash" when the engine configured last in this process serves speculative rounds;
    # validate_request's fallback.
    _serving_rounds: str | None = None

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        """Pinned host memory is a CUDA facility and is never available here.

        The base `Platform` implementation returns True on any non-WSL host, so
        an MBLT server on plain Linux without an NVIDIA driver used to answer
        True. vLLM then builds tensors with `pin_memory=True` and
        `Tensor.pin_memory()` raises `Found no NVIDIA driver on your system` —
        for example in the sampling-penalty path
        (`apply_all_penalties` -> `make_tensor_with_pad`). MBLT executes on the
        NPU with CPU-side host tensors, so there is nothing to pin, and
        `CpuPlatform` answers False for the same reason.
        """
        return False

    @classmethod
    def _validating_rounds(cls) -> str | None:
        """``"EAGLE-3"`` or ``"DFlash"`` when the engine validating this request serves speculative rounds.

        vLLM passes ``validate_request`` no engine, so a process with several engines (several ``LLM`` objects) cannot
        tell them apart from its arguments. Its caller, vLLM 0.32's ``InputProcessor`` method, holds the engine's
        ``model_config``; without it, the engine configured last decides.
        """
        caller = sys._getframe(2).f_locals.get("self")
        model_config = getattr(caller, "model_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        if hf_config is None:
            return cls._serving_rounds
        return _round_model_label(hf_config)

    @classmethod
    def validate_request(cls, processed_inputs: object, params: object) -> None:
        """Refuse requests an EAGLE-3 or DFlash model cannot serve, with the options to drop (an HTTP 400 for the
        client).

        vLLM 0.32 maps only its VLLMClientError family to 4xx; a plain ValueError here reaches the client as a 500.
        """
        # vLLM calls this in InputProcessor after rendering, before enqueueing the request. Raising its client error
        # here prevents a bad static image position from failing the whole engine inside execute_model().
        caller = sys._getframe(1).f_locals.get("self")
        config = getattr(caller, "vllm_config", None)
        hf_config = _get_hf_config(config)
        if (
            getattr(hf_config, "model_type", None) == "mobilint-qwen3_vl"
            and not bool(getattr(hf_config, "dynamic_vision", False))
            and _has_static_image_position(config)
            and (resolve_model_max_batch_size(config) or 1) > 1
        ):
            try:
                expected = resolve_static_image_position(config)
            except ValueError as exc:
                raise VLLMValidationError(str(exc), parameter="model") from exc
            if not _holds_one_image_at(processed_inputs, expected):
                raise VLLMValidationError(
                    "Static Qwen3-VL batch requires one image at the compiled placeholder position "
                    f"offset={expected[0]}, length={expected[1]}, with all image tokens.",
                    parameter="messages",
                )
        if getattr(hf_config, "model_type", None) == _QWEN3_5_STATIC_VL_HF_MODEL_TYPE:
            # transformers-mblt checks the same layout in its forward, which the worker bypasses: it feeds the
            # language model merged embeddings. A text-only prompt would also run on the image layout's positions.
            try:
                expected = resolve_qwen3_5_image_slots(hf_config)
            except ValueError as exc:
                raise VLLMValidationError(str(exc), parameter="model") from exc
            if not _holds_one_image_at(processed_inputs, expected):
                raise VLLMValidationError(
                    "Static Qwen3.5 requires one image at the compiled placeholder position "
                    f"offset={expected[0]}, length={expected[1]}: the image must open the first user turn, with no "
                    "system prompt, tools or text before it. Text-only prompts, video and further images are "
                    "refused; serve text with the text-only release.",
                    parameter="messages",
                )

        label = cls._validating_rounds()
        if label is None:
            return
        unsupported = _unsupported_round_sampling(params, seeded=label == "DFlash")
        if unsupported:
            raise VLLMValidationError(
                f"{label} models sample with temperature, top_k and top_p only; unsupported here: "
                + ", ".join(unsupported)
                + ".",
                parameter=unsupported[0],
            )
        inputs = processed_inputs if isinstance(processed_inputs, dict) else {}
        if inputs.get("type") in ("embeds", "multimodal"):
            raise VLLMValidationError(
                f"{label} models take token prompts only, without prompt embeddings or multimodal data."
            )

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        """Seed the device RNGs; the NPU has none.

        vLLM's ``set_random_seed`` has already seeded Python, NumPy and torch's CPU generator, which is where this
        platform samples.
        """
        del seed

    @classmethod
    def _prepare_data_parallel(cls, vllm_config: "VllmConfig") -> None:
        """Check the data parallel card assignment before vLLM starts one engine process per card.

        This runs once, in the front end; each engine's worker places its model on its own card at load time.
        """
        parallel_config = vllm_config.parallel_config
        data_parallel_size = _coerce_positive_int(getattr(parallel_config, "data_parallel_size", 1)) or 1
        if data_parallel_size <= 1:
            return
        local_size = _coerce_positive_int(getattr(parallel_config, "data_parallel_size_local", None))
        record_data_parallel_layout(vllm_config, size=data_parallel_size, size_local=local_size or data_parallel_size)
        cards = export_card_list_for_ranks(
            collect_placement_kwargs(_get_model_loader_extra_config(vllm_config)),
            local_data_parallel_size=local_size or data_parallel_size,
        )
        logger.info(
            "Data parallel size %d: one EngineCore per card (%s=%s).",
            data_parallel_size,
            QBRUNTIME_VISIBLE_DEVICES_ENV,
            ",".join(map(str, cards)) if cards else os.environ.get(QBRUNTIME_VISIBLE_DEVICES_ENV, "<rank number>"),
        )

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        parallel_config: ParallelConfig = vllm_config.parallel_config  # type: ignore
        parallel_config.worker_cls = "vllm_mblt.mblt_worker.MbltWorker"
        # vLLM 0.32 defaults data parallel engines to the multiprocessing executor, which runs the worker in its own
        # process and gives it OMP_NUM_THREADS = all of the host's CPUs, so several engines oversubscribe the host.
        # Each engine here has one worker (no tensor or pipeline parallelism), so run it in the engine process as
        # vLLM 0.11 did; vLLM then splits the host's CPUs among the local engines itself.
        if (
            getattr(parallel_config, "world_size", 1) == 1
            and getattr(parallel_config, "distributed_executor_backend", None) == "mp"
        ):
            logger.info("Running each engine's single worker in-process (distributed_executor_backend=uni).")
            parallel_config.distributed_executor_backend = "uni"
        cls._serving_rounds = _round_model_label(_get_hf_config(vllm_config))
        cls._prepare_data_parallel(vllm_config)

        # vLLM 0.32 turns async scheduling on by default. The engine then takes each step's result from a separate
        # sample_tokens() call, while this worker samples inside execute_model() and returns the whole output there.
        scheduler_config = vllm_config.scheduler_config
        if getattr(scheduler_config, "async_scheduling", False):
            logger.info("Disabling async scheduling: the MBLT worker samples inside execute_model().")
            scheduler_config.async_scheduling = False
        # The worker encodes a new request's images when it arrives, so a request is admitted only in a step whose
        # encoder budget covers them (see vllm_mblt.scheduler). A scheduler the user names is kept.
        if hasattr(scheduler_config, "scheduler_cls") and scheduler_config.scheduler_cls is None:
            scheduler_config.scheduler_cls = MBLT_SCHEDULER_CLS

        cache_config: CacheConfig = vllm_config.cache_config
        # Keep user-provided value if present. Otherwise, use a smaller block
        # so prefix cache can hit on realistic system prompts.
        if cache_config.block_size is None:
            cache_config.block_size = 128  # type: ignore
        if cache_config.enable_prefix_caching is None:
            cache_config.enable_prefix_caching = True
        if cls._serving_rounds and cache_config.enable_prefix_caching:
            # Each EAGLE-3 or DFlash request feeds its whole prompt; a prefix hit would only skip vLLM steps.
            logger.info("Disabling prefix caching for %s: every request feeds its whole prompt.", cls._serving_rounds)
            cache_config.enable_prefix_caching = False
        if has_recurrent_state(_get_hf_config(vllm_config)) and cache_config.enable_prefix_caching:
            # A prefix hit resumes from the hit length, but the Gated DeltaNet state on the device has consumed
            # the whole earlier sequence and cannot be moved back to it.
            logger.info("Disabling prefix caching for Qwen3.5: its recurrent state cannot resume from a prefix.")
            cache_config.enable_prefix_caching = False

        # vLLM 0.11.2's front end records a multimodal item as sent to the engine before the
        # length checks run. If the request is then refused, the engine never receives the item,
        # and a later request with the same audio arrives without it: the engine's input thread
        # fails an assert and stops accepting requests. Qwen3-ASR rarely sees the same audio twice,
        # so the cache gains it little.
        multimodal_config = getattr(getattr(vllm_config, "model_config", None), "multimodal_config", None)
        if (
            _is_qwen3_asr_hf_config(_get_hf_config(vllm_config))
            and getattr(multimodal_config, "mm_processor_cache_gb", 0) > 0
        ):
            logger.info(
                "Disabling the multimodal processor cache for Qwen3-ASR (mm_processor_cache_gb=%s -> 0).",
                multimodal_config.mm_processor_cache_gb,
            )
            multimodal_config.mm_processor_cache_gb = 0

        if _is_qwen3_asr_hf_config(_get_hf_config(vllm_config)):
            model_config = vllm_config.model_config
            if model_config.max_model_len > _QWEN3_ASR_MAX_MODEL_LEN:
                logger.warning(
                    "Clamping max_model_len from %d to %d for Qwen3-ASR.",
                    model_config.max_model_len,
                    _QWEN3_ASR_MAX_MODEL_LEN,
                )
                model_config.max_model_len = _QWEN3_ASR_MAX_MODEL_LEN

        hf_config = _get_hf_config(vllm_config)
        if _is_dflash_hf_config(hf_config):
            # A round verifies a whole block after the cached tokens; transformers-mblt's own limit is
            # prompt + max_new_tokens + block <= npu_max_cache.
            max_cache = _coerce_positive_int(_get_config_field_value(hf_config, "npu_max_cache"))
            block_size = _coerce_positive_int(_get_config_field_value(hf_config, "dflash_block_size"))
            model_config = vllm_config.model_config
            if max_cache is not None and block_size is not None and model_config.max_model_len > max_cache - block_size:
                logger.warning(
                    "Clamping max_model_len from %d to %d for DFlash (npu_max_cache %d minus a %d-token round).",
                    model_config.max_model_len,
                    max_cache - block_size,
                    max_cache,
                    block_size,
                )
                model_config.max_model_len = max_cache - block_size

        if _is_mixture_of_experts_hf_config(_get_hf_config(vllm_config)):
            model_config = vllm_config.model_config
            if model_config.max_model_len > _MIXTURE_OF_EXPERTS_MAX_MODEL_LEN:
                logger.warning(
                    "Clamping max_model_len from %d to %d for Mixture-of-Experts models.",
                    model_config.max_model_len,
                    _MIXTURE_OF_EXPERTS_MAX_MODEL_LEN,
                )
                model_config.max_model_len = _MIXTURE_OF_EXPERTS_MAX_MODEL_LEN

        scheduler_config: SchedulerConfig = vllm_config.scheduler_config

        scheduler_config.chunked_prefill_enabled = True
        print_debug = _mblt_debug_enabled()
        if print_debug:
            logger.info(
                "Initial scheduler prefill config: max_num_batched_tokens=%r, max_num_seqs=%r, "
                "max_num_partial_prefills=%r, max_long_partial_prefills=%r, "
                "long_prefill_token_threshold=%r.",
                getattr(scheduler_config, "max_num_batched_tokens", None),
                getattr(scheduler_config, "max_num_seqs", None),
                getattr(scheduler_config, "max_num_partial_prefills", None),
                getattr(scheduler_config, "max_long_partial_prefills", None),
                getattr(scheduler_config, "long_prefill_token_threshold", None),
            )
        resolved_max_batch_size = resolve_model_max_batch_size(vllm_config)
        if cls._serving_rounds and resolved_max_batch_size is not None and resolved_max_batch_size > 1:
            raise ValueError(
                f"{cls._serving_rounds} models serve one sequence per base MXQ, but "
                f"max_batch_size={resolved_max_batch_size} was configured."
            )
        if cls._serving_rounds == "DFlash" and resolved_max_batch_size is None:
            # The target and draft MXQs hold one sequence whatever the config declares.
            resolved_max_batch_size = 1
        if (
            _is_mixture_of_experts_hf_config(_get_hf_config(vllm_config))
            and resolved_max_batch_size is not None
            and resolved_max_batch_size > 1
        ):
            raise ValueError(
                "Mixture-of-Experts models support only non-batch serving, "
                f"but max_batch_size={resolved_max_batch_size} was configured."
            )
        effective_max_num_seqs = None
        if resolved_max_batch_size is not None:
            configured_max_num_seqs = _coerce_positive_int(getattr(scheduler_config, "max_num_seqs", None))
            if configured_max_num_seqs is None:
                effective_max_num_seqs = resolved_max_batch_size
            elif configured_max_num_seqs > resolved_max_batch_size:
                logger.warning(
                    "Clamping scheduler max_num_seqs from %d to model-configured max batch size %d.",
                    configured_max_num_seqs,
                    resolved_max_batch_size,
                )
                effective_max_num_seqs = resolved_max_batch_size
            else:
                effective_max_num_seqs = configured_max_num_seqs
            scheduler_config.max_num_seqs = effective_max_num_seqs
            logger.info(
                "Using model-configured max batch size %d for scheduler max_num_seqs=%d.",
                resolved_max_batch_size,
                scheduler_config.max_num_seqs,
            )

        model_chunk_size = resolve_npu_prefill_chunk_size(vllm_config)
        if model_chunk_size is None:
            resolved_chunk_size = 128
        else:
            resolved_chunk_size = resolve_effective_npu_prefill_chunk_size(vllm_config)
            logger.info(
                "Using model-configured chunked prefill size %d for core_mode=%s.",
                resolved_chunk_size,
                _resolve_core_mode(vllm_config),
            )

        if effective_max_num_seqs is not None and effective_max_num_seqs > 1:
            scheduler_config.max_num_batched_tokens = resolved_chunk_size * effective_max_num_seqs
            scheduler_config.long_prefill_token_threshold = resolved_chunk_size
            for attr_name in ("max_num_partial_prefills", "max_long_partial_prefills"):
                current_value = _coerce_positive_int(getattr(scheduler_config, attr_name, None))
                if current_value is None or current_value < effective_max_num_seqs:
                    setattr(scheduler_config, attr_name, effective_max_num_seqs)
            if print_debug:
                logger.info(
                    "Using per-sequence chunk size %d across %d scheduler sequences (max_num_batched_tokens=%d).",
                    resolved_chunk_size,
                    effective_max_num_seqs,
                    scheduler_config.max_num_batched_tokens,
                )
        else:
            scheduler_config.max_num_batched_tokens = min(
                scheduler_config.max_num_batched_tokens,
                resolved_chunk_size,
            )
        encoder_tokens_per_step = resolve_encoder_input_tokens_per_step(vllm_config)
        if encoder_tokens_per_step is not None and hasattr(scheduler_config, "max_num_encoder_input_tokens"):
            # vLLM's scheduler admits a new multimodal request only while its encoder inputs fit this budget, and
            # the Mobilint worker encodes a step's images one infer at a time before the step's prefill. With the
            # default (max_num_batched_tokens) a burst of image requests is encoded together and every request
            # waits for the whole burst; a small budget admits them one by one so the first answers stream while
            # the rest are still being encoded. vLLM raises the budget to the largest single item.
            scheduler_config.max_num_encoder_input_tokens = encoder_tokens_per_step
            logger.info(
                "Admitting at most %d multimodal encoder input tokens per scheduler step.", encoder_tokens_per_step
            )
        if print_debug:
            logger.info(
                "Final scheduler prefill config: chunked_prefill_enabled=%r, "
                "max_num_batched_tokens=%r, max_num_seqs=%r, max_num_partial_prefills=%r, "
                "max_long_partial_prefills=%r, long_prefill_token_threshold=%r.",
                getattr(scheduler_config, "chunked_prefill_enabled", None),
                getattr(scheduler_config, "max_num_batched_tokens", None),
                getattr(scheduler_config, "max_num_seqs", None),
                getattr(scheduler_config, "max_num_partial_prefills", None),
                getattr(scheduler_config, "max_long_partial_prefills", None),
                getattr(scheduler_config, "long_prefill_token_threshold", None),
            )
        return
