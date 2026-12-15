__version__ = "0.11.0"


def register():
    return "vllm_mblt.mblt_platform.MbltPlatform"


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model("MobilintLlamaForCausalLM", "vllm_mblt.models.modeling_llama:MobilintLlamaForCausalLM")

    ModelRegistry.register_model(
        "MobilintExaoneForCausalLM", "vllm_mblt.models.modeling_exaone:MobilintExaoneForCausalLM"
    )

    ModelRegistry.register_model(
        "MobilintExaone4ForCausalLM", "vllm_mblt.models.modeling_exaone4:MobilintExaone4ForCausalLM"
    )

    ModelRegistry.register_model("MobilintQwen2ForCausalLM", "vllm_mblt.models.modeling_qwen2:MobilintQwen2ForCausalLM")

    ModelRegistry.register_model("MobilintQwen3ForCausalLM", "vllm_mblt.models.modeling_qwen3:MobilintQwen3ForCausalLM")

    ModelRegistry.register_model(
        "MobilintQwen3MoEForCausalLM", "vllm_mblt.models.modeling_qwen3_moe:MobilintQwen3MoEForCausalLM"
    )

    ModelRegistry.register_model(
        "MobilintQwen2VLForConditionalGeneration",
        "vllm_mblt.models.modeling_qwen2_vl:MobilintQwen2VLForConditionalGeneration",
    )

    ModelRegistry.register_model(
        "MobilintQwen3VLForConditionalGeneration",
        "vllm_mblt.models.modeling_qwen3_vl:MobilintQwen3VLForConditionalGeneration",
    )

    ModelRegistry.register_model(
        "MobilintQwen3ASRForConditionalGeneration",
        "vllm_mblt.models.modeling_qwen3_asr:MobilintQwen3ASRForConditionalGeneration",
    )

    for architecture in (
        "MobilintLlamaEagle3ForCausalLM",
        "MobilintQwen2Eagle3ForCausalLM",
        "MobilintQwen3Eagle3ForCausalLM",
    ):
        ModelRegistry.register_model(architecture, f"vllm_mblt.models.modeling_eagle3:{architecture}")

    ModelRegistry.register_model(
        "MobilintQwen3_5DFlashForCausalLM", "vllm_mblt.models.modeling_dflash:MobilintQwen3_5DFlashForCausalLM"
    )

    for architecture in ("MobilintQwen3_5ForCausalLM", "MobilintQwen3_5ForConditionalGeneration"):
        ModelRegistry.register_model(architecture, f"vllm_mblt.models.modeling_qwen3_5:{architecture}")
