"""vLLM registration for Mobilint DFlash releases.

The worker runs these models through ``vllm_mblt.dflash_runtime``, so this class only names the architecture for
vLLM. It needs a transformers-mblt release with ``mobilint-qwen3_5-dflash``.
"""

from transformers_mblt.models.qwen3_5_dflash.modeling_qwen3_5_dflash import (
    MobilintQwen3_5DFlashForCausalLM as OriginalMobilintQwen3_5DFlashForCausalLM,
)
from vllm.model_executor.models import VllmModelForTextGeneration


class MobilintQwen3_5DFlashForCausalLM(OriginalMobilintQwen3_5DFlashForCausalLM, VllmModelForTextGeneration):
    def is_text_generation_model(self):
        return True
