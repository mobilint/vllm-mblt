"""vLLM registration for Mobilint Qwen3.5 releases (text-only and static vision-language).

The worker runs both through the transformers-mblt classes; these subclasses name the architectures for vLLM and, for
the vision-language release, give vLLM its multimodal processor. They need a transformers-mblt release with
``transformers_mblt.models.qwen3_5``.
"""

from typing import Any, Mapping

from transformers_mblt.models.qwen3_5.modeling_qwen3_5 import (
    MobilintQwen3_5ForCausalLM as OriginalMobilintQwen3_5ForCausalLM,
)
from transformers_mblt.models.qwen3_5.modeling_qwen3_5 import (
    MobilintQwen3_5ForConditionalGeneration as OriginalMobilintQwen3_5ForConditionalGeneration,
)
from transformers_mblt.models.qwen3_5.processing_qwen3_5 import MobilintQwen3_5Processor
from vllm.model_executor.models import VllmModelForTextGeneration
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.qwen3_5 import Qwen3_5ProcessingInfo
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder, Qwen3VLMultiModalProcessor
from vllm.multimodal import MULTIMODAL_REGISTRY

import vllm_mblt.models.modeling_vl_utils  # noqa: F401  (resolves SupportsMultiModal's annotation for transformers 5)


class MobilintQwen3_5ForCausalLM(OriginalMobilintQwen3_5ForCausalLM, VllmModelForTextGeneration):
    def is_text_generation_model(self) -> bool:
        return True


class MobilintQwen3_5ProcessingInfo(Qwen3_5ProcessingInfo):
    """Upstream Qwen3.5 processing with the release's processor, which resizes every image to the compiled size."""

    def get_hf_processor(self, **kwargs: object) -> MobilintQwen3_5Processor:
        return self.ctx.get_hf_processor(
            MobilintQwen3_5Processor,
            use_fast=kwargs.pop("use_fast", True),
            **kwargs,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        # A static release takes one image per prompt and no video; vLLM refuses more with HTTP 400. Video stays a
        # key: the upstream Qwen3-VL processing info reads its kwargs scope.
        return {"image": 1, "video": 0}


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=MobilintQwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class MobilintQwen3_5ForConditionalGeneration(
    OriginalMobilintQwen3_5ForConditionalGeneration,
    SupportsMultiModal,
    VllmModelForTextGeneration,
):
    merge_by_field_config = True
    multimodal_cpu_fields = {"image_grid_thw"}

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"

        raise ValueError("Only image modality is supported")

    def get_language_model(self) -> Any:
        return self.model.language_model

    def launch(self) -> None:
        self.model.visual.launch()
        self.model.language_model.launch()

    def dispose(self) -> None:
        self.model.visual.dispose()
        self.model.language_model.dispose()

    def is_text_generation_model(self) -> bool:
        return True
