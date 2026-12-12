"""EAGLE-3 serving through transformers-mblt's speculative rounds.

A round settles the tokens the base model accepted from the draft tree, then the next token sampled after them (see
``vllm_mblt.round_runtime`` for how they reach vLLM). Each request keeps its own ``MobilintEagle3Cache``, which also
holds its draft tree between rounds, so requests' rounds can interleave.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch
from transformers_mblt.utils.cache_utils import MobilintEagle3Cache
from transformers_mblt.utils.eagle3.decoding import prepare_logits_processor

from vllm_mblt.round_runtime import RoundRequest, RoundRunner, stop_token_ids

__all__ = ["Eagle3Request", "Eagle3Runner", "is_eagle3_model", "make_logits_processor", "stop_token_ids"]


def is_eagle3_model(model: Any) -> bool:
    """Whether ``model`` is a transformers-mblt EAGLE-3 model (it has a base backend)."""
    return hasattr(model, "eagle3_base_model")


def make_logits_processor(sampling_params: Any) -> Optional[Any]:
    """The EAGLE-3 logits processor for a request: ``None`` (greedy) at temperature 0."""
    top_k = int(getattr(sampling_params, "top_k", 0) or 0)
    return prepare_logits_processor(
        temperature=float(sampling_params.temperature),
        top_p=float(sampling_params.top_p),
        top_k=max(0, top_k),
    )


@dataclass
class Eagle3Request(RoundRequest):
    logits_processor: Optional[Any] = None
    # None until the prompt is fed.
    cache: Optional[MobilintEagle3Cache] = None


class Eagle3Runner(RoundRunner):
    label = "EAGLE-3"

    def __init__(self, model: Any, *, max_model_len: int) -> None:
        if not callable(getattr(model, "eagle3_decode_step", None)):
            raise RuntimeError(
                "Serving EAGLE-3 needs transformers-mblt 0.5.0 or newer, which adds eagle3_prefill / "
                "eagle3_decode_step."
            )
        super().__init__(max_model_len=max_model_len)
        self.model = model
        # The draft tree size from the release's generation_config.json, as generate() resolves it.
        model.configure_eagle3_tree()

    def _new_cache(self) -> MobilintEagle3Cache:
        cache = MobilintEagle3Cache(*self.model.get_cache_mxq_models())
        cache.reset()
        return cache

    def _new_request(self, new_req: Any, **fields: Any) -> Eagle3Request:
        return Eagle3Request(**fields, logits_processor=make_logits_processor(new_req.sampling_params))

    def _started(self, req: Eagle3Request) -> bool:
        return req.cache is not None

    def _restart(self, req: Eagle3Request) -> None:
        req.cache = None

    def _prefill(self, req_id: str, req: Eagle3Request, remaining: int) -> int:
        req.cache = self._new_cache()
        root = self.model.eagle3_prefill(
            torch.tensor([req.token_ids], dtype=torch.long),
            req.cache,
            logits_processor=req.logits_processor,
            max_new_tokens=max(1, remaining),
        )
        return int(root)

    def _round(self, req_id: str, req: Eagle3Request, remaining: int) -> list[int]:
        # The round's first token is the root the previous step already returned; the cap counts it.
        step = self.model.eagle3_decode_step(
            req.cache,
            logits_processor=req.logits_processor,
            max_new_tokens=remaining + 1,
            eos_token_id=req.stop_token_ids,
        )
        tokens = step.tokens[0, 1:].tolist()
        if step.next_token is None:
            req.exhausted = True
        else:
            tokens.append(int(step.next_token))
        return tokens
