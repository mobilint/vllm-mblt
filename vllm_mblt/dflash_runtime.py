"""DFlash serving: transformers-mblt's block draft and target MXQs, one round per vLLM step.

Each round the draft proposes ``dflash_block_size - 1`` tokens after the last committed token (the anchor) from the
target's features of the tokens it has not seen yet; the target verifies the anchor and the proposals in one call,
a prefix of them is accepted and one more token comes from the target, and the target's recurrent (Gated DeltaNet)
state is replayed to the kept length. This is the loop of transformers-mblt's ``dflash_generate``, split at its
rounds so vLLM can stream, stop and cap them (see ``vllm_mblt.round_runtime``).

The target and draft MXQs hold one sequence: its KV cache and recurrent state live on the NPU, not in a cache object
the runner could keep per request. The platform therefore serves one sequence at a time. Should another request's
round come next anyway, the runner feeds that request's tokens again before running it.
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from vllm.logger import init_logger

from vllm_mblt.round_runtime import RoundRequest, RoundRunner

logger = init_logger(f"vllm.{__name__}")

try:
    from transformers_mblt.utils.dflash.decoding import DFlashSampler, accepted_prefix, dflash_prefill
    from transformers_mblt.utils.eagle3.decoding import prepare_logits_processor
except ImportError:  # transformers-mblt without DFlash; only serving a DFlash release needs it.
    DFlashSampler = accepted_prefix = dflash_prefill = prepare_logits_processor = None


def is_dflash_model(model: Any) -> bool:
    """Whether ``model`` is a transformers-mblt DFlash model (it pairs a target and a draft runtime)."""
    return hasattr(model, "dflash_target_model") and hasattr(model, "dflash_draft_model")


def make_sampler(sampling_params: Any) -> Optional[Any]:
    """The DFlash sampler for a request: ``None`` (greedy) at temperature 0; seeded when the request has a seed."""
    top_k = int(getattr(sampling_params, "top_k", 0) or 0)
    processors = prepare_logits_processor(
        temperature=float(sampling_params.temperature),
        top_p=float(sampling_params.top_p),
        top_k=max(0, top_k),
    )
    if processors is None:
        return None
    seed = getattr(sampling_params, "seed", None)
    generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    return DFlashSampler(processors, generator)


@dataclass
class DFlashRequest(RoundRequest):
    sampler: Optional[Any] = None
    # Target features of the committed tokens the draft has not seen (the anchor's row first); None until the prompt
    # is fed.
    features: Optional[np.ndarray] = None
    # Tokens in the target's cache: every committed token but the anchor.
    cache_len: int = 0


class DFlashRunner(RoundRunner):
    label = "DFlash"

    def __init__(self, model: Any, *, max_model_len: int) -> None:
        if dflash_prefill is None:
            raise RuntimeError(
                "Serving DFlash needs a transformers-mblt release with mobilint-qwen3_5-dflash "
                "(transformers_mblt.utils.dflash)."
            )
        super().__init__(max_model_len=max_model_len)
        self.model = model
        self.target = model.dflash_target_model
        self.draft = model.dflash_draft_model
        self.block_size = int(model.config.dflash_block_size)
        max_cache = int(model.config.npu_max_cache)
        # A round verifies a whole block after the cached tokens, so the cache needs a block of room past the
        # model length (transformers-mblt's own limit: prompt + max_new_tokens + block <= npu_max_cache).
        if self.max_model_len + self.block_size > max_cache:
            raise RuntimeError(
                f"max_model_len={self.max_model_len} leaves no room for a {self.block_size}-token DFlash round in "
                f"the compiled cache of {max_cache} tokens. Pass --max-model-len {max_cache - self.block_size} "
                "or lower."
            )
        # The request whose sequence the NPU holds.
        self.owner: Optional[str] = None

    def _new_request(self, new_req: Any, **fields: Any) -> DFlashRequest:
        return DFlashRequest(**fields, sampler=make_sampler(new_req.sampling_params))

    def _started(self, req: DFlashRequest) -> bool:
        return req.features is not None

    def _restart(self, req: DFlashRequest) -> None:
        req.features = None
        req.cache_len = 0

    def _finish(self, req_id: str) -> None:
        super()._finish(req_id)
        if self.owner == req_id:
            self.owner = None

    def _feed(self, req_id: str, req: DFlashRequest, tokens: list[int]) -> Any:
        """Reset the NPU to ``tokens``; return the target's logits after the last one."""
        logits, req.features = dflash_prefill(self.target, self.draft, tokens)
        req.cache_len = len(tokens)
        self.owner = req_id
        return logits

    def _prefill(self, req_id: str, req: DFlashRequest, remaining: int) -> int:
        logits = self._feed(req_id, req, req.token_ids)
        if req.sampler is None:
            return int(logits.argmax()[0])
        return int(req.sampler.sample(req.sampler.probs(logits))[0])

    def _round(self, req_id: str, req: DFlashRequest, remaining: int) -> list[int]:
        if remaining < 1:
            raise RuntimeError(f"DFlash request {req_id} was scheduled after it reached its token limit.")
        if self.owner != req_id:
            # Another request ran on the NPU since this one's last round: put this sequence back, up to its anchor.
            logger.warning("DFlash request %s resumes after another request; feeding its tokens again.", req_id)
            self._feed(req_id, req, req.token_ids[:-1])
        target, sampler, cache = self.target, req.sampler, req.cache_len
        anchor = req.token_ids[-1]

        draft_logits = self.draft.propose(req.features, anchor, cache)[: target.max_sequence - 1]
        if sampler is None:
            proposals = [int(token) for token in draft_logits.argmax()]
        else:
            q = sampler.probs(draft_logits)
            proposals = sampler.sample(q)
        proposed = [anchor] + proposals
        target_logits, features = target.forward(proposed, cache)
        if sampler is None:
            predictions = target_logits.argmax()
            accepted = accepted_prefix(proposals, predictions)
            next_token = int(predictions[accepted])
        else:
            accepted, next_token = sampler.accept(proposals, q, sampler.probs(target_logits))

        tokens = (proposals[:accepted] + [next_token])[:remaining]
        stops = set(req.stop_token_ids or ())
        for i, token in enumerate(tokens):
            if token in stops:
                tokens = tokens[: i + 1]
                break
        # The target keeps the anchor and the accepted proposals: one input row per settled token.
        kept = len(tokens)
        if kept < len(proposed):
            target.replay(kept, cache)
        req.features = features[:kept].copy()
        req.cache_len = cache + kept
        if kept == remaining or tokens[-1] in stops:
            req.exhausted = True
        return [int(token) for token in tokens]
