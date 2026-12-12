"""vLLM step bookkeeping for models that settle several tokens per step (EAGLE-3, DFlash).

vLLM schedules a decoding request one token per step. A speculative round settles several: the draft tokens the
target accepted, then the next token after them. The runner returns them all as the request's sampled tokens, vLLM
appends them (cutting them at a stop condition), and the next step schedules them as the request's new tokens. The
round already fed them to the model, so that step runs the next round directly.

The runner keeps vLLM's view of each request's tokens and feeds the prompt once the scheduler has scheduled all of
it; chunks before that only advance vLLM's count. Subclasses say how a request starts (``_prefill``) and how it
continues (``_round``).
"""

from dataclasses import dataclass
from typing import Any, Optional

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput


def stop_token_ids(sampling_params: Any) -> Optional[list[int]]:
    """The token ids that finish the request in vLLM's scheduler, for a round to stop at; ``None`` when there are none.

    vLLM stops on ``stop_token_ids`` and, unless ``ignore_eos``, on the model's EOS ids, which
    ``all_stop_token_ids`` adds.
    """
    ids = set(getattr(sampling_params, "stop_token_ids", None) or ())
    if not getattr(sampling_params, "ignore_eos", False):
        ids.update(getattr(sampling_params, "all_stop_token_ids", None) or ())
    return sorted(ids) or None


@dataclass
class RoundRequest:
    token_ids: list[int]
    prompt_len: int
    max_tokens: int
    # A round ends at these ids; vLLM finishes the request on them anyway.
    stop_token_ids: Optional[list[int]] = None
    num_computed_tokens: int = 0
    # A round reached a stop token, ``max_tokens`` or the model length; vLLM finishes the request with it.
    exhausted: bool = False


class RoundRunner:
    """Runs a speculative model's prefill and rounds on vLLM's scheduler steps."""

    # Names the model family in errors.
    label = "Speculative"

    def __init__(self, *, max_model_len: int) -> None:
        self.max_model_len = int(max_model_len)
        self.requests: dict[str, RoundRequest] = {}

    # Subclass hooks.

    def _new_request(self, new_req: Any, **fields: Any) -> RoundRequest:
        """The runner's request for a request vLLM schedules for the first time; ``fields`` fill ``RoundRequest``."""
        raise NotImplementedError

    def _started(self, req: RoundRequest) -> bool:
        """Whether the request's prompt has been fed."""
        raise NotImplementedError

    def _restart(self, req: RoundRequest) -> None:
        """Forget what was fed, so the next step feeds ``req.token_ids`` as a new prompt."""
        raise NotImplementedError

    def _prefill(self, req_id: str, req: RoundRequest, remaining: int) -> int:
        """Feed ``req.token_ids`` and return the first token."""
        raise NotImplementedError

    def _round(self, req_id: str, req: RoundRequest, remaining: int) -> list[int]:
        """Run the next round and return the tokens it settles, at most ``remaining``; set ``req.exhausted`` when
        the round ended at a stop token or the limit."""
        raise NotImplementedError

    def _finish(self, req_id: str) -> None:
        """Release what the runner keeps for a finished request."""
        self.requests.pop(req_id, None)

    # vLLM's step.

    def _add_request(self, new_req: Any) -> None:
        if new_req.prompt_embeds is not None or new_req.mm_features:
            raise ValueError(
                f"{self.label} models take token prompts only, without prompt embeddings or multimodal data."
            )
        prompt = list(new_req.prompt_token_ids or [])
        sampling_params = new_req.sampling_params
        max_tokens = sampling_params.max_tokens
        self.requests[new_req.req_id] = self._new_request(
            new_req,
            token_ids=prompt,
            prompt_len=len(prompt),
            max_tokens=self.max_model_len - len(prompt) if max_tokens is None else int(max_tokens),
            stop_token_ids=stop_token_ids(sampling_params),
            num_computed_tokens=int(new_req.num_computed_tokens),
        )

    def _remaining_tokens(self, req: RoundRequest) -> int:
        """How many more tokens the request may receive: within ``max_tokens`` and the model length."""
        num_output = len(req.token_ids) - req.prompt_len
        return min(req.max_tokens - num_output, self.max_model_len - len(req.token_ids))

    def _run(self, req_id: str, req: RoundRequest) -> list[int]:
        """Feed the prompt or run the next round; return the tokens it settles."""
        if req.exhausted:
            raise RuntimeError(f"{self.label} request {req_id} was scheduled after it reached its token limit.")
        remaining = self._remaining_tokens(req)
        if not self._started(req):
            # Like vLLM's own runner, prefill samples one token even without room for it (a prompt that fills the
            # model length); the scheduler then caps the request at the limit.
            return [self._prefill(req_id, req, remaining)]
        return self._round(req_id, req, remaining)

    def execute(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        for req_id in scheduler_output.finished_req_ids:
            self._finish(req_id)
        for new_req in scheduler_output.scheduled_new_reqs:
            self._add_request(new_req)
        cached = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            req = self.requests[req_id]
            req.num_computed_tokens = int(cached.num_computed_tokens[i])
            if req_id in cached.resumed_req_ids:
                # Preempted: what it fed was dropped with its blocks. Start over from the tokens vLLM kept.
                req.token_ids = list(cached.all_token_ids[req_id])
                self._restart(req)
                req.exhausted = False

        req_ids: list[str] = []
        sampled_token_ids: list[list[int]] = []
        for req_id, num_scheduled in scheduler_output.num_scheduled_tokens.items():
            req = self.requests[req_id]
            scheduled_end = req.num_computed_tokens + int(num_scheduled)
            tokens: list[int] = []
            # Until vLLM has scheduled every token it knows of (a prompt in chunks, or a round's tokens split across
            # steps), there is nothing to run: the model gets them all at once.
            if scheduled_end >= len(req.token_ids):
                tokens = self._run(req_id, req)
                req.token_ids.extend(tokens)
            req.num_computed_tokens = scheduled_end
            req_ids.append(req_id)
            sampled_token_ids.append([int(token) for token in tokens])

        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=sampled_token_ids,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
