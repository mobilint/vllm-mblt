"""vLLM scheduler that admits a multimodal request only when its images can be encoded in the same step.

When a step's encoder budget is spent, vLLM still admits a waiting request and schedules the text tokens before
its first image, leaving the image for a later step. The Mobilint worker, however, encodes every image of a new
request when the request arrives (it builds the whole prompt's embeddings at once), so those images are encoded in
this step anyway, outside the budget. A burst of image requests whose prompts start with a system prompt is then
admitted and encoded as a whole in one step, and every running stream stalls until it is done.
"""

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus


class MbltScheduler(Scheduler):
    """Keep a new request waiting until its encoder inputs fit the step's encoder budget."""

    def _try_schedule_encoder_inputs(
        self,
        request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ):
        scheduled = super()._try_schedule_encoder_inputs(
            request, num_computed_tokens, num_new_tokens, encoder_compute_budget, shift_computed_tokens
        )
        # vLLM only shortens the range in front of an encoder input it cannot schedule. A running request keeps
        # the cut: its images were encoded when it arrived. A request not yet running would have all its images
        # encoded now, so it waits for a step with budget instead; no tokens stops admission there, as vLLM does
        # when the KV cache is full. With the step's budget still untouched, the request would not fit any later
        # step either (vLLM sizes the budget for the largest single item, not for all of a request's images), so
        # it keeps the cut and goes over the budget rather than waiting forever and blocking the queue.
        if (
            request.status != RequestStatus.RUNNING
            and scheduled[1] < num_new_tokens
            and encoder_compute_budget < self.max_num_encoder_input_tokens
        ):
            return [], 0, encoder_compute_budget, [], []
        return scheduled
