"""Concurrent image encoder calls for vision MXQs whose infer blocks the calling host thread.

A dynamic Qwen3-VL vision MXQ encodes one image per infer, and the SDK infer blocks its thread until the NPU is
done. Core modes that split the device into independent units (Single, Global4) can only run several images at
once when several host threads call infer. The worker keeps encoder-cache and request bookkeeping on its own
thread; only the model calls run here. One engine driving several cards has one vision MXQ per card, and
``VisionModelLease`` spreads the calls over them.
"""

import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from typing import Callable, Iterator, Optional, Sequence, TypeVar

Call = TypeVar("Call")
Result = TypeVar("Result")


class VisionEncoderCallPool:
    """Run encoder calls on up to ``worker_count`` threads and hand results back in input order."""

    def __init__(self, worker_count: int) -> None:
        if worker_count < 1:
            raise ValueError(f"worker_count must be at least 1, got {worker_count}")
        self.worker_count = worker_count
        self._executor: Optional[ThreadPoolExecutor] = None

    def encode_in_input_order(
        self,
        calls: Sequence[Call],
        encode: Callable[[Call], Result],
        pixel_bytes: Callable[[Call], int],
        max_pending_pixel_bytes: int,
    ) -> Iterator[Result]:
        """Yield ``encode(call)`` for each call in order, overlapping up to ``worker_count`` calls.

        A call is submitted only while the pixel bytes of submitted, not yet yielded calls stay within
        ``max_pending_pixel_bytes``; a call over the budget on its own runs alone. Closing the iterator early, or a
        failing call, cancels the calls not started and waits for the running ones before returning or raising,
        so no call outlives the caller's use of the model.
        """
        if max_pending_pixel_bytes < 1:
            raise ValueError(f"max_pending_pixel_bytes must be positive, got {max_pending_pixel_bytes}")
        if self.worker_count == 1:
            return (encode(call) for call in calls)
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix="mblt-encoder")
        return self._overlap(self._executor, calls, encode, pixel_bytes, max_pending_pixel_bytes)

    def _overlap(
        self,
        executor: ThreadPoolExecutor,
        calls: Sequence[Call],
        encode: Callable[[Call], Result],
        pixel_bytes: Callable[[Call], int],
        max_pending_pixel_bytes: int,
    ) -> Iterator[Result]:
        pending: deque[tuple[Future, int]] = deque()
        pending_bytes = 0
        next_call = 0
        try:
            while next_call < len(calls) or pending:
                while next_call < len(calls) and len(pending) < self.worker_count:
                    call_bytes = pixel_bytes(calls[next_call])
                    if pending and pending_bytes + call_bytes > max_pending_pixel_bytes:
                        break
                    pending.append((executor.submit(encode, calls[next_call]), call_bytes))
                    pending_bytes += call_bytes
                    next_call += 1
                future, call_bytes = pending[0]
                result = future.result()
                pending.popleft()
                pending_bytes -= call_bytes
                yield result
        finally:
            futures = [future for future, _ in pending]
            for future in futures:
                future.cancel()
            wait(futures)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None


class VisionModelLease:
    """Hand each concurrent encoder call the least busy of ``count`` vision models.

    One engine that drives several cards loads one vision MXQ per card. A call takes a model for its whole run,
    so the calls of a step spread over the cards and each card runs at most its share at once.
    """

    def __init__(self, count: int) -> None:
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}")
        self._busy = [0] * count
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        return len(self._busy)

    @contextmanager
    def acquire(self) -> Iterator[int]:
        with self._lock:
            index = min(range(len(self._busy)), key=self._busy.__getitem__)
            self._busy[index] += 1
        try:
            yield index
        finally:
            with self._lock:
                self._busy[index] -= 1
