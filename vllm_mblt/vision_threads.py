"""Opt-in encoder call concurrency; cache and request bookkeeping stay on the owner thread."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Callable, Iterator, Sequence, TypeVar

InputGroup = TypeVar("InputGroup")
EncodedGroup = TypeVar("EncodedGroup")


class VisionEncoderCallPool:
    def __init__(self, worker_count: int) -> None:
        if worker_count < 1:
            raise ValueError("VLLM_MBLT_ENCODER_THREADS must be a positive integer")
        self.worker_count = worker_count
        self._executor = None
        self.peak_pending_pixel_bytes = 0
        self.peak_pending_calls = 0

    def encode_in_input_order(
        self,
        groups: Sequence[InputGroup],
        encode_group: Callable[[InputGroup], EncodedGroup],
    ) -> list[EncodedGroup]:
        if self.worker_count == 1 or len(groups) <= 1:
            return [encode_group(group) for group in groups]
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix="mblt-encoder")
        futures = []
        try:
            for group in groups:
                futures.append(self._executor.submit(encode_group, group))
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            # Never dispose the model while another encoder call still owns it.
            wait(futures)
            raise

    def encode_bounded_in_input_order(
        self,
        groups: Sequence[InputGroup],
        encode_group: Callable[[InputGroup], EncodedGroup],
        group_pixel_bytes: Callable[[InputGroup], int],
        max_pending_pixel_bytes: int,
    ) -> Iterator[EncodedGroup]:
        """Bound submitted calls and their pixel clones; drain/cancel on the owner thread."""
        if max_pending_pixel_bytes < 1:
            raise ValueError("pending pixel byte budget must be positive")
        if self.worker_count == 1 or len(groups) <= 1:
            for group in groups:
                if group_pixel_bytes(group) > max_pending_pixel_bytes:
                    raise ValueError("one encoder call exceeds the pixel byte budget")
                yield encode_group(group)
            return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix="mblt-encoder")
        pending = deque()
        pending_bytes = 0
        next_group = 0
        current_future = None
        try:
            while next_group < len(groups) or pending:
                while next_group < len(groups) and len(pending) < self.worker_count:
                    group = groups[next_group]
                    pixel_bytes = group_pixel_bytes(group)
                    if pixel_bytes < 0 or pixel_bytes > max_pending_pixel_bytes:
                        raise ValueError("one encoder call exceeds the pixel byte budget")
                    if pending and pending_bytes + pixel_bytes > max_pending_pixel_bytes:
                        break
                    pending.append((self._executor.submit(encode_group, group), pixel_bytes))
                    pending_bytes += pixel_bytes
                    self.peak_pending_pixel_bytes = max(self.peak_pending_pixel_bytes, pending_bytes)
                    self.peak_pending_calls = max(self.peak_pending_calls, len(pending))
                    next_group += 1
                current_future, pixel_bytes = pending.popleft()
                result = current_future.result()
                current_future = None
                pending_bytes -= pixel_bytes
                yield result
        finally:
            # Includes encode failures and an owner closing this iterator early.
            futures = [future for future, _ in pending]
            if current_future is not None:
                futures.append(current_future)
            for future in futures:
                future.cancel()
            wait(futures)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
