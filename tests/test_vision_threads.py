import time
from threading import Event, Lock

import pytest

from vllm_mblt.vision_threads import VisionEncoderCallPool, VisionModelLease

MIB = 1024 * 1024


def test_results_keep_input_order_when_a_later_call_finishes_first():
    second_finished = Event()
    pool = VisionEncoderCallPool(2)

    def encode(index):
        if index == 0:
            assert second_finished.wait(timeout=5)
        else:
            second_finished.set()
        return index

    try:
        assert list(pool.encode_in_input_order([0, 1], encode, lambda _: MIB, 64 * MIB)) == [0, 1]
    finally:
        pool.shutdown()


def test_a_failing_call_waits_for_running_calls_before_raising():
    second_started = Event()
    second_finished = Event()
    pool = VisionEncoderCallPool(2)

    def encode(index):
        if index == 0:
            assert second_started.wait(timeout=5)
            raise ValueError("encoder failed")
        second_started.set()
        second_finished.set()
        return index

    try:
        with pytest.raises(ValueError, match="encoder failed"):
            list(pool.encode_in_input_order([0, 1], encode, lambda _: MIB, 64 * MIB))
        assert second_finished.is_set()
    finally:
        pool.shutdown()


def test_pending_pixel_budget_holds_back_calls_and_runs_an_oversized_call_alone():
    started = []
    second_started = Event()
    lock = Lock()
    running = 0
    pool = VisionEncoderCallPool(4)

    def encode(index):
        nonlocal running
        with lock:
            started.append(index)
            running += 1
            alone = running == 1
        if index == 1:
            second_started.set()
        if index == 0:
            assert second_started.wait(timeout=5)
            # The owner thread is blocked on this call, so a third 30 MiB call can only have started if it was
            # submitted past the 64 MiB budget.
            time.sleep(0.1)
            assert 2 not in started
        if index == 3:
            assert alone
        with lock:
            running -= 1
        return index

    try:
        sizes = {0: 30 * MIB, 1: 30 * MIB, 2: 30 * MIB, 3: 100 * MIB}
        assert list(pool.encode_in_input_order([0, 1, 2, 3], encode, sizes.__getitem__, 64 * MIB)) == [0, 1, 2, 3]
    finally:
        pool.shutdown()


def test_closing_early_cancels_calls_not_started():
    started = []
    release = Event()
    pool = VisionEncoderCallPool(2)

    def encode(index):
        started.append(index)
        release.wait(timeout=5)
        return index

    try:
        results = pool.encode_in_input_order(list(range(6)), encode, lambda _: MIB, 64 * MIB)
        release.set()
        assert next(results) == 0
        results.close()
        assert len(started) < 6
    finally:
        pool.shutdown()


def test_one_worker_encodes_in_order_without_an_executor():
    pool = VisionEncoderCallPool(1)
    assert list(pool.encode_in_input_order([2, 1], lambda value: value * 2, lambda _: MIB, MIB)) == [4, 2]
    assert pool._executor is None
    pool.shutdown()


def test_invalid_arguments_are_rejected_before_any_call():
    with pytest.raises(ValueError):
        VisionEncoderCallPool(0)
    with pytest.raises(ValueError):
        VisionEncoderCallPool(2).encode_in_input_order([0], lambda value: value, lambda _: MIB, 0)


def test_model_lease_hands_out_the_least_busy_model_and_takes_it_back():
    lease = VisionModelLease(3)
    with lease.acquire() as first, lease.acquire() as second, lease.acquire() as third:
        assert sorted((first, second, third)) == [0, 1, 2]
        with lease.acquire() as fourth:
            assert fourth in (0, 1, 2)
    with lease.acquire() as again:
        assert again == 0
    with pytest.raises(ValueError):
        VisionModelLease(0)
