from threading import Event

import pytest

from vllm_mblt.vision_threads import VisionEncoderCallPool


def test_encoder_results_preserve_input_order_across_completion_order():
    second_finished = Event()
    pool = VisionEncoderCallPool(2)

    def encode(index):
        if index == 0:
            assert second_finished.wait(timeout=5)
        else:
            second_finished.set()
        return index

    try:
        assert pool.encode_in_input_order([0, 1], encode) == [0, 1]
    finally:
        pool.shutdown()


def test_encoder_pool_drains_running_work_before_propagating_failure():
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
            pool.encode_in_input_order([0, 1], encode)
        assert second_finished.is_set()
    finally:
        pool.shutdown()


def test_single_encoder_worker_stays_ordered_without_creating_an_executor():
    pool = VisionEncoderCallPool(1)
    assert pool.encode_in_input_order([2, 1], lambda value: value * 2) == [4, 2]
    assert pool._executor is None
    pool.shutdown()
