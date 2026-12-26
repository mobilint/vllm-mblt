from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_mblt.scheduler import MbltScheduler


@pytest.fixture
def vllm_result(monkeypatch):
    """Make vLLM's encoder scheduling return ``result`` and run MbltScheduler's override on top of it."""
    holder = {}
    monkeypatch.setattr(Scheduler, "_try_schedule_encoder_inputs", lambda self, *args: holder["result"])

    def run(status, num_new_tokens, result, budget=900):
        holder["result"] = result
        scheduler = object.__new__(MbltScheduler)
        scheduler.max_num_encoder_input_tokens = 1000
        return scheduler._try_schedule_encoder_inputs(SimpleNamespace(status=status), 0, num_new_tokens, budget)

    return run


def test_waiting_request_waits_when_its_image_is_cut(vllm_result) -> None:
    # Budget spent: vLLM would admit the 47 system-prompt tokens and leave the image for later.
    assert vllm_result(RequestStatus.WAITING, 332, ([], 47, 900, [], [])) == ([], 0, 900, [], [])


def test_waiting_request_waits_when_a_later_image_is_cut(vllm_result) -> None:
    # The first image fits, the second does not; the worker would still encode both now.
    assert vllm_result(RequestStatus.WAITING, 600, ([0], 300, 680, [], [])) == ([], 0, 900, [], [])


def test_preempted_request_waits_like_a_new_one(vllm_result) -> None:
    assert vllm_result(RequestStatus.PREEMPTED, 332, ([], 47, 900, [], [])) == ([], 0, 900, [], [])


def test_waiting_request_with_all_images_scheduled_is_admitted(vllm_result) -> None:
    result = ([0], 332, 680, [], [])
    assert vllm_result(RequestStatus.WAITING, 332, result) == result


def test_running_request_keeps_vllm_cut(vllm_result) -> None:
    result = ([], 47, 900, [], [])
    assert vllm_result(RequestStatus.RUNNING, 332, result) == result


def test_request_over_a_fresh_budget_keeps_vllm_cut(vllm_result) -> None:
    # Two images exceed even an untouched budget; waiting would block the queue forever.
    result = ([0], 300, 700, [], [])
    assert vllm_result(RequestStatus.WAITING, 600, result, budget=1000) == result
