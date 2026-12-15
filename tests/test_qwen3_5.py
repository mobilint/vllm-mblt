"""Qwen3.5 serving: the on-device recurrent state across vLLM steps, prefix caching, and the static image layout.

The worker tests run real request caches on fake MXQ slots (``tests.kv_slot_fakes``) under a forward double whose
slots keep a recurrent state as the Qwen3.5 language MXQ does: zeroed when a row starts at cache length 0, advanced by
every token, and moved by the slot's cache dump/load, as qbruntime's dump covers the FixedTailCache buffers. A row
that continues from any length other than the one its slot's state has consumed fails the forward, so a rewind, a
lost state or another request's state shows up as an error or a wrong greedy token.
"""

from types import SimpleNamespace

import pytest
import torch
from transformers_mblt.utils.cache_utils import MobilintCache
from vllm import ModelRegistry, SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.sampler import Sampler

from tests.test_mblt_platform_prefill import _make_vllm_config
from tests.test_vllm_interfaces import _StaticInputProcessor
from vllm_mblt import register_model
from vllm_mblt.encoder_cache import EncoderOutputCache
from vllm_mblt.mblt_platform import MbltPlatform
from vllm_mblt.mblt_worker import MbltWorker, PrefixCacheCostModel
from vllm_mblt.runtime_cache import MbltRuntimeCacheManager

from .kv_slot_fakes import FakeKVSlotModel

VOCAB = 97


def _next_token(state: tuple[int, ...]) -> int:
    """The toy model's greedy token depends on every token its state consumed, as a recurrent layer's output does."""
    return (sum(state) * 31 + len(state) * 7 + 3) % VOCAB


def _greedy(prompt: list[int], num_tokens: int) -> list[int]:
    """What the toy model generates for ``prompt`` run as one sequence."""
    state, tokens = tuple(prompt), []
    for _ in range(num_tokens):
        tokens.append(_next_token(state))
        state += (tokens[-1],)
    return tokens


class _RecurrentStateCache(MobilintCache):
    """Stands in for transformers-mblt's ``MobilintRecurrentStateCache``: the cache type the model asks for."""

    def _empty_like(self, slots):
        return _RecurrentStateCache(list(self.mxq_models), per_model_batch=self.k_per_model, slots=slots)


class _RecurrentStateForward:
    """A Qwen3.5 language-model forward double; ``mxq.slots[cache_id]`` holds the tokens that slot's state consumed."""

    config = SimpleNamespace(vocab_size=VOCAB)

    def __init__(self) -> None:
        self.rows: list[tuple[int, int, int]] = []  # (cache_id, start, tokens) of every row run

    @classmethod
    def get_mobilint_cache_cls(cls) -> type:
        return _RecurrentStateCache

    def __call__(self, *, inputs_embeds, attention_mask=None, past_key_values, logits_to_keep, **kwargs):
        rows, width = inputs_embeds.shape[:2]
        mask = torch.ones(rows, width, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        logits = torch.zeros(rows, width if logits_to_keep == 0 else 1, VOCAB)
        for row in range(rows):
            tokens = [int(value) for value in inputs_embeds[row][mask[row]][:, 0].tolist()]
            start = past_key_values.get_seq_length(row)
            mxq, cache_id = past_key_values.model_of(row), past_key_values.slot_of(row)[1]
            # A row at length 0 starts a sequence: transformers-mblt zeroes the slot's state first.
            state = () if start == 0 else mxq.slots.get(cache_id)
            consumed = None if state is None else len(state)
            assert consumed == start, f"slot {cache_id}'s state consumed {consumed} tokens; the row starts at {start}"
            predicted = []
            for token in tokens:
                state += (token,)
                predicted.append(_next_token(state))
            mxq.slots[cache_id] = state
            past_key_values.update_seen_tokens(len(tokens), index=row)
            self.rows.append((cache_id, start, len(tokens)))
            for column, token in enumerate(predicted if logits_to_keep == 0 else predicted[-1:]):
                logits[row, column, token] = 1.0
        return SimpleNamespace(logits=logits)


def _make_worker(*, max_batch_size: int = 1, model_type: str = "mobilint-qwen3_5_text") -> MbltWorker:
    worker = MbltWorker.__new__(MbltWorker)
    worker.rank = worker.local_rank = 0
    worker.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))
    worker.vllm_config = SimpleNamespace(
        # As if the platform had not turned prefix caching off: the worker must keep no snapshot on its own.
        cache_config=SimpleNamespace(block_size=4, enable_prefix_caching=True),
        model_config=worker.model_config,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        load_config=SimpleNamespace(model_loader_extra_config={}),
    )
    worker.model = _RecurrentStateForward()
    worker.input_embeddings = lambda ids: torch.stack([ids.float(), torch.zeros(ids.shape)], dim=-1)
    mxq = FakeKVSlotModel()
    worker.cache_model = mxq
    worker.cache_backend = SimpleNamespace(mxq_models=[mxq], k_per_model=max_batch_size)
    worker.max_batch_size = max_batch_size
    worker.max_seq_len = 256
    worker.req_states = {}
    worker.print_debug = False
    worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=max_batch_size, block_size=4)
    worker.prefix_cache_cost_model = PrefixCacheCostModel(block_size=4)
    worker.encoder_output_cache = EncoderOutputCache(0)
    worker.sampler = Sampler(logprobs_mode="raw_logits")
    worker.empty_logits_processors = LogitsProcessors(None)
    worker.empty_prompt_token_ids = torch.empty((0, 0), dtype=torch.int64)
    worker._vlm_image_positions_by_session = {}
    worker._reset_cache_slots()
    return worker


class _Scheduler:
    """Plays vLLM's scheduler without prefix caching: which tokens of which request each step runs."""

    def __init__(self, worker: MbltWorker, prompts: dict[str, list[int]], params: dict[str, SamplingParams] = None):
        self.worker = worker
        self.prompts = prompts
        self.params = params or {}
        self.computed: dict[str, int] = {}
        self.outputs: dict[str, list[int]] = {req_id: [] for req_id in prompts}
        self.resumed: set[str] = set()
        self.finished: list[str] = []

    def step(self, plan: dict[str, int | None]):
        """Run one step; ``plan`` maps each request to its scheduled tokens, ``None`` for all it has not run."""
        new_reqs = []
        cached = SimpleNamespace(
            req_ids=[], num_computed_tokens=[], num_output_tokens=[], new_block_ids=[], resumed_req_ids=set()
        )
        scheduled = {}
        for req_id, count in plan.items():
            done = self.computed.get(req_id)
            if count is None:
                count = len(self.prompts[req_id]) + len(self.outputs[req_id]) - (done or 0)
            if done is None:
                params = self.params.get(req_id, SamplingParams.from_optional(temperature=0.0))
                new_reqs.append(
                    SimpleNamespace(
                        req_id=req_id,
                        sampling_params=params,
                        prompt_token_ids=list(self.prompts[req_id]),
                        prompt_embeds=None,
                        mm_features=[],
                        block_ids=([0],),
                        num_computed_tokens=0,
                    )
                )
                self.computed[req_id] = 0
            else:
                cached.req_ids.append(req_id)
                cached.num_computed_tokens.append(done)
                cached.num_output_tokens.append(len(self.outputs[req_id]))
                cached.new_block_ids.append(([0],) if req_id in self.resumed else None)
                if req_id in self.resumed:
                    cached.resumed_req_ids.add(req_id)
                    self.resumed.discard(req_id)
            scheduled[req_id] = count
        output = self.worker.execute_model(
            SimpleNamespace(
                finished_req_ids=self.finished,
                scheduled_new_reqs=new_reqs,
                scheduled_cached_reqs=cached,
                num_scheduled_tokens=scheduled,
                kv_connector_metadata=None,
                total_num_scheduled_tokens=sum(scheduled.values()),
            )
        )
        self.finished = []
        for req_id, count in scheduled.items():
            self.computed[req_id] += count
            self.outputs[req_id] += output.sampled_token_ids[output.req_id_to_index[req_id]]
        return output

    def preempt(self, req_id: str) -> None:
        """vLLM frees a preempted request's blocks; without prefix caching it resumes from 0 computed tokens."""
        self.computed[req_id] = 0
        self.resumed.add(req_id)

    def finish(self, req_id: str) -> None:
        self.finished.append(req_id)
        del self.computed[req_id]


def test_requests_sharing_the_single_slot_each_keep_their_own_recurrent_state() -> None:
    worker = _make_worker()
    prompts = {"a": [5, 9, 2, 7, 1], "b": [3, 3, 8, 4]}
    scheduler = _Scheduler(worker, prompts)

    scheduler.step({"a": 3})  # a chunk of a's prompt, then b's whole prompt on the same slot
    scheduler.step({"b": None})
    scheduler.step({"a": None})
    for _ in range(4):
        scheduler.step({"a": 1, "b": 1})

    assert scheduler.outputs == {req_id: _greedy(prompt, 5) for req_id, prompt in prompts.items()}
    # Each switch saved the outgoing request's slot, state included, and loaded the incoming one's.
    assert worker.cache_model.dumps and worker.cache_model.loads


def test_batch_rows_keep_their_states_and_a_reused_slot_starts_from_a_zeroed_state() -> None:
    worker = _make_worker(max_batch_size=2)
    prompts = {"a": [1, 2, 3], "b": [4, 5, 6, 7], "c": [8, 9]}
    scheduler = _Scheduler(worker, prompts)

    scheduler.step({"a": None, "b": None})
    scheduler.step({"a": 1, "b": 1})
    scheduler.finish("a")
    scheduler.step({"b": 1, "c": None})  # c takes the slot a left
    scheduler.step({"b": 1, "c": 1})

    assert scheduler.outputs["a"] == _greedy(prompts["a"], 2)
    assert scheduler.outputs["b"] == _greedy(prompts["b"], 4)
    assert scheduler.outputs["c"] == _greedy(prompts["c"], 2)
    assert worker.req_states["c"].cache_slot_id == 0
    assert worker.runtime_cache.snapshots == {}  # the finished request left no prefix snapshot


def test_a_preempted_request_recomputes_its_tokens_from_an_empty_cache() -> None:
    worker = _make_worker()
    prompts = {"a": [6, 1, 4], "b": [2, 2]}
    scheduler = _Scheduler(worker, prompts)
    scheduler.step({"a": None})
    scheduler.step({"a": 1})

    scheduler.preempt("a")
    scheduler.step({"b": None})
    scheduler.step({"a": None})  # prompt and both generated tokens again
    scheduler.step({"a": 1, "b": 1})

    assert scheduler.outputs["a"] == _greedy(prompts["a"], 4)
    assert scheduler.outputs["b"] == _greedy(prompts["b"], 2)
    assert (0, 0, 5) in worker.model.rows  # the resumed request ran from length 0, so its slot was zeroed


def test_a_cache_longer_than_the_scheduler_resumes_from_is_recomputed_not_rewound(caplog) -> None:
    worker = _make_worker()
    prompt = [7, 3, 9, 9]
    scheduler = _Scheduler(worker, {"a": prompt})
    scheduler.step({"a": None})
    scheduler.step({"a": 1})

    scheduler.computed["a"] = 2  # the scheduler resumes from fewer tokens than the request's cache holds
    with caplog.at_level("WARNING"):
        scheduler.step({"a": None})

    assert scheduler.outputs["a"] == _greedy(prompt, 3)
    assert worker.model.rows[-1] == (0, 0, 6)
    assert "cannot rewind" in caplog.text


def test_prompt_logprobs_on_a_last_logit_mxq_advance_the_state_one_token_at_a_time() -> None:
    worker = _make_worker()
    prompt = [4, 8, 15, 16, 23]
    params = {"a": SamplingParams.from_optional(temperature=0.0, prompt_logprobs=1)}
    scheduler = _Scheduler(worker, {"a": prompt}, params)

    output = scheduler.step({"a": None})
    scheduler.step({"a": 1})

    assert scheduler.outputs["a"] == _greedy(prompt, 2)
    assert worker.model.rows[: len(prompt)] == [(0, start, 1) for start in range(len(prompt))]
    assert output.prompt_logprobs_dict["a"].logprob_token_ids.shape[0] == len(prompt) - 1


def test_the_worker_runs_the_models_cache_type_and_keeps_no_prefix_snapshot() -> None:
    worker = _make_worker()

    assert worker.vllm_config.cache_config.enable_prefix_caching is True
    assert worker._prefix_caching_enabled() is False
    assert isinstance(worker.request_caches.new_cache(None), _RecurrentStateCache)

    scheduler = _Scheduler(worker, {"a": [1, 2]})
    scheduler.step({"a": None})
    scheduler.finish("a")
    scheduler.step({})

    assert worker.runtime_cache.snapshots == {}


def test_a_replay_of_the_prompt_for_prompt_logprobs_is_refused_on_a_recurrent_state() -> None:
    worker = _make_worker()
    req_state = SimpleNamespace(
        sampling_params=SamplingParams.from_optional(prompt_logprobs=1),
        prompt_token_ids=[1, 2, 3],
        next_prompt_logprob_pos=1,
    )

    assert worker._compute_prompt_logprobs_sequence_logits_fallback(req_state, 0, 3) is None
    assert worker._make_prompt_logprobs_fallback_replay_state(0, req_state, 0, 3, cache_id=0) is None
    assert worker.model.rows == []


# ----------------------------------------------------------------------
# Platform
# ----------------------------------------------------------------------


def _qwen3_5_vllm_config(model_type: str = "mobilint-qwen3_5", **fields):
    hf_config = SimpleNamespace(
        model_type=model_type,
        npu_prefill_chunk_size=None,
        max_batch_size=None,
        text_config=None,
        core_mode=None,
        **fields,
    )
    return _make_vllm_config(None, hf_config=hf_config)


@pytest.mark.parametrize("model_type", ["mobilint-qwen3_5", "mobilint-qwen3_5_text"])
def test_platform_turns_prefix_caching_off_even_when_asked_for(model_type) -> None:
    config = _qwen3_5_vllm_config(model_type)
    config.cache_config.enable_prefix_caching = True

    MbltPlatform.check_and_update_config(config)

    assert config.cache_config.enable_prefix_caching is False


def _image(offset: int = 4, length: int = 64, is_embed=None) -> PlaceholderRange:
    return PlaceholderRange(offset=offset, length=length, is_embed=is_embed)


@pytest.mark.parametrize(
    "inputs",
    [
        pytest.param({"type": "multimodal", "mm_placeholders": {"image": [_image(offset=17)]}}, id="system-prompt"),
        pytest.param({"type": "token"}, id="text-only"),
        pytest.param({"type": "embeds"}, id="prompt-embeds"),
        pytest.param({"type": "multimodal", "mm_placeholders": {"image": [_image(), _image(80)]}}, id="two-images"),
        pytest.param(
            {"type": "multimodal", "mm_placeholders": {"image": [_image()], "video": [_image(80)]}}, id="video"
        ),
        pytest.param(
            {"type": "multimodal", "mm_placeholders": {"image": [_image(is_embed=torch.zeros(64, dtype=torch.bool))]}},
            id="partial-image",
        ),
    ],
)
def test_static_release_admits_only_one_image_at_the_compiled_slots(inputs) -> None:
    processor = _StaticInputProcessor(_qwen3_5_vllm_config(static_image_token_offset=4, static_image_token_length=64))

    processor.process({"type": "multimodal", "mm_placeholders": {"image": [_image()]}})
    with pytest.raises(VLLMValidationError, match="offset=4, length=64: the image must open the first user turn"):
        processor.process(inputs)


def test_static_release_without_its_compiled_slots_refuses_requests() -> None:
    processor = _StaticInputProcessor(_qwen3_5_vllm_config(static_image_token_offset=4))

    with pytest.raises(VLLMValidationError, match="static_image_token_length"):
        processor.process({"type": "multimodal", "mm_placeholders": {"image": [_image()]}})


def test_text_only_release_takes_token_prompts() -> None:
    _StaticInputProcessor(_qwen3_5_vllm_config("mobilint-qwen3_5_text")).process({"type": "token"})


def test_worker_backstop_refuses_off_layout_images_of_a_static_release() -> None:
    worker = MbltWorker.__new__(MbltWorker)
    hf_config = SimpleNamespace(
        model_type="mobilint-qwen3_5", static_image_token_offset=4, static_image_token_length=64
    )
    worker.model_config = SimpleNamespace(hf_config=hf_config)
    worker.vllm_config = SimpleNamespace(model_config=worker.model_config)
    worker.model = SimpleNamespace(config=hf_config)
    worker.max_batch_size = 1
    worker._vlm_image_positions_by_session = {}

    worker._check_text_mxq_supported()

    def feature(offset: int) -> SimpleNamespace:
        return SimpleNamespace(modality="image", mm_position=SimpleNamespace(offset=offset, length=64, is_embed=None))

    worker._validate_mobilint_vlm_request_constraints([feature(4)], session_id="ok")
    with pytest.raises(RuntimeError, match="does not match the compiled layout"):
        worker._validate_mobilint_vlm_request_constraints([feature(17)], session_id="system-prompt")
    with pytest.raises(RuntimeError, match="must include their compiled-layout image"):
        worker._validate_mobilint_vlm_request_constraints(None, session_id="text-only")


# ----------------------------------------------------------------------
# Loading and registration
# ----------------------------------------------------------------------


class _StopLoading(Exception):
    pass


@pytest.mark.parametrize(
    ("model_type", "auto_class"),
    [("mobilint-qwen3_5", "AutoModelForImageTextToText"), ("mobilint-qwen3_5_text", "AutoModelForCausalLM")],
)
def test_load_model_keeps_the_release_dtype(monkeypatch, model_type, auto_class) -> None:
    worker = MbltWorker.__new__(MbltWorker)
    worker.rank = worker.local_rank = 0
    loader_kwargs = {"core_mode": "global8"}
    if model_type == "mobilint-qwen3_5":
        loader_kwargs["vision_output_r1_path"] = "global_rotation.raw-basis.f64.npy"
    worker.load_config = SimpleNamespace(model_loader_extra_config=loader_kwargs)
    worker.model_config = SimpleNamespace(
        model="Qwen3.5-2B", hf_config=SimpleNamespace(model_type=model_type), model_kwargs={}, hf_overrides={}
    )
    worker.vllm_config = SimpleNamespace(load_config=worker.load_config, model_config=worker.model_config)
    calls = []

    def from_pretrained(*args, **kwargs):
        calls.append(kwargs)
        raise _StopLoading

    monkeypatch.setattr(f"vllm_mblt.mblt_worker.{auto_class}.from_pretrained", from_pretrained)
    with pytest.raises(_StopLoading):
        worker.load_model()

    (kwargs,) = calls
    assert "dtype" not in kwargs  # transformers loads the config's dtype, as transformers-mblt does
    if model_type == "mobilint-qwen3_5":
        assert kwargs["text_core_mode"] == kwargs["vision_core_mode"] == "global8"
        assert kwargs["vision_output_r1_path"] == "global_rotation.raw-basis.f64.npy"
        assert "output_r1_path" not in kwargs
        assert "text_output_r1_path" not in kwargs
    else:
        assert kwargs["core_mode"] == "global8"


def test_register_model_registers_the_qwen3_5_architectures_by_import_path() -> None:
    register_model()

    for architecture in ("MobilintQwen3_5ForCausalLM", "MobilintQwen3_5ForConditionalGeneration"):
        registered = ModelRegistry.models[architecture]
        assert registered.module_name == "vllm_mblt.models.modeling_qwen3_5"
        assert registered.class_name == architecture


def test_vision_language_processing_uses_the_release_processor_with_one_image() -> None:
    pytest.importorskip("transformers_mblt.models.qwen3_5", reason="transformers-mblt without Qwen3.5")
    from transformers_mblt.models.qwen3_5.processing_qwen3_5 import MobilintQwen3_5Processor

    from vllm_mblt.models.modeling_qwen3_5 import MobilintQwen3_5ProcessingInfo

    info = MobilintQwen3_5ProcessingInfo.__new__(MobilintQwen3_5ProcessingInfo)
    info.ctx = SimpleNamespace(get_hf_processor=lambda cls, **kwargs: (cls, kwargs))

    assert info.get_hf_processor() == (MobilintQwen3_5Processor, {"use_fast": True})
    assert info.get_supported_mm_limits() == {"image": 1, "video": 0}
