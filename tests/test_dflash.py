"""DFlash serving: the runner's rounds against transformers-mblt's own loop, the platform's limits, and loading."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers_mblt.utils.eagle3.decoding import prepare_logits_processor
from vllm import ModelRegistry, SamplingParams
from vllm.exceptions import VLLMValidationError

from tests.test_eagle3 import _new_req, _sampled, _step
from tests.test_mblt_platform_prefill import _make_vllm_config
from vllm_mblt import register_model
from vllm_mblt.dflash_runtime import DFlashRunner, is_dflash_model
from vllm_mblt.mblt_platform import MbltPlatform, resolve_model_max_batch_size
from vllm_mblt.mblt_worker import MbltWorker

try:
    from transformers_mblt.utils.dflash.decoding import DFlashSampler, QuantizedLogits, dflash_generate
except ImportError:  # a transformers-mblt release from before DFlash (0.8.0 and older)
    DFlashSampler = QuantizedLogits = dflash_generate = None

# The runner tests compare against transformers-mblt's own DFlash loop; the platform and registration tests do not
# need it.
needs_dflash = pytest.mark.skipif(dflash_generate is None, reason="transformers-mblt without DFlash")

VOCAB, BLOCK, MAX_CACHE = 50, 4, 100


def _next_token(token: int) -> int:
    """The toy target's most likely next token depends on the previous one only."""
    return (token * 7 + 3) % VOCAB


def _logits(tokens: list[int], scale: float) -> QuantizedLogits:
    """int8 logits peaking at each token; a small scale leaves the other tokens some probability."""
    values = np.full((len(tokens), VOCAB), -20, dtype=np.int8)
    values[np.arange(len(tokens)), tokens] = 100
    return QuantizedLogits(values, scale)


class FakeTarget:
    max_sequence = 8

    def __init__(self, scale: float) -> None:
        self.scale = scale
        self.cache_tokens: list[int] = []
        self.resets = 0
        self.replays: list[tuple[int, int]] = []

    def reset(self) -> None:
        self.resets += 1
        self.cache_tokens = []

    def forward(self, tokens, cache, features_out=None):
        assert cache == len(self.cache_tokens), "the target must run right after its cached tokens"
        self.cache_tokens += list(tokens)
        features = np.asarray(tokens, dtype=np.float32)[:, None].repeat(2, axis=1)
        if features_out is not None:
            features_out[...] = features
            features = features_out
        return _logits([_next_token(t) for t in tokens], self.scale), features

    def replay(self, kept, cache):
        self.replays.append((kept, cache))
        del self.cache_tokens[cache + kept :]


class FakeDraft:
    """Proposes the target's continuation but corrupts the proposals at ``wrong_at`` positions of each block."""

    max_context = 64

    def __init__(self, wrong_at: set[int], scale: float) -> None:
        self.wrong_at, self.scale = wrong_at, scale
        self.calls: list[tuple[list[float], int, int]] = []

    def context_rows(self, count):
        return np.empty((count, 2), np.float32)

    def propose(self, features, anchor, start):
        self.calls.append((features[:, 0].tolist(), anchor, start))
        proposals, token = [], anchor
        for i in range(BLOCK - 1):
            token = _next_token(token)
            proposals.append((token + 1) % VOCAB if i in self.wrong_at else token)
        return _logits(proposals, self.scale)


def _model(wrong_at=frozenset(), scale=0.25):
    return SimpleNamespace(
        dflash_target_model=FakeTarget(scale),
        dflash_draft_model=FakeDraft(set(wrong_at), scale),
        config=SimpleNamespace(dflash_block_size=BLOCK, npu_max_cache=MAX_CACHE),
    )


def _serve(runner, req_id, prompt, *, max_tokens, stop=(), chunk=None, **sampling):
    """Drive one request through vLLM-like steps until vLLM would finish it; return its output tokens."""
    tokens, output, computed = list(prompt), [], 0
    new = _new_req(req_id, list(prompt), max_tokens=max_tokens, all_stop_token_ids=set(stop))
    for key, value in sampling.items():
        setattr(new.sampling_params, key, value)
    while True:
        scheduled = len(tokens) - computed
        if chunk:
            scheduled = min(scheduled, chunk)
        if computed == 0:
            out = runner.execute(_step({req_id: scheduled}, new=[new]))
        else:
            out = runner.execute(_step({req_id: scheduled}, cached=[(req_id, computed)]))
        computed += scheduled
        for token in _sampled(out, req_id):
            output.append(token)
            tokens.append(token)
            if token in stop or len(output) >= max_tokens or len(tokens) >= runner.max_model_len:
                runner.execute(_step({}, finished=[req_id]))
                return output


def _reference(model, prompt, max_tokens, stop=(), sampler=None):
    return dflash_generate(
        model.dflash_target_model,
        model.dflash_draft_model,
        prompt,
        max_tokens,
        eos_token_ids=list(stop),
        block_size=BLOCK,
        max_cache=MAX_CACHE,
        sampler=sampler,
    ).tokens


@needs_dflash
@pytest.mark.parametrize("wrong_at", [set(), {0}, {1}, {2}])
def test_greedy_serving_returns_what_dflash_generate_returns(wrong_at) -> None:
    prompt = [1, 2, 3]
    model = _model(wrong_at)
    runner = DFlashRunner(model, max_model_len=64)

    served = _serve(runner, "a", prompt, max_tokens=20)

    assert served == _reference(_model(wrong_at), prompt, 20)
    # The target holds the prompt and every token but the last, which anchors the next round.
    assert model.dflash_target_model.cache_tokens == prompt + served[:-1]
    assert model.dflash_target_model.resets == 1


@needs_dflash
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_seeded_sampling_follows_dflash_generate_draw_for_draw(seed) -> None:
    prompt, params = [5, 9], {"temperature": 0.8, "top_k": 20, "top_p": 0.9, "seed": seed}
    runner = DFlashRunner(_model({1}, scale=0.02), max_model_len=64)

    served = _serve(runner, "a", prompt, max_tokens=24, **params)

    processors = prepare_logits_processor(temperature=0.8, top_p=0.9, top_k=20)
    sampler = DFlashSampler(processors, torch.Generator().manual_seed(seed))
    assert served == _reference(_model({1}, scale=0.02), prompt, 24, sampler=sampler)
    # The flat logits make the sampled run leave the greedy path.
    assert served != _reference(_model({1}), prompt, 24)


@needs_dflash
def test_a_round_stops_at_a_stop_token_and_replays_the_target_to_it() -> None:
    full = _reference(_model(), [1], 30)
    stop = full[5]
    model = _model()
    runner = DFlashRunner(model, max_model_len=64)

    served = _serve(runner, "a", [1], max_tokens=30, stop=[stop])

    assert served == full[: full.index(stop) + 1]
    assert runner.requests == {}
    # The round with the stop token kept fewer tokens than it verified.
    assert model.dflash_target_model.replays


@needs_dflash
def test_max_tokens_caps_the_round_and_ends_the_request() -> None:
    model = _model()
    runner = DFlashRunner(model, max_model_len=64)
    runner.execute(_step({"a": 2}, new=[_new_req("a", [1, 2], max_tokens=3)]))

    last = runner.execute(_step({"a": 1}, cached=[("a", 2)]))

    # The prefill token plus a full round would be 1 + BLOCK; max_tokens=3 keeps two from the round.
    assert len(_sampled(last, "a")) == 2
    assert runner.requests["a"].exhausted
    assert model.dflash_target_model.replays == [(2, 2)]
    with pytest.raises(RuntimeError, match="after it reached its token limit"):
        runner.execute(_step({"a": 2}, cached=[("a", 3)]))


@needs_dflash
def test_the_model_length_caps_the_rounds() -> None:
    runner = DFlashRunner(_model(), max_model_len=9)

    served = _serve(runner, "a", [1, 2, 3], max_tokens=100)

    assert len(served) == 9 - 3
    assert served == _reference(_model(), [1, 2, 3], 6)


@needs_dflash
def test_a_chunked_prompt_is_fed_once_vllm_has_scheduled_all_of_it() -> None:
    model = _model()
    runner = DFlashRunner(model, max_model_len=64)
    prompt = list(range(10))

    first = runner.execute(_step({"a": 6}, new=[_new_req("a", prompt)]))
    assert _sampled(first, "a") == []
    assert model.dflash_target_model.resets == 0
    second = runner.execute(_step({"a": 4}, cached=[("a", 6)]))

    assert _sampled(second, "a") == [_next_token(9)]
    assert model.dflash_target_model.cache_tokens[:10] == prompt


@needs_dflash
def test_chunked_prompts_and_split_rounds_still_match_dflash_generate() -> None:
    prompt = list(range(1, 12))
    runner = DFlashRunner(_model({2}), max_model_len=64)

    served = _serve(runner, "a", prompt, max_tokens=20, chunk=3)

    assert served == _reference(_model({2}), prompt, 20)


@needs_dflash
def test_the_draft_sees_only_the_tokens_the_target_kept_since_its_last_call() -> None:
    model = _model({1})
    runner = DFlashRunner(model, max_model_len=64)

    served = _serve(runner, "a", [1, 2, 3], max_tokens=7)

    calls = model.dflash_draft_model.calls
    # The first round gets the prompt's features; each later one the anchor and accepted proposals of the round
    # before (two tokens here: the draft is wrong from its second proposal).
    assert calls[0] == ([1.0, 2.0, 3.0], served[0], 3)
    assert calls[1] == ([float(served[0]), float(served[1])], served[2], 5)


@needs_dflash
def test_a_request_resumed_after_another_feeds_its_tokens_again() -> None:
    model = _model({1})
    runner = DFlashRunner(model, max_model_len=64)
    first = _sampled(runner.execute(_step({"a": 3}, new=[_new_req("a", [1, 2, 3], max_tokens=20)])), "a")
    a_tokens = [1, 2, 3] + first + _sampled(runner.execute(_step({"a": 1}, cached=[("a", 3)])), "a")
    # A second request takes the NPU before a's next round.
    runner.execute(_step({"b": 2}, new=[_new_req("b", [7, 8], max_tokens=20)]))
    assert runner.owner == "b"

    out = runner.execute(_step({"a": len(a_tokens) - 4}, cached=[("a", 4)]))
    assert _sampled(out, "a")

    a_tokens += _sampled(out, "a")
    assert runner.owner == "a"
    assert a_tokens[3:] == _reference(_model({1}), [1, 2, 3], 20)[: len(a_tokens) - 3]
    assert model.dflash_target_model.cache_tokens == a_tokens[:-1]


@needs_dflash
def test_a_preempted_request_starts_over_from_the_tokens_vllm_kept() -> None:
    model = _model()
    runner = DFlashRunner(model, max_model_len=64)
    runner.execute(_step({"a": 2}, new=[_new_req("a", [1, 2])]))
    runner.execute(_step({"a": 1}, cached=[("a", 2)]))
    kept = [1, 2, _next_token(2), _next_token(_next_token(2))]

    resumed = runner.execute(_step({"a": 4}, cached=[("a", 0)], resumed=["a"], all_token_ids={"a": kept}))

    assert _sampled(resumed, "a") == [_next_token(kept[-1])]
    assert model.dflash_target_model.cache_tokens[:4] == kept
    assert model.dflash_target_model.resets == 2


@needs_dflash
def test_prompt_embeddings_and_multimodal_inputs_are_refused() -> None:
    runner = DFlashRunner(_model(), max_model_len=64)

    with pytest.raises(ValueError, match="DFlash models take token prompts only"):
        runner.execute(_step({"a": 1}, new=[_new_req("a", [1], prompt_embeds=torch.zeros(1, 4))]))
    with pytest.raises(ValueError, match="DFlash models take token prompts only"):
        runner.execute(_step({"a": 1}, new=[_new_req("a", [1], mm_features=[object()])]))


@needs_dflash
def test_runner_needs_room_for_a_round_past_the_model_length() -> None:
    DFlashRunner(_model(), max_model_len=MAX_CACHE - BLOCK)
    with pytest.raises(RuntimeError, match=f"--max-model-len {MAX_CACHE - BLOCK}"):
        DFlashRunner(_model(), max_model_len=MAX_CACHE - BLOCK + 1)


@needs_dflash
def test_load_model_serves_a_dflash_release_through_the_runner(monkeypatch) -> None:
    worker = MbltWorker.__new__(MbltWorker)
    worker.max_seq_len = 64
    worker.rank = 0
    worker.local_rank = 0
    worker.model = None
    worker.cache_model = None
    worker.round_runner = None
    worker.load_config = SimpleNamespace(model_loader_extra_config={})
    worker.model_config = SimpleNamespace(
        model="mobilint/Qwen3.5-9B-DFlash",
        hf_config=SimpleNamespace(model_type="mobilint-qwen3_5-dflash"),
        model_kwargs={},
        hf_overrides={},
    )
    worker.vllm_config = SimpleNamespace(
        load_config=SimpleNamespace(model_loader_extra_config={}), model_config=worker.model_config
    )
    model = _model()
    model.eval = lambda: None
    model.get_input_embeddings = lambda: "embeddings"
    monkeypatch.setattr("vllm_mblt.mblt_worker.AutoModelForCausalLM.from_pretrained", lambda *a, **k: model)

    worker.load_model()

    assert is_dflash_model(model)
    assert isinstance(worker.round_runner, DFlashRunner)
    assert worker.round_runner.max_model_len == 64
    assert worker.input_embeddings == "embeddings"
    worker.check_health()


def _dflash_vllm_config(base_max_batch_size=1, max_model_len=262144, **kwargs):
    hf_config = SimpleNamespace(
        model_type="mobilint-qwen3_5-dflash",
        npu_prefill_chunk_size=None,
        base_max_batch_size=base_max_batch_size,
        npu_max_cache=4093,
        dflash_block_size=16,
        text_config=None,
        core_mode=None,
    )
    config = _make_vllm_config(None, hf_config=hf_config, **kwargs)
    config.model_config.max_model_len = max_model_len
    return config


def test_platform_serves_dflash_one_sequence_at_a_time_within_the_compiled_cache() -> None:
    config = _dflash_vllm_config(scheduler_max_num_seqs=8)
    try:
        MbltPlatform.check_and_update_config(config)

        assert resolve_model_max_batch_size(config) == 1
        assert config.scheduler_config.max_num_seqs == 1
        assert config.cache_config.enable_prefix_caching is False
        assert config.model_config.max_model_len == 4093 - 16
        short = _dflash_vllm_config(max_model_len=2048)
        MbltPlatform.check_and_update_config(short)
        assert short.model_config.max_model_len == 2048
        # A config without base_max_batch_size still serves one sequence.
        undeclared = _dflash_vllm_config(base_max_batch_size=None)
        MbltPlatform.check_and_update_config(undeclared)
        assert undeclared.scheduler_config.max_num_seqs == 1
        with pytest.raises(ValueError, match="DFlash models serve one sequence per base MXQ"):
            MbltPlatform.check_and_update_config(_dflash_vllm_config(base_max_batch_size=4))
    finally:
        MbltPlatform.check_and_update_config(_make_vllm_config(128))


def test_platform_refuses_sampling_options_dflash_rounds_cannot_honor_but_keeps_seed() -> None:
    MbltPlatform.check_and_update_config(_dflash_vllm_config())
    try:
        MbltPlatform.validate_request({"type": "token"}, SamplingParams(temperature=0.6, top_p=0.95, top_k=20, seed=3))
        with pytest.raises(
            VLLMValidationError, match="DFlash models .* unsupported here: logprobs, repetition_penalty"
        ):
            MbltPlatform.validate_request({"type": "token"}, SamplingParams(logprobs=1, repetition_penalty=1.1))
        with pytest.raises(VLLMValidationError, match="DFlash models take token prompts only"):
            MbltPlatform.validate_request({"type": "embeds"}, SamplingParams())
    finally:
        MbltPlatform.check_and_update_config(_make_vllm_config(128))


def test_register_model_registers_the_dflash_architecture_by_import_path() -> None:
    register_model()

    registered = ModelRegistry.models["MobilintQwen3_5DFlashForCausalLM"]
    assert registered.module_name == "vllm_mblt.models.modeling_dflash"
    assert registered.class_name == "MobilintQwen3_5DFlashForCausalLM"


@needs_dflash
def test_sampled_tokens_are_plain_int_lists() -> None:
    runner = DFlashRunner(_model(), max_model_len=64)
    runner.execute(_step({"a": 1}, new=[_new_req("a", [5])]))

    out = runner.execute(_step({"a": 1}, cached=[("a", 1)]))

    (tokens,) = out.sampled_token_ids
    assert isinstance(tokens, list) and tokens and all(type(token) is int for token in tokens)


def test_runner_names_the_missing_transformers_mblt_support(monkeypatch) -> None:
    monkeypatch.setattr("vllm_mblt.dflash_runtime.dflash_prefill", None)

    with pytest.raises(RuntimeError, match="transformers-mblt release with mobilint-qwen3_5-dflash"):
        DFlashRunner(_model(), max_model_len=64)
