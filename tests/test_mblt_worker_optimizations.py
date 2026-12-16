import contextlib
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.logprobs import Logprob
from vllm.model_executor import model_loader
from vllm.sampling_params import SamplingParams
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.engine.logprobs import LogprobsProcessor, create_prompt_logprobs
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.sampler import Sampler

from vllm_mblt.encoder_cache import EncodedVisionItem, EncoderOutputCache
from vllm_mblt.mblt_worker import (
    InferenceLogits,
    MbltWorker,
    PrefixCacheCostModel,
    RequestState,
    _is_multimodal_hf_config,
    _is_qwen3_vl_hf_config,
    _resolve_enable_sampling_penalties,
)
from vllm_mblt.request_cache import RequestCacheSlots
from vllm_mblt.runtime_cache import MbltRuntimeCacheManager, RuntimeCacheRequest
from vllm_mblt.vision_threads import VisionEncoderCallPool, VisionModelLease

from .kv_slot_fakes import FakeForwardModel, FakeKVSlotModel, attach_request_caches, make_snapshot_cache


class _StopAfterPromptEmbeds(Exception):
    """Ends a test step once the worker has built a prompt embedding."""


class TestMbltWorkerOptimizations:
    def test_multimodal_hf_config_detects_mobilint_qwen_vl_model_types(self) -> None:
        assert _is_multimodal_hf_config(SimpleNamespace(model_type="mobilint-qwen2_vl"))
        assert _is_multimodal_hf_config(SimpleNamespace(model_type="mobilint-qwen3_vl"))
        assert not _is_multimodal_hf_config(SimpleNamespace(model_type="qwen2_vl"))
        assert not _is_multimodal_hf_config(SimpleNamespace(model_type="qwen3_vl"))
        assert not _is_multimodal_hf_config(SimpleNamespace(model_type="qwen2"))
        assert not _is_multimodal_hf_config(SimpleNamespace(model_type=None))
        assert not _is_multimodal_hf_config(SimpleNamespace())

    def test_multimodal_hf_config_ignores_architecture_heuristics(self) -> None:
        assert not _is_multimodal_hf_config(
            SimpleNamespace(model_type="some_vision_encoder", architectures=["SomeVisionModel"])
        )
        assert not _is_multimodal_hf_config(
            SimpleNamespace(model_type="custom_text_model", architectures=["FooVLForConditionalGeneration"])
        )
        assert not _is_multimodal_hf_config(
            SimpleNamespace(model_type="vision_with_text_tower", vision_config=SimpleNamespace())
        )

    def test_qwen3_vl_hf_config_detects_only_qwen3_vl(self) -> None:
        assert _is_qwen3_vl_hf_config(SimpleNamespace(model_type="mobilint-qwen3_vl"))
        assert not _is_qwen3_vl_hf_config(SimpleNamespace(model_type="qwen3_vl"))
        assert not _is_qwen3_vl_hf_config(SimpleNamespace(model_type="qwen2_vl"))
        assert not _is_qwen3_vl_hf_config(SimpleNamespace(architectures=["MobilintQwen3VLForConditionalGeneration"]))

    def test_multimodal_hf_config_excludes_audio_text_qwen3_asr(self) -> None:
        # Every caller of _is_multimodal_hf_config means "image-text model"; the audio path must not
        # pick up the vision_/text_ kwarg handling, AutoModelForImageTextToText or the VLM guards.
        assert not _is_multimodal_hf_config(SimpleNamespace(model_type="mobilint-qwen3_asr"))

    @pytest.mark.parametrize(
        ("model_cls_attrs", "expected"),
        [
            ({}, ("generate",)),
            ({"supports_transcription": True}, ("generate", "transcription")),
            ({"supports_transcription": True, "supports_transcription_only": True}, ("transcription",)),
        ],
        ids=["text-model", "transcription-model", "transcription-only-model"],
    )
    def test_supported_tasks_follow_the_registered_model_class(
        self,
        monkeypatch: pytest.MonkeyPatch,
        model_cls_attrs: dict[str, bool],
        expected: tuple[str, ...],
    ) -> None:
        worker = self._make_worker()
        model_cls = type("FakeModel", (), model_cls_attrs)
        monkeypatch.setattr(model_loader, "get_model_cls", lambda _model_config: model_cls)

        assert worker.get_supported_tasks() == expected

    def test_qwen3_vl_composite_config_resolves_text_vocab_size_for_default_top_k(self) -> None:
        worker = self._make_worker()
        worker.model.config = SimpleNamespace(
            model_type="mobilint-qwen3_vl",
            text_config=SimpleNamespace(vocab_size=151936),
        )

        cached_state = worker._make_cached_sampling_state(SamplingParams.from_optional(top_k=0), [1, 2, 3])

        assert cached_state.top_k == 151936

    def test_vocab_size_resolution_falls_back_to_hf_text_config(self) -> None:
        worker = self._make_worker()
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.model_config.hf_config = SimpleNamespace(text_config=SimpleNamespace(vocab_size=151936))

        assert worker._resolve_vocab_size() == 151936
        assert worker._num_prompt_logprobs(SamplingParams.from_optional(prompt_logprobs=-1)) == 151936
        packed = worker._pack_prompt_token_ids(
            [
                torch.as_tensor([1, 2, 3], dtype=torch.int64),
                torch.as_tensor([4], dtype=torch.int64),
            ]
        )
        assert packed.tolist() == [[1, 2, 3], [4, 151936, 151936]]

    def test_vocab_size_resolution_rejects_missing_vocab_size(self) -> None:
        worker = self._make_worker()
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.model_config.hf_config = SimpleNamespace(text_config=SimpleNamespace())

        with pytest.raises(RuntimeError, match="Unable to resolve a positive vocab_size"):
            worker._make_cached_sampling_state(SamplingParams.from_optional(top_k=0), [1])

    def test_qwen3_asr_composite_config_resolves_thinker_vocab_size_for_default_top_k(self) -> None:
        worker = self._make_worker()
        worker.model.config = SimpleNamespace(
            model_type="mobilint-qwen3_asr",
            thinker_config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=151936)),
        )

        cached_state = worker._make_cached_sampling_state(SamplingParams.from_optional(top_k=0), [1, 2, 3])

        assert cached_state.top_k == 151936

    def test_vocab_size_resolution_falls_back_to_hf_thinker_text_config(self) -> None:
        worker = self._make_worker()
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen3_asr")
        worker.model_config.hf_config = SimpleNamespace(
            thinker_config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=151936))
        )

        assert worker._resolve_vocab_size() == 151936

    def test_vocab_size_resolution_prefers_shallower_configs_over_thinker_config(self) -> None:
        worker = self._make_worker()
        worker.model.config = SimpleNamespace(
            vocab_size=32000,
            thinker_config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=151936)),
        )

        assert worker._resolve_vocab_size() == 32000

    def test_multimodal_model_detection_uses_mobilint_model_type_only(self) -> None:
        worker = self._make_worker()
        assert not worker._is_multimodal_model()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        assert worker._is_multimodal_model()
        worker.model_config.hf_config = SimpleNamespace(model_type="qwen2_vl")
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen3_vl", vocab_size=32000)
        assert worker._is_multimodal_model()

    def test_mobilint_vlm_request_constraints_allow_text_only(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        worker._validate_mobilint_vlm_request_constraints(None, session_id="session-a")
        worker._validate_mobilint_vlm_request_constraints([], session_id="session-a")
        assert worker._vlm_image_positions_by_session == {}

    def test_static_batch_requires_compiled_image_position_in_every_request(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker._static_batch_image_position = (4, 2)
        worker._validate_mobilint_vlm_request_constraints(
            [self._make_mm_feature("image", offset=4, length=2)], session_id="first"
        )
        with pytest.raises(RuntimeError, match="does not match the compiled layout"):
            worker._validate_mobilint_vlm_request_constraints(
                [self._make_mm_feature("image", offset=5, length=2)], session_id="another"
            )
        with pytest.raises(RuntimeError, match="must include their compiled-layout image"):
            worker._validate_mobilint_vlm_request_constraints(None, session_id="text-only")
        with pytest.raises(RuntimeError, match="does not match the compiled layout"):
            worker._validate_mobilint_vlm_request_constraints(
                [self._make_mm_feature("image", offset=4, length=2, is_embed=torch.tensor([True, False]))],
                session_id="masked",
            )

    def test_mobilint_vlm_request_constraints_allow_one_image_and_fix_position(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        feature = self._make_mm_feature("image", offset=4, length=2)
        worker._validate_mobilint_vlm_request_constraints([feature], session_id="session-a")
        assert worker._vlm_image_positions_by_session["session-a"] == (4, 2, None)

    def test_mobilint_vlm_request_constraints_reject_multiple_images(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        with pytest.raises(RuntimeError, match="exactly one image"):
            worker._validate_mobilint_vlm_request_constraints(
                [
                    self._make_mm_feature("image", offset=1, length=2),
                    self._make_mm_feature("image", offset=3, length=2),
                ],
                session_id="session-a",
            )

    def test_static_qwen3_vl_request_constraints_reject_video(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen3_vl", dynamic_vision=False)
        with pytest.raises(RuntimeError, match="does not support video"):
            worker._validate_mobilint_vlm_request_constraints(
                [self._make_mm_feature("video", offset=1, length=2)], session_id="session-a"
            )

    def test_dynamic_qwen3_vl_request_constraints_allow_video_and_multiple_images(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen3_vl", dynamic_vision=True)

        worker._validate_mobilint_vlm_request_constraints(
            [
                self._make_mm_feature("video", offset=1, length=2),
                self._make_mm_feature("image", offset=3, length=2),
                self._make_mm_feature("image", offset=5, length=3),
            ],
            session_id="session-a",
        )

        assert worker._vlm_image_positions_by_session == {}

    def test_dynamic_qwen3_vl_request_constraints_reject_unknown_modality(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen3_vl", dynamic_vision=True)

        with pytest.raises(RuntimeError, match="dynamic vision.*audio"):
            worker._validate_mobilint_vlm_request_constraints(
                [self._make_mm_feature("audio", offset=1, length=2)], session_id="session-a"
            )

    def test_dynamic_vision_flag_does_not_relax_qwen2_vl_constraints(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen2_vl", dynamic_vision=True)

        with pytest.raises(RuntimeError, match="does not support video"):
            worker._validate_mobilint_vlm_request_constraints(
                [self._make_mm_feature("video", offset=1, length=2)], session_id="session-a"
            )

    def test_mobilint_vlm_request_constraints_reject_image_position_change_in_same_session(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        worker._validate_mobilint_vlm_request_constraints(
            [self._make_mm_feature("image", offset=1, length=2)], session_id="session-a"
        )
        with pytest.raises(RuntimeError, match="fixed image-token position"):
            worker._validate_mobilint_vlm_request_constraints(
                [self._make_mm_feature("image", offset=2, length=2)], session_id="session-a"
            )

    def test_mobilint_vlm_request_constraints_allow_different_positions_across_sessions(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        worker._validate_mobilint_vlm_request_constraints(
            [self._make_mm_feature("image", offset=1, length=2)], session_id="session-a"
        )
        worker._validate_mobilint_vlm_request_constraints(
            [self._make_mm_feature("image", offset=4, length=3)], session_id="session-b"
        )
        assert worker._vlm_image_positions_by_session["session-a"] == (1, 2, None)
        assert worker._vlm_image_positions_by_session["session-b"] == (4, 3, None)

    def test_mobilint_vlm_request_constraints_include_is_embed_in_fixed_position(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker._validate_mobilint_vlm_request_constraints(
            [self._make_mm_feature("image", offset=1, length=3, is_embed=torch.tensor([True, False, True]))],
            session_id="session-a",
        )
        assert worker._vlm_image_positions_by_session["session-a"] == (1, 3, (True, False, True))

    def test_mobilint_vlm_request_constraints_are_noop_for_non_mobilint_models(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="qwen2_vl")
        worker._validate_mobilint_vlm_request_constraints(
            [self._make_mm_feature("video", offset=1, length=2), self._make_mm_feature("image", offset=3, length=2)],
            session_id="session-a",
        )
        assert getattr(worker, "_vlm_image_positions_by_session", {}) == {}

    def test_vlm_multimodal_cache_identity_includes_image_content_fingerprint(self) -> None:
        image_a = self._make_mm_feature(
            "image",
            offset=1,
            length=2,
            data={
                "pixel_values": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                "image_grid_thw": torch.tensor([1, 1, 2]),
            },
        )
        image_b = self._make_mm_feature(
            "image",
            offset=1,
            length=2,
            data={
                "pixel_values": torch.tensor([[1.0, 2.0], [3.0, 5.0]]),
                "image_grid_thw": torch.tensor([1, 1, 2]),
            },
        )

        identity_a = MbltWorker._build_vlm_multimodal_cache_identity("session-a", [image_a])
        identity_b = MbltWorker._build_vlm_multimodal_cache_identity("session-a", [image_b])

        assert identity_a != identity_b

    def test_vlm_multimodal_cache_identity_is_stable_for_same_image_content(self) -> None:
        data = {
            "pixel_values": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "image_grid_thw": torch.tensor([1, 1, 2]),
        }

        identity_a = MbltWorker._build_vlm_multimodal_cache_identity(
            "session-a",
            [self._make_mm_feature("image", offset=1, length=2, data=data)],
        )
        identity_b = MbltWorker._build_vlm_multimodal_cache_identity(
            "session-a",
            [
                self._make_mm_feature(
                    "image",
                    offset=1,
                    length=2,
                    data={key: value.clone() for key, value in data.items()},
                )
            ],
        )

        assert identity_a == identity_b

    def test_vlm_multimodal_cache_identity_marks_unfingerprintable_feature_unresolved(self) -> None:
        identity = MbltWorker._build_vlm_multimodal_cache_identity(
            "session-a",
            [
                self._make_mm_feature(
                    "image",
                    offset=1,
                    length=2,
                    data={"pixel_values": object(), "image_grid_thw": torch.tensor([1, 1, 2])},
                )
            ],
        )

        assert identity == ("vlm", "session-a", (("image", (1, 2, None), None),))

    def _make_worker(self) -> MbltWorker:
        worker = MbltWorker.__new__(MbltWorker)
        worker.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen2"))
        worker.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=128),
            model_config=worker.model_config,
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        )
        worker.model = SimpleNamespace(config=SimpleNamespace(vocab_size=32000))
        worker.cache_model = None
        worker.max_batch_size = 1
        worker.empty_logits_processors = LogitsProcessors(None)
        worker.empty_prompt_token_ids = torch.empty((0, 0), dtype=torch.int64)
        worker.sampler = Sampler(logprobs_mode="raw_logits")
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=1, block_size=128)
        worker.prefix_cache_cost_model = PrefixCacheCostModel(block_size=128)
        worker.input_embeddings = SimpleNamespace()
        worker.print_debug = False
        worker._warned_last_logit_prompt_logprobs = False
        worker._vlm_image_positions_by_session = {}
        worker.encoder_output_cache = EncoderOutputCache(64 * 1024 * 1024)
        worker.req_states = {}
        # Room for every batch slot a test switches to after building the worker.
        worker.kv_slot_models = attach_request_caches(worker, k_per_model=64)
        return worker

    def _install_zero_forward(self, worker: MbltWorker, vocab_size: int) -> FakeForwardModel:
        """Make ``worker`` run every step through a forward returning zero logits; return it to read its calls."""
        worker.model = FakeForwardModel(
            lambda embeds, _cache_size, _slot: np.zeros((len(embeds), vocab_size), dtype=np.float32),
            config=worker.model.config,
        )
        return worker.model

    def _activate(self, worker: MbltWorker, req_id: str, req_state: RequestState, slot_id: int, tokens: int) -> None:
        """Make ``req_id``'s cache, holding ``tokens`` tokens, the one this step's infers on ``slot_id`` run on."""
        worker.req_states[req_id] = req_state
        worker._activate_request_cache(req_id, req_state, slot_id)
        req_state.kv_cache.fake_prefill(tokens)

    def _make_scheduler_output(self, num_scheduled_tokens: dict[str, int]) -> SimpleNamespace:
        return SimpleNamespace(
            finished_req_ids=[],
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[],
                num_computed_tokens=[],
                num_output_tokens=[],
                new_block_ids=[],
                resumed_req_ids=set(),
            ),
            num_scheduled_tokens=num_scheduled_tokens,
            kv_connector_metadata=None,
        )

    def _make_new_request(
        self,
        req_id: str,
        prompt_embeds: torch.Tensor,
        mm_features: list[SimpleNamespace],
        *,
        num_computed_tokens: int = 0,
        block_ids: tuple[list[int], ...] | None = None,
        block_hashes: tuple[object, ...] | None = None,
        session_id: str | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            req_id=req_id,
            sampling_params=SamplingParams.from_optional(temperature=0.0),
            prompt_token_ids=list(range(int(prompt_embeds.shape[0]))),
            prompt_embeds=prompt_embeds,
            mm_features=mm_features,
            block_ids=block_ids or ([11],),
            block_hashes=block_hashes,
            num_computed_tokens=num_computed_tokens,
            session_id=session_id,
        )

    def _make_request_state(
        self,
        worker: MbltWorker,
        sampling_params: SamplingParams,
        prompt_token_ids: list[int],
        *,
        output_token_ids: list[int] | None = None,
    ) -> RequestState:
        return RequestState(
            is_prefill=False,
            output_token_ids=output_token_ids or [],
            sampling_params=sampling_params,
            cached_sampling_state=worker._make_cached_sampling_state(sampling_params, prompt_token_ids),
            block_ids=([],),
            first_seq_blocks=(),
            first_seq_block_hashes=None,
            num_computed_tokens=0,
            num_output_tokens=0,
            prompt_embeds=np.empty((0, 1), dtype=np.float32),
            prompt_deepstack_embeds=None,
            mrope_position_delta=0,
            is_multimodal=False,
            prompt_len=0,
            prompt_token_ids=prompt_token_ids,
            cache_slot_id=None,
            vlm_session_id=None,
        )

    def _make_mm_feature(
        self,
        modality: str = "image",
        *,
        offset: int = 1,
        length: int = 2,
        is_embed: torch.Tensor | None = None,
        data: dict[str, object] | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            modality=modality,
            data=data or {},
            mm_position=SimpleNamespace(offset=offset, length=length, is_embed=is_embed),
        )

    def test_snapshot_index_can_prefer_shallower_prefix_with_more_tokens(self) -> None:
        worker = self._make_worker()
        worker.runtime_cache.store_snapshot(
            req_id="short_shared",
            blobs=make_snapshot_cache(worker, 384),
            block_ids=([1, 2, 8],),
            first_seq_blocks=(1, 2, 8),
            num_tokens=384,
        )
        short_shared = worker.runtime_cache.get_snapshot("short_shared")
        assert short_shared is not None
        worker.runtime_cache.store_snapshot(
            req_id="deep_but_short",
            blobs=make_snapshot_cache(worker, 100),
            block_ids=([1, 2, 3, 7],),
            first_seq_blocks=(1, 2, 3, 7),
            num_tokens=100,
        )
        req_state = SimpleNamespace(num_computed_tokens=300, first_seq_blocks=(1, 2, 3, 9))
        match = worker.runtime_cache.choose_snapshot(
            RuntimeCacheRequest(
                req_id="",
                block_ids=(),
                first_seq_blocks=req_state.first_seq_blocks,
                num_computed_tokens=req_state.num_computed_tokens,
            )
        )
        snapshot, matched_tokens = match
        assert snapshot is short_shared
        assert matched_tokens == 256

    def test_llm_prefix_cache_does_not_load_reused_physical_blocks_for_different_prompt_tokens(self) -> None:
        worker = self._make_worker()
        worker.runtime_cache.store_snapshot(
            req_id="old-content",
            blobs=make_snapshot_cache(worker, 4),
            block_ids=([10],),
            first_seq_blocks=(10,),
            num_tokens=4,
            cache_token_ids=(101, 102, 103, 104),
        )
        load_calls = worker.kv_slot_models[0].loads
        req_state = self._make_request_state(
            worker,
            SamplingParams.from_optional(),
            [201, 202, 203, 204],
        )
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)
        req_state.num_computed_tokens = 4

        cache_size = worker._load_snapshot_if_needed("new-content", req_state)

        assert cache_size == 0
        assert load_calls == []
        assert req_state.kv_cache.get_seq_length() == 0

    def test_short_prefix_hit_skips_load_and_keeps_snapshot(self) -> None:
        worker = self._make_worker()
        worker.runtime_cache.store_snapshot(
            req_id="shared",
            blobs=make_snapshot_cache(worker, 16),
            block_ids=([10],),
            first_seq_blocks=(10,),
            first_seq_block_hashes=("shared-block",),
            num_tokens=16,
            cache_token_ids=tuple(range(16)),
        )
        load_calls = worker.kv_slot_models[0].loads
        worker.prefix_cache_cost_model.observe_prefill(128, 20.0)
        worker.prefix_cache_cost_model.observe_load(None, 5.0)
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)
        req_state.first_seq_block_hashes = ("shared-block",)
        req_state.num_computed_tokens = 16

        cache_size = worker._load_snapshot_if_needed("request", req_state)

        assert cache_size == 0
        assert load_calls == []
        assert worker.runtime_cache.get_snapshot("shared") is not None
        assert req_state.kv_cache.get_seq_length() == 0

    def test_long_prefix_hit_loads_and_returns_suffix_start(self) -> None:
        worker = self._make_worker()
        worker.runtime_cache.store_snapshot(
            req_id="shared",
            blobs=make_snapshot_cache(worker, 128),
            block_ids=([10],),
            first_seq_blocks=(10,),
            first_seq_block_hashes=("shared-block",),
            num_tokens=128,
            cache_token_ids=tuple(range(128)),
        )
        load_calls = worker.kv_slot_models[0].loads
        worker.prefix_cache_cost_model.observe_prefill(128, 20.0)
        worker.prefix_cache_cost_model.observe_load(None, 5.0)
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(160)))
        req_state.block_ids = ([10, 11],)
        req_state.first_seq_blocks = (10, 11)
        req_state.first_seq_block_hashes = ("shared-block", "suffix-block")
        req_state.num_computed_tokens = 128

        cache_size = worker._load_snapshot_if_needed("request", req_state)

        assert cache_size == 128
        assert [cache_id for cache_id, _ in load_calls] == [0]
        assert req_state.kv_cache.get_seq_length() == 128

    def test_explicit_prompt_embeds_with_same_tokens_but_different_content_do_not_load(self) -> None:
        worker = self._make_worker()
        old_embeds = np.zeros((128, 4), dtype=np.float32)
        new_embeds = old_embeds.copy()
        new_embeds[17, 2] = 1.0
        old_req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(128)))
        old_req_state.prompt_embeds = old_embeds
        old_req_state.prompt_len = 128
        old_req_state.explicit_prompt_embeds = True
        worker.runtime_cache.store_snapshot(
            req_id="shared",
            blobs=make_snapshot_cache(worker, 128),
            block_ids=([10],),
            first_seq_blocks=(10,),
            first_seq_block_hashes=("shared-block",),
            num_tokens=128,
            cache_token_ids=tuple(range(128)),
            prompt_embed_cache_identity=worker._make_prompt_embed_cache_identity(old_req_state),
        )
        load_calls = worker.kv_slot_models[0].loads
        worker.prefix_cache_cost_model.observe_prefill(128, 20.0)
        worker.prefix_cache_cost_model.observe_load(None, 5.0)
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(128)))
        req_state.prompt_embeds = new_embeds
        req_state.prompt_len = 128
        req_state.explicit_prompt_embeds = True
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)
        req_state.first_seq_block_hashes = ("shared-block",)
        req_state.num_computed_tokens = 128

        cache_size = worker._load_snapshot_if_needed("request", req_state)

        assert cache_size == 0
        assert load_calls == []
        assert req_state.kv_cache.get_seq_length() == 0

    def test_explicit_prompt_embeds_with_identical_content_load(self) -> None:
        worker = self._make_worker()
        prompt_embeds = np.arange(128 * 4, dtype=np.float32).reshape(128, 4)
        old_req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(128)))
        old_req_state.prompt_embeds = prompt_embeds
        old_req_state.prompt_len = 128
        old_req_state.explicit_prompt_embeds = True
        worker.runtime_cache.store_snapshot(
            req_id="shared",
            blobs=make_snapshot_cache(worker, 128),
            block_ids=([10],),
            first_seq_blocks=(10,),
            first_seq_block_hashes=("shared-block",),
            num_tokens=128,
            cache_token_ids=tuple(range(128)),
            prompt_embed_cache_identity=worker._make_prompt_embed_cache_identity(old_req_state),
        )
        load_calls = worker.kv_slot_models[0].loads
        worker.prefix_cache_cost_model.observe_prefill(128, 20.0)
        worker.prefix_cache_cost_model.observe_load(None, 5.0)
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(128)))
        req_state.prompt_embeds = prompt_embeds.copy()
        req_state.prompt_len = 128
        req_state.explicit_prompt_embeds = True
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)
        req_state.first_seq_block_hashes = ("shared-block",)
        req_state.num_computed_tokens = 128

        cache_size = worker._load_snapshot_if_needed("request", req_state)

        assert cache_size == 128
        assert [cache_id for cache_id, _ in load_calls] == [0]

    def test_short_explicit_prompt_embed_hit_skips_fingerprint_when_cost_policy_skips(
        self,
        monkeypatch,
    ) -> None:
        worker = self._make_worker()
        calls = []

        def fingerprint(prompt_embeds, num_tokens):
            calls.append((prompt_embeds.shape, int(num_tokens)))
            return ("unexpected",)

        monkeypatch.setattr(worker, "_fingerprint_prompt_embed_prefix", fingerprint)
        old_req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(16)))
        old_req_state.prompt_embeds = np.zeros((16, 4), dtype=np.float32)
        old_req_state.prompt_len = 16
        old_req_state.explicit_prompt_embeds = True
        worker.runtime_cache.store_snapshot(
            req_id="shared",
            blobs=make_snapshot_cache(worker, 16),
            block_ids=([10],),
            first_seq_blocks=(10,),
            first_seq_block_hashes=("shared-block",),
            num_tokens=16,
            cache_token_ids=tuple(range(16)),
            prompt_embed_cache_identity=worker._make_prompt_embed_cache_identity(old_req_state),
        )
        load_calls = worker.kv_slot_models[0].loads
        worker.prefix_cache_cost_model.observe_prefill(128, 20.0)
        worker.prefix_cache_cost_model.observe_load(None, 5.0)
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(16)))
        req_state.prompt_embeds = np.zeros((16, 4), dtype=np.float32)
        req_state.prompt_len = 16
        req_state.explicit_prompt_embeds = True
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)
        req_state.first_seq_block_hashes = ("shared-block",)
        req_state.num_computed_tokens = 16

        cache_size = worker._load_snapshot_if_needed("request", req_state)

        assert cache_size == 0
        assert load_calls == []
        assert calls == []

    def test_explicit_prompt_embed_generated_suffix_reuses_after_prompt_boundary(self) -> None:
        worker = self._make_worker()
        prompt_embeds = np.arange(4 * 4, dtype=np.float32).reshape(4, 4)
        old_req_state = self._make_request_state(
            worker,
            SamplingParams.from_optional(),
            [101, 102, 103, 104],
            output_token_ids=[201, 202],
        )
        old_req_state.prompt_embeds = prompt_embeds
        old_req_state.prompt_len = 4
        old_req_state.explicit_prompt_embeds = True
        worker.runtime_cache.store_snapshot(
            req_id="shared",
            blobs=make_snapshot_cache(worker, 6),
            block_ids=([10, 11],),
            first_seq_blocks=(10, 11),
            first_seq_block_hashes=("shared-a", "shared-b"),
            num_tokens=6,
            cache_token_ids=worker._cache_token_ids(old_req_state, 6),
            prompt_embed_cache_identity=worker._make_prompt_embed_cache_identity(old_req_state),
        )
        load_calls = worker.kv_slot_models[0].loads
        worker.prefix_cache_cost_model = PrefixCacheCostModel(
            block_size=128,
            auto_threshold_enabled=False,
        )
        req_state = self._make_request_state(
            worker,
            SamplingParams.from_optional(),
            [301, 302, 303, 304],
            output_token_ids=[201, 202],
        )
        req_state.prompt_embeds = prompt_embeds.copy()
        req_state.prompt_len = 4
        req_state.explicit_prompt_embeds = True
        req_state.block_ids = ([10, 11],)
        req_state.first_seq_blocks = (10, 11)
        req_state.first_seq_block_hashes = ("shared-a", "shared-b")
        req_state.num_computed_tokens = 6

        cache_size = worker._load_snapshot_if_needed("request", req_state)

        assert cache_size == 6
        assert [cache_id for cache_id, _ in load_calls] == [0]

    def test_batch_prefix_cache_threshold_applies_per_cache_id(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 2
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=2, block_size=128)
        worker.prefix_cache_cost_model = PrefixCacheCostModel(block_size=128)
        worker.runtime_cache.store_snapshot(
            req_id="shared",
            blobs=make_snapshot_cache(worker, 16),
            block_ids=([10],),
            first_seq_blocks=(10,),
            num_tokens=16,
            cache_token_ids=tuple(range(16)),
        )
        load_calls = worker.kv_slot_models[0].loads
        worker.prefix_cache_cost_model.observe_prefill(128, 20.0)
        worker.prefix_cache_cost_model.observe_load(1, 5.0)
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)
        req_state.first_seq_block_hashes = ("shared-block",)
        req_state.num_computed_tokens = 16
        req_state.cache_slot_id = 1

        cache_size = worker._load_snapshot_if_needed("request", req_state, slot_id=1)

        assert cache_size == 0
        assert load_calls == []
        assert req_state.kv_cache.slot_of(0) == (0, 1)
        assert worker.runtime_cache.get_snapshot("shared") is not None

    def test_prefix_cache_manual_override_and_auto_disable(self, monkeypatch) -> None:
        cost_model = PrefixCacheCostModel(
            block_size=128,
            auto_threshold_enabled=True,
            manual_min_hit_tokens=64,
        )
        cost_model.observe_prefill(128, 20.0)
        cost_model.observe_load(None, 1.0)
        assert not cost_model.should_load(matched_tokens=16)
        assert cost_model.should_load(matched_tokens=128)

        cost_model = PrefixCacheCostModel(
            block_size=128,
            auto_threshold_enabled=False,
            manual_min_hit_tokens=None,
        )
        cost_model.observe_prefill(128, 1.0)
        cost_model.observe_load(None, 100.0)
        assert cost_model.should_load(matched_tokens=16)

        config_model = PrefixCacheCostModel.from_config(
            SimpleNamespace(
                load_config=SimpleNamespace(
                    model_loader_extra_config={
                        "prefix_cache_auto_threshold": "0",
                        "prefix_cache_min_hit_tokens": "32",
                        "prefix_cache_load_margin": "0.8",
                    }
                ),
                model_config=SimpleNamespace(model_kwargs={}, hf_overrides={}),
            ),
            block_size=128,
        )
        assert not config_model.auto_threshold_enabled
        assert config_model.manual_min_hit_tokens == 32
        assert config_model.margin == 0.8

        monkeypatch.setenv("VLLM_MBLT_PREFIX_CACHE_MIN_HIT_TOKENS", "96")
        env_model = PrefixCacheCostModel.from_config(SimpleNamespace(), block_size=128)
        assert env_model.manual_min_hit_tokens == 96

    def test_prefix_cache_calibration_uses_one_active_batch_cache_id(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 4
        worker.max_seq_len = 128
        worker.input_embeddings = torch.nn.Embedding(1, 4)
        worker.cache_model = SimpleNamespace()
        forward = self._install_zero_forward(worker, vocab_size=8)
        worker.prefix_cache_cost_model = PrefixCacheCostModel(block_size=128)

        worker._calibrate_prefix_cache_prefill_costs()

        assert forward.calls
        assert all(call == ((128, 0, 1),) for call in forward.calls)
        assert worker.prefix_cache_cost_model.prefill_ms(128) is not None

    def test_llm_prefix_cache_dump_saves_prompt_and_generated_token_identity(self) -> None:
        worker = self._make_worker()
        req_state = self._make_request_state(
            worker,
            SamplingParams.from_optional(),
            [101, 102],
            output_token_ids=[201, 202],
        )
        req_state.kv_cache = make_snapshot_cache(worker, 4)
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)

        dumped = worker._dump_snapshot("req", req_state, next_num_tokens=4)

        assert dumped
        snapshot = worker.runtime_cache.get_snapshot("req")
        assert snapshot is not None
        assert snapshot.cache_token_ids == (101, 102, 201, 202)

    def test_sampling_metadata_reuses_request_generator_and_enables_penalties(self) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(seed=123, frequency_penalty=0.5, top_k=20)
        req_state = self._make_request_state(worker, sampling_params, [11, 12, 13], output_token_ids=[21, 22])
        metadata_first = worker._make_sampling_metadata([req_state])
        metadata_second = worker._make_sampling_metadata([req_state])
        assert not metadata_first.no_penalties
        assert metadata_first.generators[0] is metadata_second.generators[0]
        assert metadata_first.prompt_token_ids.tolist() == [[11, 12, 13]]
        assert metadata_first.top_k.tolist() == [20]
        assert metadata_first.frequency_penalties.tolist() == [0.5]

    def test_sampling_metadata_skips_prompt_tensor_when_penalties_disabled(self) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional()
        req_state = self._make_request_state(worker, sampling_params, [1, 2, 3])
        metadata = worker._make_sampling_metadata([req_state])
        assert metadata.no_penalties
        assert metadata.prompt_token_ids is None

    @pytest.mark.parametrize("prompt_token_ids", ([15339, 1917], [128000, 15339, 1917]))
    def test_prompt_logprobs_for_echo_start_after_first_prompt_token(self, prompt_token_ids: list[int]) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)

        vocab_size = max(prompt_token_ids + [42]) + 1
        sequence_logits = np.full((len(prompt_token_ids), vocab_size), -10.0, dtype=np.float32)
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            sequence_logits[prompt_pos - 1, token_id] = 10.0

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=sequence_logits,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )
        assert prompt_logprobs_tensors is not None
        assert prompt_logprobs_tensors.logprob_token_ids.shape[0] == len(prompt_token_ids) - 1
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=[None],
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None, prompt_token_id_logprobs=None, new_prompt_logprobs_tensors=prompt_logprobs_tensors
            )
        )
        assert processor.prompt_logprobs is not None
        assert len(processor.prompt_logprobs) == len(prompt_token_ids)
        assert processor.prompt_logprobs[0] is None
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            assert token_id in processor.prompt_logprobs[prompt_pos]

        generated_token_id = 42
        generated_logprobs = {generated_token_id: Logprob(logprob=-0.5, rank=1, decoded_token=None)}
        completion_logprobs = OpenAIServingCompletion._create_completion_logprobs(
            OpenAIServingCompletion.__new__(OpenAIServingCompletion),
            token_ids=[*prompt_token_ids, generated_token_id],
            top_logprobs=[*processor.prompt_logprobs, generated_logprobs],
            num_output_top_logprobs=1,
            tokenizer=SimpleNamespace(decode=lambda token_id: f"token:{token_id}"),
            return_as_token_id=True,
        )
        assert completion_logprobs.token_logprobs[0] is None
        assert completion_logprobs.token_logprobs[1] is not None
        assert completion_logprobs.token_logprobs[-1] == -0.5

    @pytest.mark.parametrize("prompt_token_ids", ([15339, 1917], [128000, 15339, 1917]))
    def test_prompt_logprobs_include_actual_prompt_token_when_not_topk(self, prompt_token_ids: list[int]) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)

        top_token_id = 42
        vocab_size = max(prompt_token_ids + [top_token_id]) + 1
        sequence_logits = np.full((len(prompt_token_ids), vocab_size), -10.0, dtype=np.float32)
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            sequence_logits[prompt_pos - 1, top_token_id] = 10.0
            sequence_logits[prompt_pos - 1, token_id] = -5.0

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=sequence_logits,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=[None],
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None, prompt_token_id_logprobs=None, new_prompt_logprobs_tensors=prompt_logprobs_tensors
            )
        )

        assert processor.prompt_logprobs is not None
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            assert processor.prompt_logprobs[prompt_pos] is not None
            assert token_id in processor.prompt_logprobs[prompt_pos]
            assert top_token_id in processor.prompt_logprobs[prompt_pos]

        generated_token_id = 43
        generated_logprobs = {generated_token_id: Logprob(logprob=-0.5, rank=1, decoded_token=None)}
        completion_logprobs = OpenAIServingCompletion._create_completion_logprobs(
            OpenAIServingCompletion.__new__(OpenAIServingCompletion),
            token_ids=[*prompt_token_ids, generated_token_id],
            top_logprobs=[*processor.prompt_logprobs, generated_logprobs],
            num_output_top_logprobs=1,
            tokenizer=SimpleNamespace(decode=lambda token_id: f"token:{token_id}"),
            return_as_token_id=True,
        )
        assert completion_logprobs.token_logprobs[0] is None
        assert all(logprob is not None for logprob in completion_logprobs.token_logprobs[1:])

    @pytest.mark.parametrize("prompt_token_ids", ([64], [15339], [128000]))
    def test_echo_logprobs_one_token_prompt_serializer_keeps_first_prompt_logprob_null(
        self, prompt_token_ids: list[int]
    ) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=np.empty((0, max(prompt_token_ids) + 1), dtype=np.float32),
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )
        assert prompt_logprobs_tensors is not None

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=create_prompt_logprobs(False),
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None, prompt_token_id_logprobs=None, new_prompt_logprobs_tensors=prompt_logprobs_tensors
            )
        )
        assert processor.prompt_logprobs == [None]

        generated_token_id = 42
        generated_logprobs = {generated_token_id: Logprob(logprob=-0.25, rank=1, decoded_token=None)}
        completion_logprobs = OpenAIServingCompletion._create_completion_logprobs(
            OpenAIServingCompletion.__new__(OpenAIServingCompletion),
            token_ids=[*prompt_token_ids, generated_token_id],
            top_logprobs=[*processor.prompt_logprobs, generated_logprobs],
            num_output_top_logprobs=1,
            tokenizer=SimpleNamespace(decode=lambda token_id: f"token:{token_id}"),
            return_as_token_id=True,
        )
        assert completion_logprobs.token_logprobs == [None, -0.25]

    def test_prompt_logprobs_include_chunk_boundary_prompt_token(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103, 104]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        vocab_size = max(prompt_token_ids) + 1

        first_chunk_logits = np.full((2, vocab_size), -10.0, dtype=np.float32)
        first_chunk_logits[0, prompt_token_ids[1]] = 10.0
        first_chunk_logits[1, prompt_token_ids[2]] = 10.0

        first_chunk_prompt_logprobs = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=first_chunk_logits,
            start_idx=0,
            scheduled_end=2,
        )

        second_chunk_logits = np.full((2, vocab_size), -10.0, dtype=np.float32)
        second_chunk_logits[0, prompt_token_ids[3]] = 10.0

        second_chunk_prompt_logprobs = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=second_chunk_logits,
            start_idx=2,
            scheduled_end=len(prompt_token_ids),
        )

        assert first_chunk_prompt_logprobs is not None
        assert second_chunk_prompt_logprobs is not None
        assert first_chunk_prompt_logprobs.logprob_token_ids.shape[0] == 2
        assert second_chunk_prompt_logprobs.logprob_token_ids.shape[0] == 1
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=[None],
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None,
                prompt_token_id_logprobs=None,
                new_prompt_logprobs_tensors=first_chunk_prompt_logprobs,
            )
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None,
                prompt_token_id_logprobs=None,
                new_prompt_logprobs_tensors=second_chunk_prompt_logprobs,
            )
        )

        assert processor.prompt_logprobs is not None
        assert len(processor.prompt_logprobs) == len(prompt_token_ids)
        assert processor.prompt_logprobs[0] is None
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            assert processor.prompt_logprobs[prompt_pos] is not None
            assert token_id in processor.prompt_logprobs[prompt_pos]

    def test_prompt_logprobs_are_buffered_until_prefill_completion_for_scheduler(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103, 104]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        vocab_size = max(prompt_token_ids) + 1

        first_chunk_logits = np.full((2, vocab_size), -10.0, dtype=np.float32)
        first_chunk_logits[0, prompt_token_ids[1]] = 10.0
        first_chunk_logits[1, prompt_token_ids[2]] = 10.0

        first_scheduler_prompt_logprobs = worker._get_completed_prompt_logprobs_tensors_for_scheduler(
            req_state=req_state,
            sequence_logits=first_chunk_logits,
            start_idx=0,
            scheduled_end=2,
        )

        assert first_scheduler_prompt_logprobs is None
        assert req_state.in_progress_prompt_logprobs is not None
        assert req_state.next_prompt_logprob_pos == 3

        second_chunk_logits = np.full((2, vocab_size), -10.0, dtype=np.float32)
        second_chunk_logits[0, prompt_token_ids[3]] = 10.0

        completed_prompt_logprobs = worker._get_completed_prompt_logprobs_tensors_for_scheduler(
            req_state=req_state,
            sequence_logits=second_chunk_logits,
            start_idx=2,
            scheduled_end=len(prompt_token_ids),
        )

        assert completed_prompt_logprobs is not None
        assert completed_prompt_logprobs.logprob_token_ids.shape[0] == len(prompt_token_ids) - 1
        assert req_state.in_progress_prompt_logprobs is None
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=[None],
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None, prompt_token_id_logprobs=None, new_prompt_logprobs_tensors=completed_prompt_logprobs
            )
        )

        assert processor.prompt_logprobs is not None
        assert len(processor.prompt_logprobs) == len(prompt_token_ids)
        assert processor.prompt_logprobs[0] is None
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            assert processor.prompt_logprobs[prompt_pos] is not None
            assert token_id in processor.prompt_logprobs[prompt_pos]

    def test_completed_prompt_logprobs_wait_for_scheduler_emitted_output(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103, 104]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        vocab_size = max(prompt_token_ids) + 1

        logits = np.full((len(prompt_token_ids) - 1, vocab_size), -10.0, dtype=np.float32)
        for row, token_id in enumerate(prompt_token_ids[1:]):
            logits[row, token_id] = 10.0

        non_emitting_step_prompt_logprobs = worker._get_completed_prompt_logprobs_tensors_for_scheduler(
            req_state=req_state,
            sequence_logits=logits,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
            can_emit_output=False,
        )

        assert non_emitting_step_prompt_logprobs is None
        assert req_state.in_progress_prompt_logprobs is not None
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)

        emitting_step_prompt_logprobs = worker._get_completed_prompt_logprobs_tensors_for_scheduler(
            req_state=req_state,
            sequence_logits=None,
            start_idx=len(prompt_token_ids),
            scheduled_end=len(prompt_token_ids) + 1,
            can_emit_output=True,
        )

        assert emitting_step_prompt_logprobs is not None
        assert emitting_step_prompt_logprobs.logprob_token_ids.shape[0] == len(prompt_token_ids) - 1
        assert req_state.in_progress_prompt_logprobs is None

    def test_prompt_logprobs_replay_does_not_duplicate_emitted_positions(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103, 104]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        vocab_size = max(prompt_token_ids) + 1

        first_chunk_logits = np.full((2, vocab_size), -10.0, dtype=np.float32)
        first_chunk_logits[0, prompt_token_ids[1]] = 10.0
        first_chunk_logits[1, prompt_token_ids[2]] = 10.0
        first_chunk_prompt_logprobs = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=first_chunk_logits,
            start_idx=0,
            scheduled_end=2,
        )
        assert first_chunk_prompt_logprobs is not None
        assert first_chunk_prompt_logprobs.logprob_token_ids.shape[0] == 2

        replay_logits = np.full((3, vocab_size), -10.0, dtype=np.float32)
        replay_logits[0, prompt_token_ids[1]] = 10.0
        replay_logits[1, prompt_token_ids[2]] = 10.0
        replay_logits[2, prompt_token_ids[3]] = 10.0
        replay_prompt_logprobs = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=replay_logits,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert replay_prompt_logprobs is not None
        assert replay_prompt_logprobs.logprob_token_ids.shape[0] == 1
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=[None],
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None,
                prompt_token_id_logprobs=None,
                new_prompt_logprobs_tensors=first_chunk_prompt_logprobs,
            )
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None, prompt_token_id_logprobs=None, new_prompt_logprobs_tensors=replay_prompt_logprobs
            )
        )

        assert processor.prompt_logprobs is not None
        assert len(processor.prompt_logprobs) == len(prompt_token_ids)
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            assert processor.prompt_logprobs[prompt_pos] is not None
            assert token_id in processor.prompt_logprobs[prompt_pos]

    def test_prompt_logprobs_prefix_cache_hit_recomputes_from_start_for_contiguous_positions(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103, 104]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.num_computed_tokens = 2

        cache_size = worker._load_snapshot_if_needed("req", req_state)
        assert cache_size == 0

        vocab_size = max(prompt_token_ids) + 1
        sequence_logits = np.full((len(prompt_token_ids), vocab_size), -10.0, dtype=np.float32)
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            sequence_logits[prompt_pos - 1, token_id] = 10.0

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=sequence_logits,
            start_idx=cache_size,
            scheduled_end=len(prompt_token_ids),
        )

        assert prompt_logprobs_tensors is not None
        assert prompt_logprobs_tensors.logprob_token_ids.shape[0] == len(prompt_token_ids) - 1
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)
        assert not worker._should_recompute_prompt_logprobs_from_start(req_state)

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=[None],
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None, prompt_token_id_logprobs=None, new_prompt_logprobs_tensors=prompt_logprobs_tensors
            )
        )

        assert processor.prompt_logprobs is not None
        assert len(processor.prompt_logprobs) == len(prompt_token_ids)
        assert processor.prompt_logprobs[0] is None
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            assert processor.prompt_logprobs[prompt_pos] is not None
            assert token_id in processor.prompt_logprobs[prompt_pos]

    @pytest.mark.parametrize("prompt_token_ids", ([], [101]))
    def test_prompt_logprobs_terminal_for_empty_or_one_token_prompt(self, prompt_token_ids: list[int]) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=np.empty((0, 1), dtype=np.float32),
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )
        assert prompt_logprobs_tensors is not None
        assert prompt_logprobs_tensors.logprob_token_ids.shape[0] == 0

        req_state.num_computed_tokens = 1
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)
        assert not worker._should_recompute_prompt_logprobs_from_start(req_state)

    def test_prompt_logprobs_unavailable_logits_terminal_during_decode(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.num_computed_tokens = 2

        assert worker._should_recompute_prompt_logprobs_from_start(req_state)
        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=None,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert prompt_logprobs_tensors is None
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)
        assert not worker._should_recompute_prompt_logprobs_from_start(req_state)

    @pytest.mark.parametrize("prompt_token_ids", ([15339, 1917], [128000, 15339, 1917]))
    def test_prompt_logprobs_fallback_for_last_token_only_runtime(self, prompt_token_ids: list[int]) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)

        vocab_size = max(prompt_token_ids + [42]) + 1
        calls: list[tuple[int, int]] = []

        def infer_logits(input_embeds, deepstack_embeds, cache_size):
            assert deepstack_embeds is None
            calls.append((int(input_embeds.shape[0]), int(cache_size)))
            prompt_pos = int(cache_size) + int(input_embeds.shape[0])
            logits = np.full((1, vocab_size), -10.0, dtype=np.float32)
            logits[0, prompt_token_ids[prompt_pos]] = 10.0
            return logits

        worker._infer_logits = infer_logits

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors_with_fallback(
            req_state=req_state,
            sequence_logits=None,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert prompt_logprobs_tensors is not None
        assert prompt_logprobs_tensors.logprob_token_ids.shape[0] == len(prompt_token_ids) - 1
        assert calls == [(1, prompt_pos - 1) for prompt_pos in range(1, len(prompt_token_ids))]
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)

        processor = LogprobsProcessor(
            tokenizer=None,
            logprobs=[],
            prompt_logprobs=[None],
            cumulative_logprob=0.0,
            num_logprobs=1,
            num_prompt_logprobs=1,
        )
        processor.update_from_output(
            SimpleNamespace(
                new_logprobs=None, prompt_token_id_logprobs=None, new_prompt_logprobs_tensors=prompt_logprobs_tensors
            )
        )
        assert processor.prompt_logprobs is not None
        assert len(processor.prompt_logprobs) == len(prompt_token_ids)
        assert processor.prompt_logprobs[0] is None
        for prompt_pos, token_id in enumerate(prompt_token_ids[1:], start=1):
            assert processor.prompt_logprobs[prompt_pos] is not None
            assert token_id in processor.prompt_logprobs[prompt_pos]

        generated_token_id = 42
        generated_logprobs = {generated_token_id: Logprob(logprob=-0.25, rank=1, decoded_token=None)}
        completion_logprobs = OpenAIServingCompletion._create_completion_logprobs(
            OpenAIServingCompletion.__new__(OpenAIServingCompletion),
            token_ids=[*prompt_token_ids, generated_token_id],
            top_logprobs=[*processor.prompt_logprobs, generated_logprobs],
            num_output_top_logprobs=1,
            tokenizer=SimpleNamespace(decode=lambda token_id: f"token:{token_id}"),
            return_as_token_id=True,
        )
        assert completion_logprobs.token_logprobs[0] is None
        assert all(logprob is not None for logprob in completion_logprobs.token_logprobs[1:])
        assert completion_logprobs.token_logprobs[-1] == -0.25

    @pytest.mark.parametrize("prompt_token_ids", ([], [15339]))
    def test_prompt_logprobs_fallback_returns_none_for_empty_or_one_token_prompt(
        self, prompt_token_ids: list[int]
    ) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)

        def infer_logits(input_embeds, deepstack_embeds, cache_size):
            raise AssertionError("short prompts have no prompt positions that require fallback replay")

        worker._infer_logits = infer_logits

        fallback_logits = worker._compute_prompt_logprobs_sequence_logits_fallback(
            req_state=req_state,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )
        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors_with_fallback(
            req_state=req_state,
            sequence_logits=None,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert fallback_logits is None
        assert prompt_logprobs_tensors is None

    def test_prompt_logprobs_fallback_returns_none_after_all_prompt_positions_emitted(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.next_prompt_logprob_pos = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)

        def infer_logits(input_embeds, deepstack_embeds, cache_size):
            raise AssertionError("completed prompt logprobs should not trigger fallback replay")

        worker._infer_logits = infer_logits

        fallback_logits = worker._compute_prompt_logprobs_sequence_logits_fallback(
            req_state=req_state,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )
        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors_with_fallback(
            req_state=req_state,
            sequence_logits=None,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert fallback_logits is None
        assert prompt_logprobs_tensors is None

    def test_prompt_logprobs_fallback_preserves_multitoken_rows_for_needed_positions(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)

        vocab_size = max(prompt_token_ids) + 1
        calls: list[tuple[int, int]] = []

        def infer_logits(input_embeds, deepstack_embeds, cache_size):
            assert deepstack_embeds is None
            calls.append((int(input_embeds.shape[0]), int(cache_size)))
            prompt_pos = int(cache_size) + int(input_embeds.shape[0])
            logits = np.full((1, vocab_size), -10.0, dtype=np.float32)
            logits[0, prompt_token_ids[prompt_pos]] = 10.0
            return logits

        worker._infer_logits = infer_logits

        fallback_logits = worker._compute_prompt_logprobs_sequence_logits_fallback(
            req_state=req_state,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )
        assert fallback_logits is not None
        assert fallback_logits.shape == (len(prompt_token_ids) - 1, vocab_size)
        assert calls == [(1, prompt_pos - 1) for prompt_pos in range(1, len(prompt_token_ids))]

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=fallback_logits,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )
        assert prompt_logprobs_tensors is not None
        assert prompt_logprobs_tensors.logprob_token_ids.shape[0] == len(prompt_token_ids) - 1
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)

    def test_prompt_logprobs_fallback_replay_work_is_linear_for_long_prompt(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = list(range(101, 133))
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)

        vocab_size = max(prompt_token_ids) + 1
        calls: list[tuple[int, int]] = []

        def infer_logits(input_embeds, deepstack_embeds, cache_size):
            assert deepstack_embeds is None
            submitted_tokens = int(input_embeds.shape[0])
            cache_size = int(cache_size)
            calls.append((submitted_tokens, cache_size))
            prompt_pos = cache_size + submitted_tokens
            logits = np.full((1, vocab_size), -10.0, dtype=np.float32)
            logits[0, prompt_token_ids[prompt_pos]] = 10.0
            return logits

        worker._infer_logits = infer_logits

        fallback_logits = worker._compute_prompt_logprobs_sequence_logits_fallback(
            req_state=req_state,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert fallback_logits is not None
        assert fallback_logits.shape == (len(prompt_token_ids) - 1, vocab_size)
        assert calls == [(1, prompt_pos - 1) for prompt_pos in range(1, len(prompt_token_ids))]
        assert sum(submitted_tokens for submitted_tokens, _cache_size in calls) == len(prompt_token_ids) - 1
        assert sum(submitted_tokens for submitted_tokens, _cache_size in calls) < len(prompt_token_ids) * 2
        assert sum(submitted_tokens for submitted_tokens, _cache_size in calls) != sum(range(1, len(prompt_token_ids)))

    def test_prompt_logprobs_fallback_uses_incremental_batch_cache_slot(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103, 104]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)

        vocab_size = max(prompt_token_ids) + 1
        calls: list[tuple[int, int, int]] = []

        def infer_logits_batch(input_embeds_batch, cache_sizes, cache_ids, deepstack_embeds_batch=None):
            assert len(input_embeds_batch) == len(cache_sizes) == len(cache_ids) == 1
            submitted_tokens = int(input_embeds_batch[0].shape[0])
            cache_size = int(cache_sizes[0])
            cache_id = int(cache_ids[0])
            calls.append((submitted_tokens, cache_size, cache_id))
            prompt_pos = cache_size + submitted_tokens
            logits = np.full((vocab_size,), -10.0, dtype=np.float32)
            logits[prompt_token_ids[prompt_pos]] = 10.0
            return [logits]

        worker._infer_logits_batch = infer_logits_batch

        fallback_logits = worker._compute_prompt_logprobs_sequence_logits_fallback(
            req_state=req_state,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
            cache_id=7,
        )

        assert fallback_logits is not None
        assert fallback_logits.shape == (len(prompt_token_ids) - 1, vocab_size)
        assert calls == [(1, prompt_pos - 1, 7) for prompt_pos in range(1, len(prompt_token_ids))]

    def test_prompt_logprobs_fallback_batches_replay_across_requests(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 2
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        prompt_token_ids_by_cache_id = {
            11: [101, 102, 103, 104],
            12: [201, 202, 203],
            13: [301, 302, 303, 304],
        }
        req_states: list[RequestState] = []
        for prompt_token_ids in prompt_token_ids_by_cache_id.values():
            req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
            req_state.prompt_len = len(prompt_token_ids)
            req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)
            req_states.append(req_state)

        vocab_size = 400
        calls: list[tuple[tuple[int, int, int], ...]] = []

        def infer_logits_batch(input_embeds_batch, cache_sizes, cache_ids):
            calls.append(
                tuple(
                    (int(input_embeds.shape[0]), int(cache_size), int(cache_id))
                    for input_embeds, cache_size, cache_id in zip(input_embeds_batch, cache_sizes, cache_ids)
                )
            )
            logits_batch = []
            for input_embeds, cache_size, cache_id in zip(input_embeds_batch, cache_sizes, cache_ids):
                prompt_pos = int(cache_size) + int(input_embeds.shape[0])
                logits = np.full((vocab_size,), -10.0, dtype=np.float32)
                logits[prompt_token_ids_by_cache_id[int(cache_id)][prompt_pos]] = 10.0
                logits_batch.append(logits)
            return logits_batch

        worker._infer_logits_batch = infer_logits_batch

        fallback_logits = worker._compute_prompt_logprobs_sequence_logits_fallback_batch(
            [
                (0, req_states[0], 0, req_states[0].prompt_len, 11),
                (1, req_states[1], 0, req_states[1].prompt_len, 12),
                (2, req_states[2], 0, req_states[2].prompt_len, 13),
            ]
        )

        assert set(fallback_logits) == {0, 1, 2}
        assert fallback_logits[0].shape == (3, vocab_size)
        assert fallback_logits[1].shape == (2, vocab_size)
        assert fallback_logits[2].shape == (3, vocab_size)
        assert calls == [
            ((1, 0, 11), (1, 0, 12)),
            ((1, 0, 13),),
            ((1, 1, 11), (1, 1, 12)),
            ((1, 1, 13),),
            ((1, 2, 11), (1, 2, 13)),
        ]

        for output_index, req_state in enumerate(req_states):
            prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
                req_state=req_state,
                sequence_logits=fallback_logits[output_index],
                start_idx=0,
                scheduled_end=req_state.prompt_len,
            )
            assert prompt_logprobs_tensors is not None
            assert prompt_logprobs_tensors.logprob_token_ids.shape[0] == len(req_state.prompt_token_ids) - 1
            assert req_state.next_prompt_logprob_pos == len(req_state.prompt_token_ids)

    def test_prompt_logprob_microsteps_do_not_submit_long_batch_param(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 2
        prompt_token_ids = list(range(300))
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(2, 320)])
        forward = self._install_zero_forward(worker, vocab_size=320)
        self._activate(worker, "req", req_state, 7, 256)

        outputs = worker._run_prompt_logprob_microsteps_batch([(0, "req", req_state, 256, 258, 7)])

        assert set(outputs) == {0}
        assert forward.calls == [((1, 256, 7),), ((1, 257, 7),)]

    def test_prompt_logprob_microsteps_batch_requests_up_to_max_batch_size(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 2
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_states: list[RequestState] = []
        for base in (10, 20, 30):
            prompt_token_ids = [base, base + 1, base + 2]
            req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
            req_state.prompt_len = len(prompt_token_ids)
            req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)
            req_states.append(req_state)

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(2, 64)])
        forward = self._install_zero_forward(worker, vocab_size=64)
        for req_id, req_state, slot_id in zip(("req-a", "req-b", "req-c"), req_states, (11, 12, 13)):
            self._activate(worker, req_id, req_state, slot_id, 0)

        outputs = worker._run_prompt_logprob_microsteps_batch(
            [
                (0, "req-a", req_states[0], 0, 2, 11),
                (1, "req-b", req_states[1], 0, 2, 12),
                (2, "req-c", req_states[2], 0, 2, 13),
            ]
        )

        assert set(outputs) == {0, 1, 2}
        assert forward.calls == [
            ((1, 0, 11), (1, 0, 12)),
            ((1, 0, 13),),
            ((1, 1, 11), (1, 1, 12)),
            ((1, 1, 13),),
        ]

    def test_normal_long_prefill_is_submitted_in_per_request_chunks(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 4
        worker.vllm_config.scheduler_config.long_prefill_token_threshold = 128
        worker.req_states = {}
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=4, block_size=128)
        worker.print_debug = False
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(4, 16)])

        sampling_params = SamplingParams.from_optional(temperature=0.0)
        req_state = self._make_request_state(worker, sampling_params, list(range(300)))
        req_state.prompt_len = 300
        req_state.prompt_embeds = np.ones((300, 4), dtype=np.float32)
        req_state.cache_slot_id = 0
        worker.req_states = {"long": req_state}

        calls: list[tuple[tuple[int, int, int], ...]] = []

        def infer_chunk(input_embeds_batch, cache_sizes, cache_ids, keep_sequence_logits=None):
            calls.append(
                tuple(
                    (int(input_embeds.shape[0]), int(cache_size), int(cache_id))
                    for input_embeds, cache_size, cache_id in zip(input_embeds_batch, cache_sizes, cache_ids)
                )
            )
            return [
                InferenceLogits(
                    last_token_logits=np.full(16, int(cache_size) + int(input_embeds.shape[0]), dtype=np.float32),
                    full_sequence_logits=np.zeros((int(input_embeds.shape[0]), 16), dtype=np.float32),
                )
                for input_embeds, cache_size in zip(input_embeds_batch, cache_sizes)
            ]

        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)
        worker._infer_logits_batch_with_sequence = infer_chunk
        worker._make_sampling_metadata = lambda _states: None
        worker._sample_next_token = lambda _logits, _metadata: SimpleNamespace(
            sampled_token_ids=torch.tensor([[9]], dtype=torch.int64),
            logprobs_tensors=None,
        )

        output = worker.execute_model(self._make_scheduler_output({"long": 300}))

        assert output is not None
        assert calls == [((128, 0, 0),), ((128, 128, 0),), ((44, 256, 0),)]
        assert max(sequence_length for call in calls for sequence_length, _cache_size, _cache_id in call) <= 128
        assert req_state.num_computed_tokens == 300
        assert output.sampled_token_ids[output.req_id_to_index["long"]] == [9]

    def test_multiple_normal_long_prefills_are_grouped_per_chunk(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 2
        worker.vllm_config.scheduler_config.long_prefill_token_threshold = 128
        worker.req_states = {}
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=2, block_size=128)
        worker.print_debug = False
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(2, 16)])

        sampling_params = SamplingParams.from_optional(temperature=0.0)
        req_a_state = self._make_request_state(worker, sampling_params, list(range(260)))
        req_b_state = self._make_request_state(worker, sampling_params, list(range(1000, 1260)))
        for slot_id, req_state in enumerate((req_a_state, req_b_state)):
            req_state.prompt_len = 260
            req_state.prompt_embeds = np.ones((260, 4), dtype=np.float32)
            req_state.cache_slot_id = slot_id
        worker.req_states = {"req-a": req_a_state, "req-b": req_b_state}

        calls: list[tuple[tuple[int, int, int], ...]] = []

        def infer_chunk(input_embeds_batch, cache_sizes, cache_ids, keep_sequence_logits=None):
            calls.append(
                tuple(
                    (int(input_embeds.shape[0]), int(cache_size), int(cache_id))
                    for input_embeds, cache_size, cache_id in zip(input_embeds_batch, cache_sizes, cache_ids)
                )
            )
            return [
                InferenceLogits(
                    last_token_logits=np.full(16, int(cache_id), dtype=np.float32),
                    full_sequence_logits=None,
                )
                for cache_id in cache_ids
            ]

        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)
        worker._infer_logits_batch_with_sequence = infer_chunk
        worker._make_sampling_metadata = lambda _states: None
        worker._sample_next_token = lambda _logits, _metadata: SimpleNamespace(
            sampled_token_ids=torch.tensor([[7], [8]], dtype=torch.int64),
            logprobs_tensors=None,
        )

        output = worker.execute_model(self._make_scheduler_output({"req-a": 260, "req-b": 260}))

        assert output is not None
        assert calls == [
            ((128, 0, 0), (128, 0, 1)),
            ((128, 128, 0), (128, 128, 1)),
            ((4, 256, 0), (4, 256, 1)),
        ]
        assert req_a_state.num_computed_tokens == 260
        assert req_b_state.num_computed_tokens == 260
        assert output.sampled_token_ids[output.req_id_to_index["req-a"]] == [7]
        assert output.sampled_token_ids[output.req_id_to_index["req-b"]] == [8]

    def test_mixed_batch_keeps_normal_chunks_and_microsteps_prompt_logprobs_in_order(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 2
        worker.vllm_config.scheduler_config.long_prefill_token_threshold = 128
        worker.req_states = {}
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=2, block_size=128)
        worker.print_debug = False
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(2, 16)])

        normal_params = SamplingParams.from_optional(temperature=0.0)
        prompt_params = SamplingParams.from_optional(temperature=0.0, prompt_logprobs=1)
        normal_state = self._make_request_state(worker, normal_params, list(range(260)))
        prompt_state = self._make_request_state(worker, prompt_params, [4, 5, 6])
        normal_state.prompt_len = 260
        normal_state.prompt_embeds = np.ones((260, 4), dtype=np.float32)
        prompt_state.prompt_len = 3
        prompt_state.prompt_embeds = np.ones((3, 4), dtype=np.float32)
        for slot_id, req_state in enumerate((normal_state, prompt_state)):
            req_state.cache_slot_id = slot_id
        worker.req_states = {"normal": normal_state, "prompt": prompt_state}

        chunk_calls: list[tuple[int, int, int]] = []
        micro_calls: list[tuple[tuple[int, int, int], ...]] = []

        def load_snapshot(_req_id, req_state, **_kwargs):
            return int(req_state.num_computed_tokens)

        def infer_chunk(input_embeds_batch, cache_sizes, cache_ids, keep_sequence_logits=None):
            chunk_calls.extend(
                (int(input_embeds.shape[0]), int(cache_size), int(cache_id))
                for input_embeds, cache_size, cache_id in zip(input_embeds_batch, cache_sizes, cache_ids)
            )
            return [
                InferenceLogits(last_token_logits=np.zeros(16, dtype=np.float32), full_sequence_logits=None)
                for _input_embeds in input_embeds_batch
            ]

        def infer_micro(input_embeds_batch, cache_sizes, cache_ids):
            micro_calls.append(
                tuple(
                    (int(input_embeds.shape[0]), int(cache_size), int(cache_id))
                    for input_embeds, cache_size, cache_id in zip(input_embeds_batch, cache_sizes, cache_ids)
                )
            )
            return [np.zeros(16, dtype=np.float32) for _ in input_embeds_batch]

        worker._load_snapshot_if_needed = load_snapshot
        worker._infer_logits_batch_with_sequence = infer_chunk
        worker._infer_logits_batch = infer_micro
        worker._make_sampling_metadata = lambda _states: None
        worker._sample_next_token = lambda _logits, _metadata: SimpleNamespace(
            sampled_token_ids=torch.tensor([[7], [8]], dtype=torch.int64),
            logprobs_tensors=None,
        )

        output = worker.execute_model(
            SimpleNamespace(
                finished_req_ids=[],
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    num_computed_tokens=[],
                    num_output_tokens=[],
                    new_block_ids=[],
                    resumed_req_ids=set(),
                ),
                num_scheduled_tokens={"normal": 260, "prompt": 3},
                kv_connector_metadata=None,
            )
        )

        assert output is not None
        assert chunk_calls == [(128, 0, 0), (128, 128, 0), (4, 256, 0)]
        assert micro_calls == [((1, 0, 1),), ((1, 1, 1),), ((1, 2, 1),)]
        assert normal_state.num_computed_tokens == 260
        assert prompt_state.num_computed_tokens == 3
        assert "prompt" in output.prompt_logprobs_dict
        assert output.req_ids == ["normal", "prompt"]
        assert output.sampled_token_ids[output.req_id_to_index["normal"]] == [7]
        assert output.sampled_token_ids[output.req_id_to_index["prompt"]] == [8]

    def test_sampling_metadata_specific_tokens_follow_sampling_order(self) -> None:
        worker = self._make_worker()
        candidate_state = self._make_request_state(
            worker, SamplingParams.from_optional(logprob_token_ids=[7, 3]), [1, 2]
        )
        ordinary_state = self._make_request_state(worker, SamplingParams.from_optional(), [3, 4])

        assert worker._make_sampling_metadata([candidate_state, ordinary_state]).logprob_token_ids == {0: [7, 3]}
        assert worker._make_sampling_metadata([ordinary_state, candidate_state]).logprob_token_ids == {1: [7, 3]}
        assert worker._make_sampling_metadata([ordinary_state]).logprob_token_ids is None
        empty_state = self._make_request_state(worker, SamplingParams.from_optional(logprob_token_ids=[]), [1])
        assert worker._make_sampling_metadata([empty_state]).logprob_token_ids == {0: []}

    @pytest.mark.parametrize(
        "request_order",
        [
            ("prefill", "sample-a", "ordinary", "sample-b", "plain", "empty"),
            ("plain", "sample-b", "prefill", "empty", "ordinary", "sample-a"),
        ],
    )
    @pytest.mark.parametrize("include_num_logprobs", [False, True])
    def test_specific_token_logprobs_survive_chunked_prefill_and_batch_output(
        self, request_order: tuple[str, ...], include_num_logprobs: bool
    ) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 6
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=6, block_size=128)
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(6, 16)])
        worker.sampler.pin_memory = False
        candidate_ids = {"prefill": [5, 7], "sample-a": [1, 3], "sample-b": [2, 4, 6], "empty": []}
        slot_logits = {}
        for slot_id, req_id in enumerate((*candidate_ids, "ordinary", "plain")):
            candidates = candidate_ids.get(req_id)
            num_logprobs = len(candidates) if candidates is not None and include_num_logprobs else None
            sampling_params = SamplingParams.from_optional(
                temperature=0.0,
                logprobs=2 if req_id == "ordinary" else num_logprobs,
                logprob_token_ids=candidates,
            )
            prompt = [1, 2, 3, 4, 5] if req_id == "prefill" else [6, 7, 8]
            req_state = self._make_request_state(worker, sampling_params, prompt)
            req_state.prompt_embeds = np.ones((len(prompt), 4), dtype=np.float32)
            req_state.prompt_len = len(prompt)
            req_state.cache_slot_id = slot_id
            worker.req_states[req_id] = req_state
            slot_logits[slot_id] = np.arange(16, dtype=np.float32) * (slot_id + 1) / 4

        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)
        forward_model = FakeForwardModel(
            lambda _embeds, _cache_size, slot_id: slot_logits[slot_id].copy(), config=worker.model.config
        )
        worker.model = forward_model

        def assert_candidate_logprobs(output, req_id: str) -> None:
            req_index = output.req_id_to_index[req_id]
            row = output.logprobs.slice_request(req_index, 1)
            expected_ids = candidate_ids[req_id]
            assert row.logprob_token_ids[0, : len(expected_ids) + 1].tolist() == [15, *expected_ids]
            slot_id = worker.req_states[req_id].cache_slot_id
            expected_logprobs = torch.log_softmax(torch.from_numpy(slot_logits[slot_id]), dim=-1)
            torch.testing.assert_close(
                torch.from_numpy(row.logprobs[0, : len(expected_ids) + 1]), expected_logprobs[[15, *expected_ids]]
            )

        output = worker.execute_model(self._make_scheduler_output(dict.fromkeys(request_order, 3)))
        assert forward_model.calls == [
            tuple((3, 0, worker.req_states[req_id].cache_slot_id) for req_id in request_order)
        ]
        assert all(state.kv_cache.get_seq_length() == 3 for state in worker.req_states.values())
        assert output is not None
        assert output.logprobs is not None
        assert output.sampled_token_ids[output.req_id_to_index["prefill"]] == []
        assert output.logprobs.slice_request(output.req_id_to_index["prefill"], 0).logprob_token_ids.shape[0] == 0
        for req_id in ("sample-a", "sample-b", "empty"):
            assert_candidate_logprobs(output, req_id)
        empty_row = output.logprobs.slice_request(output.req_id_to_index["empty"], 1)
        assert np.isneginf(empty_row.logprobs[0, 1:]).all()
        ordinary_row = output.logprobs.slice_request(output.req_id_to_index["ordinary"], 1)
        assert ordinary_row.logprob_token_ids[0, :3].tolist() == [15, 15, 14]
        ordinary_logits = slot_logits[worker.req_states["ordinary"].cache_slot_id]
        torch.testing.assert_close(
            torch.from_numpy(ordinary_row.logprobs[0, :3]),
            torch.log_softmax(torch.from_numpy(ordinary_logits), dim=-1)[[15, 15, 14]],
        )
        assert worker.req_states["plain"].sampling_params.logprobs is None
        assert worker.req_states["plain"].sampling_params.logprob_token_ids is None
        assert output.sampled_token_ids[output.req_id_to_index["plain"]] == [15]

        # The request retains its candidate IDs while an earlier prefill chunk emits no token.
        output = worker.execute_model(self._make_scheduler_output({"prefill": 2}))
        assert len(forward_model.calls) == 2
        assert forward_model.calls[1] == ((2, 3, worker.req_states["prefill"].cache_slot_id),)
        assert worker.req_states["prefill"].kv_cache.get_seq_length() == 5
        assert all(
            state.kv_cache.get_seq_length() == 3 for req_id, state in worker.req_states.items() if req_id != "prefill"
        )
        assert output is not None
        assert output.logprobs is not None
        assert_candidate_logprobs(output, "prefill")

    def test_specific_token_logprobs_do_not_change_seeded_sampling(self) -> None:
        outputs = []
        generator_states = []
        for candidates in (None, [1, 3]):
            worker = self._make_worker()
            worker.model.config.vocab_size = 16
            worker.sampler.pin_memory = False
            states = [
                self._make_request_state(
                    worker,
                    SamplingParams.from_optional(temperature=0.8, seed=seed, logprobs=2, logprob_token_ids=ids),
                    [1, 2],
                )
                for seed, ids in ((123, candidates), (456, None))
            ]
            metadata = worker._make_sampling_metadata(states)
            logits = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 8
            outputs.append(worker._sample_next_token(logits, metadata).sampled_token_ids)
            generator_states.append([state.cached_sampling_state.generator.get_state() for state in states])
            assert metadata.logprob_token_ids == ({0: [1, 3]} if candidates is not None else None)
        assert torch.equal(outputs[0], outputs[1])
        for ordinary_state, specific_state in zip(*generator_states):
            assert torch.equal(ordinary_state, specific_state)

    def test_mixed_batch_logprobs_align_with_full_req_ids(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 3
        worker.req_states = {}
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=3, block_size=128)
        worker.print_debug = False
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(3, 16)])

        sampling_params = SamplingParams.from_optional(temperature=0.0, logprobs=1)
        prefill_state = self._make_request_state(worker, sampling_params, [1, 2, 3, 4, 5])
        sample_a_state = self._make_request_state(worker, sampling_params, [6, 7, 8])
        sample_b_state = self._make_request_state(worker, sampling_params, [9, 10, 11])
        for slot_id, req_state in enumerate((prefill_state, sample_a_state, sample_b_state)):
            req_state.prompt_embeds = np.ones((len(req_state.prompt_token_ids), 4), dtype=np.float32)
            req_state.prompt_len = len(req_state.prompt_token_ids)
            req_state.cache_slot_id = slot_id
        worker.req_states = {
            "prefill": prefill_state,
            "sample-a": sample_a_state,
            "sample-b": sample_b_state,
        }

        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)
        worker._infer_logits_batch_with_sequence = lambda input_embeds_batch, cache_sizes, cache_ids, **_kwargs: [
            InferenceLogits(last_token_logits=np.zeros(16, dtype=np.float32), full_sequence_logits=None)
            for _ in input_embeds_batch
        ]
        worker._make_sampling_metadata = lambda _states: None
        worker._sample_next_token = lambda _logits, _metadata: SimpleNamespace(
            sampled_token_ids=torch.tensor([[12], [13]], dtype=torch.int64),
            logprobs_tensors=LogprobsTensors(
                logprob_token_ids=torch.tensor([[12, 1], [13, 2]], dtype=torch.int32),
                logprobs=torch.tensor([[-0.1, -1.0], [-0.2, -2.0]], dtype=torch.float32),
                selected_token_ranks=torch.tensor([1, 1], dtype=torch.int32),
            ),
        )

        output = worker.execute_model(
            SimpleNamespace(
                finished_req_ids=[],
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[],
                    num_computed_tokens=[],
                    num_output_tokens=[],
                    new_block_ids=[],
                    resumed_req_ids=set(),
                ),
                num_scheduled_tokens={"prefill": 3, "sample-a": 3, "sample-b": 3},
                kv_connector_metadata=None,
            )
        )

        assert output is not None
        assert output.req_ids == ["prefill", "sample-a", "sample-b"]
        assert output.logprobs is not None
        assert output.logprobs.cu_num_generated_tokens == [0, 0, 1, 2]
        # The scheduler reads each request's rows as slice_request(index, number of generated tokens).
        assert output.logprobs.slice_request(0, 0).logprob_token_ids.shape[0] == 0
        assert output.logprobs.slice_request(1, 1).logprob_token_ids.tolist() == [[12, 1]]
        assert output.logprobs.slice_request(2, 1).logprob_token_ids.tolist() == [[13, 2]]

    def test_last_logit_prompt_logprob_microstep_warning_emitted_once(self, caplog) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 1
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, [1, 2])
        req_state.prompt_len = 2
        req_state.prompt_embeds = np.ones((2, 4), dtype=np.float32)

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, 8)])
        self._install_zero_forward(worker, vocab_size=8)
        self._activate(worker, "req", req_state, 0, 0)

        caplog.set_level("WARNING")
        worker._run_prompt_logprob_microsteps_batch([(0, "req", req_state, 0, 1, 0)])
        worker._run_prompt_logprob_microsteps_batch([(0, "req", req_state, 1, 2, 0)])

        warning_records = [
            record
            for record in caplog.records
            if "Prompt logprobs on last-logit MBLT/MXQ outputs use a slower 1-token microstep path"
            in record.getMessage()
        ]
        assert len(warning_records) == 1

    def test_prompt_logprobs_unsupported_logits_shape_terminal_during_decode(self) -> None:
        worker = self._make_worker()
        prompt_token_ids = [101, 102, 103]
        sampling_params = SamplingParams.from_optional(logprobs=1, prompt_logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.num_computed_tokens = 2

        assert worker._should_recompute_prompt_logprobs_from_start(req_state)
        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=np.empty((1, 1, 1), dtype=np.float32),
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert prompt_logprobs_tensors is None
        assert req_state.next_prompt_logprob_pos == len(prompt_token_ids)
        assert not worker._should_recompute_prompt_logprobs_from_start(req_state)

    def test_runtime_last_token_shape_is_not_prompt_sequence_logits_for_batch1_single_core(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 1
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, 8)])

        assert worker._runtime_output_logits_mode(input_seq_len=1) == "last_token"

    def test_runtime_full_sequence_shape_is_preserved_for_prompt_logprobs(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 1
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(-1, 8)])

        assert worker._runtime_output_logits_mode(input_seq_len=3) == "full_sequence"

    def test_batch1_single_core_echo_prompt_logprobs_microstep_live_cache_not_final_row(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 1
        worker.req_states = {}
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=1, block_size=128)
        worker.print_debug = False

        # The simple prompt mirrors "The capital of France is" tokenized into a
        # short sequence for this worker-level regression.  Requesting both
        # logprobs and prompt_logprobs corresponds to OpenAI completions
        # echo=true, logprobs=5, max_tokens=1.
        prompt_token_ids = [101, 102, 103, 104]
        generated_token_id = 7
        vocab_size = 128
        sampling_params = SamplingParams.from_optional(temperature=0.0, logprobs=5, prompt_logprobs=5)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)
        worker.req_states = {"france": req_state}

        infer_calls: list[tuple[int, int]] = []

        def step(input_embeds, cache_size, _slot):
            sequence_length = int(input_embeds.shape[0])
            infer_calls.append((sequence_length, cache_size))
            prompt_pos = cache_size + sequence_length
            if prompt_pos >= len(prompt_token_ids):
                logits = np.full((1, vocab_size), -40.0, dtype=np.float32)
                logits[0, generated_token_id] = 40.0
                # This is the repeated final-position top token observed in the
                # bug.  It must remain only the generated-token distribution and
                # must not be copied to every echoed prompt position.
                logits[0, 10] = 39.0
                return [logits]

            logits = np.full((1, vocab_size), -40.0, dtype=np.float32)
            logits[0, prompt_token_ids[prompt_pos]] = 40.0
            logits[0, 20 + prompt_pos] = 39.0
            return [logits]

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, vocab_size)])
        worker.model = FakeForwardModel(step, config=worker.model.config)
        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)

        output = worker.execute_model(self._make_scheduler_output({"france": len(prompt_token_ids)}))

        assert output is not None
        assert infer_calls == [(1, pos) for pos in range(len(prompt_token_ids))]
        assert all(sequence_length == 1 for sequence_length, _cache_size in infer_calls)
        assert output.sampled_token_ids[output.req_id_to_index["france"]] == [generated_token_id]
        assert output.logprobs is not None
        assert output.prompt_logprobs_dict.keys() == {"france"}

        prompt_logprobs_tensors = output.prompt_logprobs_dict["france"]
        prompt_top_ids = prompt_logprobs_tensors.logprob_token_ids[:, 0].tolist()
        assert prompt_top_ids == prompt_token_ids[1:]
        assert len({tuple(row.tolist()) for row in prompt_logprobs_tensors.logprob_token_ids}) > 1
        assert all(10 not in row.tolist() for row in prompt_logprobs_tensors.logprob_token_ids)
        assert output.logprobs.logprob_token_ids.tolist()[0][0] == generated_token_id

    def test_chat_template_echo_prompt_logprobs_do_not_reuse_repeated_final_top_token(self) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(logprobs=5, prompt_logprobs=5)
        # Token IDs stand in for the Llama chat-template repro prompt with
        # special tokens.  The regression checks prompt-position alignment, not
        # tokenizer-specific decoding.
        prompt_token_ids = [128000, 128006, 9125, 128007, 271, 387, 4320, 128009, 128006, 882, 128007, 271, 9906, 1917]
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        vocab_size = max(prompt_token_ids) + 32
        repeated_final_top_id = 271

        prompt_rows = np.full((len(prompt_token_ids) - 1, vocab_size), -40.0, dtype=np.float32)
        for row, token_id in enumerate(prompt_token_ids[1:]):
            prompt_rows[row, repeated_final_top_id] = -5.0
            prompt_rows[row, token_id] = 5.0 + row

        prompt_logprobs_tensors = worker._get_prompt_logprobs_tensors(
            req_state=req_state,
            sequence_logits=prompt_rows,
            start_idx=0,
            scheduled_end=len(prompt_token_ids),
        )

        assert prompt_logprobs_tensors is not None
        top_token_rows = [tuple(row.tolist()) for row in prompt_logprobs_tensors.logprob_token_ids]
        assert len(set(top_token_rows)) > 1
        assert prompt_logprobs_tensors.logprob_token_ids[:, 0].tolist() == prompt_token_ids[1:]
        repeated_final_top_count = sum(
            repeated_final_top_id == int(row[0]) for row in prompt_logprobs_tensors.logprob_token_ids
        )
        assert repeated_final_top_count < len(prompt_token_ids) - 1

    @pytest.mark.parametrize(
        ("name", "prompt_token_ids", "repeated_final_top_id"),
        [
            ("simple_fact", [101, 102, 103, 104, 105, 106], 201),
            ("repeat", [301, 302, 303, 304, 305, 306, 307, 308], 303),
            (
                "llama_chat",
                [128000, 128006, 9125, 128007, 271, 387, 4320, 128009, 128006, 882, 128007, 271, 9906, 1917],
                9906,
            ),
        ],
    )
    def test_echo_prompt_logprob_microsteps_keep_each_position_row(
        self,
        name: str,
        prompt_token_ids: list[int],
        repeated_final_top_id: int,
    ) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 1
        worker.req_states = {}
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=1, block_size=128)
        worker.print_debug = False

        generated_token_id = 7
        vocab_size = max(max(prompt_token_ids), repeated_final_top_id, generated_token_id) + 16
        sampling_params = SamplingParams.from_optional(temperature=0.0, logprobs=5, prompt_logprobs=5)
        req_state = self._make_request_state(worker, sampling_params, prompt_token_ids)
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)
        worker.req_states = {name: req_state}

        infer_calls: list[tuple[int, int]] = []

        def make_logits(cache_size: int, sequence_length: int) -> np.ndarray:
            prompt_pos = cache_size + sequence_length
            logits = np.full((1, vocab_size), -40.0, dtype=np.float32)
            if prompt_pos >= len(prompt_token_ids):
                # Final prefill/assistant-first distribution.  If prompt rows are
                # views into a reused backend output buffer, this row is later
                # observed at most/all echo prompt positions.
                logits[0, generated_token_id] = 40.0
                logits[0, repeated_final_top_id] = 39.0
            else:
                # Position-specific prefill distribution that predicts prompt
                # token i from logits row i - 1.
                logits[0, prompt_token_ids[prompt_pos]] = 40.0
                logits[0, (20 + prompt_pos) % vocab_size] = 39.0
            return logits

        def step(input_embeds, cache_size, _slot):
            infer_calls.append((int(input_embeds.shape[0]), cache_size))
            return make_logits(cache_size, int(input_embeds.shape[0]))

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, vocab_size)])
        worker.model = FakeForwardModel(step, config=worker.model.config)
        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)

        output = worker.execute_model(self._make_scheduler_output({name: len(prompt_token_ids)}))

        assert output is not None
        assert infer_calls == [(1, pos) for pos in range(len(prompt_token_ids))]
        assert output.sampled_token_ids[output.req_id_to_index[name]] == [generated_token_id]
        assert output.logprobs is not None
        assert output.logprobs.logprob_token_ids.tolist()[0][0] == generated_token_id
        assert output.prompt_logprobs_dict.keys() == {name}

        prompt_logprobs_tensors = output.prompt_logprobs_dict[name]
        prompt_top_ids = prompt_logprobs_tensors.logprob_token_ids[:, 0].tolist()

        assert prompt_top_ids == prompt_token_ids[1:]
        assert len(set(prompt_top_ids)) > 1
        assert prompt_top_ids != [generated_token_id] * (len(prompt_token_ids) - 1)
        assert prompt_top_ids != [repeated_final_top_id] * (len(prompt_token_ids) - 1)
        final_top_count = sum(token_id in (generated_token_id, repeated_final_top_id) for token_id in prompt_top_ids)
        assert final_top_count < len(prompt_top_ids) - 1

    def test_batch_2d_output_shape_is_treated_as_last_token_even_when_seq_len_matches_batch(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 2
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(2, 8)])

        assert worker._runtime_output_logits_mode(input_seq_len=2) == "last_token"

    def test_batch_3d_output_shape_does_not_force_full_sequence_mode(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 16

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, 128, 8)])
        assert worker._runtime_output_logits_mode(input_seq_len=128) == "unknown"

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, -1, 8)])
        assert worker._runtime_output_logits_mode(input_seq_len=128) == "unknown"

    def test_batch_3d_prompt_logprobs_use_microsteps(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 16
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, 128, 8)])
        req_state = self._make_request_state(
            worker,
            SamplingParams.from_optional(prompt_logprobs=1),
            list(range(512)),
        )

        assert worker._needs_last_logit_prompt_logprob_microsteps(req_state, sequence_length=128)

    def _install_fake_batch_mxq(
        self,
        worker: MbltWorker,
        *,
        full_logits: bool,
        vocab_size: int,
        max_batch_size: int,
        next_token: dict[int, list[int]],
        infer_calls: list[tuple[tuple[int, int, int], ...]],
        token_budget: int = 256,
    ) -> None:
        """Give ``worker`` a fake batch MXQ with the shapes a real one reports, and a forward over it.

        Both kinds declare ``[1, -1, vocab]``; the output buffer's max width is
        the token budget for a full-logits MXQ and the row count for a
        last-logit one (Llama-3.2-1B bs16 reports input 256 / output 16).
        ``next_token[cache_id][p]`` is the token the logits at absolute
        position ``p`` of that slot predict. Every forward appends its rows
        to ``infer_calls`` as ``(tokens, cache_size, cache_id)``.
        """

        def step(embeds, cache_size, cache_id):
            positions = range(cache_size, cache_size + len(embeds)) if full_logits else [cache_size + len(embeds) - 1]
            rows = np.full((len(positions), vocab_size), -40.0, dtype=np.float32)
            for row, position in enumerate(positions):
                rows[row, next_token[cache_id][position]] = 40.0
            return rows

        output_width = token_budget if full_logits else max_batch_size
        worker.cache_model = SimpleNamespace(
            get_model_output_shape=lambda: [(1, -1, vocab_size)],
            get_input_buffer_info=lambda: [SimpleNamespace(max_width=token_budget)],
            get_output_buffer_info=lambda: [SimpleNamespace(max_width=output_width)],
        )
        worker.model = FakeForwardModel(step, config=worker.model.config)
        worker.model.calls = infer_calls

    def _make_batch_prompt_state(
        self,
        worker: MbltWorker,
        prompt_token_ids: list[int],
        *,
        slot_id: int,
        prompt_logprobs: bool,
        output_token_ids: list[int] | None = None,
    ) -> RequestState:
        sampling_params = (
            SamplingParams.from_optional(temperature=0.0, prompt_logprobs=1)
            if prompt_logprobs
            else SamplingParams.from_optional(temperature=0.0)
        )
        req_state = self._make_request_state(
            worker, sampling_params, prompt_token_ids, output_token_ids=output_token_ids
        )
        req_state.prompt_len = len(prompt_token_ids)
        req_state.prompt_embeds = np.ones((len(prompt_token_ids), 4), dtype=np.float32)
        req_state.cache_slot_id = slot_id
        if output_token_ids:
            req_state.num_computed_tokens = len(prompt_token_ids)
            # The prompt already ran: its cache holds that many tokens (the fake slots keep no real KV).
            req_state.kv_cache = worker.request_caches.new_cache(slot_id)
            req_state.kv_cache.fake_prefill(len(prompt_token_ids))
        return req_state

    def _make_batch_worker(self, max_batch_size: int) -> MbltWorker:
        worker = self._make_worker()
        worker.max_batch_size = max_batch_size
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=max_batch_size, block_size=128)
        worker.input_embeddings = lambda token_ids: torch.ones((int(token_ids.shape[0]), 4), dtype=torch.float32)
        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)
        return worker

    @pytest.mark.parametrize(
        ("input_width", "output_width", "expected"),
        [
            # Full-logits batch MXQ: every packed input position reaches lm_head.
            (256, 256, "full_sequence"),
            # Last-logit batch MXQ (Llama-3.2-1B bs16 reports 256 / 16).
            (256, 16, "last_token"),
            # Boundary: token budget equal to max_batch_size (16), so one row per
            # request and one row per token have the same bound; undecidable.
            (16, 16, "unknown"),
            # Output wider than input fits neither kind.
            (256, 512, "unknown"),
            (None, 256, "unknown"),
            (256, None, "unknown"),
        ],
    )
    def test_batch_dynamic_output_is_classified_by_buffer_widths(
        self,
        input_width: int | None,
        output_width: int | None,
        expected: str,
    ) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 16
        cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, -1, 8)])
        if input_width is not None:
            cache_model.get_input_buffer_info = lambda: [SimpleNamespace(max_width=input_width)]
        if output_width is not None:
            cache_model.get_output_buffer_info = lambda: [SimpleNamespace(max_width=output_width)]
        worker.cache_model = cache_model

        assert worker._runtime_output_logits_mode(input_seq_len=128) == expected

    def test_batch_static_output_stays_unknown_even_with_matching_buffer_widths(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 16
        worker.cache_model = SimpleNamespace(
            get_model_output_shape=lambda: [(1, 128, 8)],
            get_input_buffer_info=lambda: [SimpleNamespace(max_width=256)],
            get_output_buffer_info=lambda: [SimpleNamespace(max_width=256)],
        )

        assert worker._runtime_output_logits_mode(input_seq_len=128) == "unknown"

    def test_batch_full_logits_prompt_logprobs_take_one_prefill_without_microsteps(self) -> None:
        worker = self._make_batch_worker(max_batch_size=4)
        vocab_size = 64
        scored_prompt = [11, 12, 13, 14, 15]
        plain_prompt = [21, 22, 23]
        next_token = {
            0: scored_prompt[1:] + [41],
            1: plain_prompt[1:] + [42],
        }
        infer_calls: list[tuple[tuple[int, int, int], ...]] = []
        self._install_fake_batch_mxq(
            worker,
            full_logits=True,
            vocab_size=vocab_size,
            max_batch_size=4,
            next_token=next_token,
            infer_calls=infer_calls,
        )
        worker._run_prompt_logprob_microsteps_batch = lambda *_args, **_kwargs: pytest.fail(
            "full-logits batch MXQ took the 1-token prompt-logprob microstep path"
        )
        chunked_results: list[dict[int, InferenceLogits]] = []
        infer_chunked = worker._infer_normal_logits_batch_chunked

        def record_chunked(**kwargs):
            result = infer_chunked(**kwargs)
            chunked_results.append(result)
            return result

        worker._infer_normal_logits_batch_chunked = record_chunked
        worker.req_states = {
            "scored": self._make_batch_prompt_state(worker, scored_prompt, slot_id=0, prompt_logprobs=True),
            "plain": self._make_batch_prompt_state(worker, plain_prompt, slot_id=1, prompt_logprobs=False),
        }

        output = worker.execute_model(self._make_scheduler_output({"scored": 5, "plain": 3}))

        assert output is not None
        # One packed prefill for both requests: no per-token microsteps.
        assert infer_calls == [((5, 0, 0), (3, 0, 1))]
        assert output.prompt_logprobs_dict.keys() == {"scored"}
        prompt_logprobs_tensors = output.prompt_logprobs_dict["scored"]
        assert prompt_logprobs_tensors.logprob_token_ids[:, 0].tolist() == scored_prompt[1:]
        assert output.sampled_token_ids[output.req_id_to_index["scored"]] == [41]
        assert output.sampled_token_ids[output.req_id_to_index["plain"]] == [42]
        # Only the prompt-logprob row keeps its per-position logits.
        assert len(chunked_results) == 1
        scored_logits = chunked_results[0][output.req_id_to_index["scored"]]
        plain_logits = chunked_results[0][output.req_id_to_index["plain"]]
        assert scored_logits.full_sequence_logits is not None
        assert scored_logits.full_sequence_logits.shape == (5, vocab_size)
        assert plain_logits.full_sequence_logits is None

    def test_batch_full_logits_rows_without_prompt_logprobs_drop_sequence_logits(self) -> None:
        worker = self._make_batch_worker(max_batch_size=4)
        vocab_size = 64
        next_token = {0: [12, 13, 14, 41], 1: [22, 23, 42]}
        infer_calls: list[tuple[tuple[int, int, int], ...]] = []
        self._install_fake_batch_mxq(
            worker,
            full_logits=True,
            vocab_size=vocab_size,
            max_batch_size=4,
            next_token=next_token,
            infer_calls=infer_calls,
        )

        outputs = worker._infer_normal_logits_batch_chunked(
            output_indices=[0, 1],
            input_embeds_batch=[np.ones((4, 4), dtype=np.float32), np.ones((3, 4), dtype=np.float32)],
            cache_sizes=[0, 0],
            cache_ids=[0, 1],
            keep_sequence_logits=[True, False],
        )

        assert infer_calls == [((4, 0, 0), (3, 0, 1))]
        kept, dropped = outputs[0], outputs[1]
        assert kept.full_sequence_logits is not None
        assert kept.full_sequence_logits.argmax(axis=-1).tolist() == [12, 13, 14, 41]
        assert dropped.full_sequence_logits is None
        assert int(dropped.last_token_logits.argmax()) == 42
        # Only the last row is kept, not a view into the [tokens, vocab] output.
        assert dropped.last_token_logits.base is None

    def test_batch_compiled_rows_bound_full_sequence_when_max_batch_size_is_lowered(self) -> None:
        worker = self._make_worker()
        # max_num_seqs override below the MXQ's compiled batch of 16.
        worker.max_batch_size = 8
        worker.cache_model = SimpleNamespace(
            get_model_output_shape=lambda: [(1, -1, 8)],
            get_input_buffer_info=lambda: [SimpleNamespace(max_width=16)],
            get_output_buffer_info=lambda: [SimpleNamespace(max_width=16)],
            get_cache_infos=lambda: [SimpleNamespace(num_batches=16)],
        )

        assert worker._runtime_output_logits_mode(input_seq_len=4) == "unknown"

    def test_batch_last_logit_prompt_logprobs_still_use_microsteps(self) -> None:
        worker = self._make_batch_worker(max_batch_size=4)
        vocab_size = 64
        scored_prompt = [11, 12, 13, 14]
        next_token = {0: scored_prompt[1:] + [41]}
        infer_calls: list[tuple[tuple[int, int, int], ...]] = []
        self._install_fake_batch_mxq(
            worker,
            full_logits=False,
            vocab_size=vocab_size,
            max_batch_size=4,
            next_token=next_token,
            infer_calls=infer_calls,
        )
        worker.req_states = {
            "scored": self._make_batch_prompt_state(worker, scored_prompt, slot_id=0, prompt_logprobs=True),
        }

        output = worker.execute_model(self._make_scheduler_output({"scored": 4}))

        assert output is not None
        assert infer_calls == [((1, pos, 0),) for pos in range(len(scored_prompt))]
        prompt_logprobs_tensors = output.prompt_logprobs_dict["scored"]
        assert prompt_logprobs_tensors.logprob_token_ids[:, 0].tolist() == scored_prompt[1:]
        assert output.sampled_token_ids[output.req_id_to_index["scored"]] == [41]

    @pytest.mark.parametrize("full_logits", [True, False])
    def test_batch_mixed_decode_and_prefill_sample_each_request_last_logits(self, full_logits: bool) -> None:
        worker = self._make_batch_worker(max_batch_size=4)
        vocab_size = 64
        # Two requests decode one token each while a third prefills four: the
        # full-logits output has 6 rows, the last-logit output 3.
        decode_a = self._make_batch_prompt_state(
            worker, [1, 2, 3], slot_id=0, prompt_logprobs=False, output_token_ids=[30]
        )
        decode_b = self._make_batch_prompt_state(
            worker, [4, 5], slot_id=1, prompt_logprobs=False, output_token_ids=[31]
        )
        prefill = self._make_batch_prompt_state(worker, [6, 7, 8, 9], slot_id=2, prompt_logprobs=False)
        next_token = {
            0: [0, 0, 30, 50],
            1: [0, 31, 51],
            2: [7, 8, 9, 52],
        }
        infer_calls: list[tuple[tuple[int, int, int], ...]] = []
        self._install_fake_batch_mxq(
            worker,
            full_logits=full_logits,
            vocab_size=vocab_size,
            max_batch_size=4,
            next_token=next_token,
            infer_calls=infer_calls,
        )
        worker.req_states = {"decode-a": decode_a, "decode-b": decode_b, "prefill": prefill}

        output = worker.execute_model(self._make_scheduler_output({"decode-a": 1, "decode-b": 1, "prefill": 4}))

        assert output is not None
        assert infer_calls == [((1, 3, 0), (1, 2, 1), (4, 0, 2))]
        assert output.sampled_token_ids[output.req_id_to_index["decode-a"]] == [50]
        assert output.sampled_token_ids[output.req_id_to_index["decode-b"]] == [51]
        assert output.sampled_token_ids[output.req_id_to_index["prefill"]] == [52]

    @pytest.mark.parametrize("full_logits", [True, False])
    def test_batch_all_decode_step_rows_coincide_for_full_and_last_logits(self, full_logits: bool) -> None:
        worker = self._make_batch_worker(max_batch_size=4)
        vocab_size = 64
        states = {
            f"req-{slot}": self._make_batch_prompt_state(
                worker, [1, 2], slot_id=slot, prompt_logprobs=False, output_token_ids=[10 + slot]
            )
            for slot in range(3)
        }
        next_token = {slot: [0, 10 + slot, 20 + slot] for slot in range(3)}
        infer_calls: list[tuple[tuple[int, int, int], ...]] = []
        self._install_fake_batch_mxq(
            worker,
            full_logits=full_logits,
            vocab_size=vocab_size,
            max_batch_size=4,
            next_token=next_token,
            infer_calls=infer_calls,
        )
        worker.req_states = states

        output = worker.execute_model(self._make_scheduler_output({req_id: 1 for req_id in states}))

        assert output is not None
        assert infer_calls == [((1, 2, 0), (1, 2, 1), (1, 2, 2))]
        for slot in range(3):
            assert output.sampled_token_ids[output.req_id_to_index[f"req-{slot}"]] == [20 + slot]

    def test_sampling_penalties_can_be_forced_off_for_non_cuda_runtime(self) -> None:
        worker = self._make_worker()
        worker.enable_sampling_penalties = False
        worker._warned_penalties_disabled = False
        sampling_params = SamplingParams.from_optional(
            frequency_penalty=0.5, presence_penalty=0.2, repetition_penalty=1.1
        )
        req_state = self._make_request_state(worker, sampling_params, [1, 2, 3])
        metadata = worker._make_sampling_metadata([req_state])
        assert metadata.no_penalties
        assert metadata.prompt_token_ids is None
        assert metadata.frequency_penalties.tolist() == [0.0]
        assert metadata.presence_penalties.tolist() == [0.0]
        assert metadata.repetition_penalties.tolist() == [1.0]

    def test_prefill_completion_step_is_sampled(self) -> None:
        worker = self._make_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), [1, 2, 3, 4])
        req_state.prompt_len = 4
        assert worker._should_sample_after_step(req_state, 4, 4)
        assert worker._should_sample_after_step(req_state, 5, 1)
        assert not worker._should_sample_after_step(req_state, 3, 3)
        assert not worker._should_sample_after_step(req_state, 4, 0)

    def test_generated_token_logprobs_are_log_softmax_normalized(self) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(temperature=0.0, logprobs=1)
        req_state = self._make_request_state(worker, sampling_params, [1, 2])
        sampling_metadata = worker._make_sampling_metadata([req_state])
        logits = torch.tensor([[0.0, 5.0, 1.0]], dtype=torch.float32)

        sampler_output = worker._sample_next_token(logits=logits, sampling_metadata=sampling_metadata)
        assert sampler_output.logprobs_tensors is not None

        logprobs_tensors = sampler_output.logprobs_tensors
        expected_logprobs = torch.log_softmax(logits, dim=-1)
        selected_token_id = int(sampler_output.sampled_token_ids[0, 0].item())

        assert selected_token_id == 1
        assert torch.all(logprobs_tensors.logprobs <= 0)
        torch.testing.assert_close(
            logprobs_tensors.logprobs[0, 0],
            expected_logprobs[0, selected_token_id],
        )
        torch.testing.assert_close(
            logprobs_tensors.logprobs[0, 1],
            expected_logprobs[0, 1],
        )

    def test_normalize_multimodal_embeddings_accepts_tensor_outputs(self) -> None:
        embeddings = torch.randn(2, 4)
        assert MbltWorker._normalize_multimodal_embeddings(embeddings) is embeddings
        assert MbltWorker._normalize_multimodal_embeddings((embeddings,)) is embeddings

    def test_normalize_multimodal_embeddings_accepts_qwen3_vl_outputs(self) -> None:
        first_image = torch.randn(2, 4)
        second_image = torch.randn(3, 4)
        deepstack_features = [torch.randn(5, 4)]
        single = MbltWorker._normalize_multimodal_embeddings(((first_image,), deepstack_features))
        multiple = MbltWorker._normalize_multimodal_embeddings(((first_image, second_image), deepstack_features))
        assert single is first_image
        torch.testing.assert_close(multiple, torch.cat((first_image, second_image), dim=0))

    def test_scatter_deepstack_embeddings_aligns_to_prompt_positions(self) -> None:
        prompt_embeds = torch.zeros(6, 4)
        placeholder = SimpleNamespace(offset=2, length=2, is_embed=None)
        layer0 = torch.ones(2, 4)
        layer1 = torch.full((2, 4), 2.0)
        deepstack = MbltWorker._scatter_deepstack_embeddings(None, prompt_embeds, placeholder, [layer0, layer1])
        assert deepstack is not None
        assert deepstack is not None
        assert tuple(deepstack.shape) == (2, 6, 4)
        torch.testing.assert_close(deepstack[0, 2:4], layer0)
        torch.testing.assert_close(deepstack[1, 2:4], layer1)
        torch.testing.assert_close(deepstack[:, :2], torch.zeros(2, 2, 4))
        torch.testing.assert_close(deepstack[:, 4:], torch.zeros(2, 2, 4))

    def test_build_prompt_embeds_keeps_prompt_embeds_without_mm_features(self) -> None:
        worker = self._make_worker()
        prompt_embeds = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        merged, deepstack = worker._build_prompt_embeds(
            prompt_token_ids=None, prompt_embeds=prompt_embeds, mm_features=None
        )
        assert merged is not prompt_embeds
        torch.testing.assert_close(merged, prompt_embeds)
        assert deepstack is None

    def test_build_prompt_embeds_scatters_mm_features_into_prompt_embeds(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        base_prompt_embeds = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        original_prompt_embeds = base_prompt_embeds.clone()
        image_embeds = torch.full((2, 4), 7.0)
        deepstack_layers = [torch.full((2, 4), 3.0), torch.full((2, 4), 5.0)]
        captured = {}

        def get_image_features(**kwargs):
            captured.update(kwargs)
            return ((image_embeds,), deepstack_layers)

        worker.model = SimpleNamespace(config=SimpleNamespace(vocab_size=32000), get_image_features=get_image_features)
        feature = SimpleNamespace(
            modality="image",
            data={"pixel_values": torch.zeros(1, 3), "image_grid_thw": torch.tensor([1, 1, 1])},
            mm_position=SimpleNamespace(offset=1, length=2, is_embed=None),
        )
        merged, deepstack = worker._build_prompt_embeds(
            prompt_token_ids=None, prompt_embeds=base_prompt_embeds, mm_features=[feature]
        )
        assert merged is not base_prompt_embeds
        assert tuple(merged.shape) == (5, 4)
        torch.testing.assert_close(merged[:1], original_prompt_embeds[:1])
        torch.testing.assert_close(merged[1:3], image_embeds)
        torch.testing.assert_close(merged[3:], original_prompt_embeds[3:])
        torch.testing.assert_close(base_prompt_embeds, original_prompt_embeds)
        assert tuple(captured["image_grid_thw"].shape) == (1, 3)
        assert deepstack is not None
        assert deepstack is not None
        assert tuple(deepstack.shape) == (2, 5, 4)
        torch.testing.assert_close(deepstack[0, 1:3], deepstack_layers[0])
        torch.testing.assert_close(deepstack[1, 1:3], deepstack_layers[1])
        torch.testing.assert_close(deepstack[:, :1], torch.zeros(2, 1, 4))
        torch.testing.assert_close(deepstack[:, 3:], torch.zeros(2, 2, 4))

    def _make_audio_feature(
        self,
        *,
        input_features: object = None,
        feature_attention_mask: object = None,
    ) -> SimpleNamespace:
        data = {}
        if input_features is not None:
            data["input_features"] = input_features
        if feature_attention_mask is not None:
            data["feature_attention_mask"] = feature_attention_mask
        return self._make_mm_feature("audio", offset=1, length=2, data=data)

    def test_build_prompt_embeds_scatters_audio_features_into_prompt_embeds(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_asr")
        base_prompt_embeds = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        original_prompt_embeds = base_prompt_embeds.clone()
        audio_embeds = torch.full((2, 4), 7.0)
        captured = {}

        def get_audio_features(**kwargs):
            captured.update(kwargs)
            return audio_embeds

        worker.model = SimpleNamespace(config=SimpleNamespace(vocab_size=32000), get_audio_features=get_audio_features)
        # One clip as vLLM delivers it after slicing the batched field: no leading clip axis, bfloat16
        # features (vLLM casts processor outputs to the model dtype) and the processor's int32 mask.
        feature = self._make_audio_feature(
            input_features=torch.zeros(128, 6, dtype=torch.bfloat16),
            feature_attention_mask=torch.ones(6, dtype=torch.int32),
        )
        merged, deepstack = worker._build_prompt_embeds(
            prompt_token_ids=None, prompt_embeds=base_prompt_embeds, mm_features=[feature]
        )

        torch.testing.assert_close(merged[:1], original_prompt_embeds[:1])
        torch.testing.assert_close(merged[1:3], audio_embeds)
        torch.testing.assert_close(merged[3:], original_prompt_embeds[3:])
        torch.testing.assert_close(base_prompt_embeds, original_prompt_embeds)
        assert deepstack is None
        # get_audio_features() indexes clips on dim 0, so both tensors gain that axis together.
        assert tuple(captured["input_features"].shape) == (1, 128, 6)
        assert captured["input_features"].dtype == torch.float32
        assert tuple(captured["feature_attention_mask"].shape) == (1, 6)
        assert captured["feature_attention_mask"].dtype == torch.long

    def test_build_prompt_embeds_keeps_audio_features_that_already_carry_a_clip_axis(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_asr")
        captured = {}

        def get_audio_features(**kwargs):
            captured.update(kwargs)
            return torch.ones(2, 4)

        worker.model = SimpleNamespace(config=SimpleNamespace(vocab_size=32000), get_audio_features=get_audio_features)
        feature = self._make_audio_feature(
            input_features=torch.zeros(1, 128, 6),
            feature_attention_mask=torch.ones(1, 6, dtype=torch.long),
        )
        worker._build_prompt_embeds(prompt_token_ids=None, prompt_embeds=torch.zeros(5, 4), mm_features=[feature])

        assert tuple(captured["input_features"].shape) == (1, 128, 6)
        assert tuple(captured["feature_attention_mask"].shape) == (1, 6)

    @pytest.mark.parametrize(
        ("input_features", "feature_attention_mask", "message"),
        [
            (None, torch.ones(6, dtype=torch.long), "missing input_features"),
            (torch.zeros(128, 6), None, "missing feature_attention_mask"),
            # Two clips of features against one mask row: zip() in get_audio_features() would drop a clip.
            (torch.zeros(2, 128, 6), torch.ones(1, 6, dtype=torch.long), "must describe the same clips"),
            # A clip axis on only one tensor: get_audio_features() would pair mel bins with clip lengths.
            (torch.zeros(128, 6), torch.ones(1, 6, dtype=torch.long), "must describe the same clips"),
            # One axis too many on either tensor, with the clip counts still agreeing.
            (torch.zeros(1, 1, 128, 6), torch.ones(1, 6, dtype=torch.long), "must describe the same clips"),
            (torch.zeros(1, 128, 6), torch.ones(1, 1, 6, dtype=torch.long), "must describe the same clips"),
        ],
        ids=[
            "missing-features",
            "missing-mask",
            "clip-count-mismatch",
            "clip-axis-on-one-tensor",
            "features-4d",
            "mask-3d",
        ],
    )
    def test_build_prompt_embeds_rejects_malformed_audio_features(
        self,
        input_features: object,
        feature_attention_mask: object,
        message: str,
    ) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_asr")
        worker.model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=32000),
            get_audio_features=lambda **_kwargs: pytest.fail("malformed audio reached the NPU hook"),
        )
        feature = self._make_audio_feature(input_features=input_features, feature_attention_mask=feature_attention_mask)

        with pytest.raises(RuntimeError, match=message):
            worker._build_prompt_embeds(prompt_token_ids=None, prompt_embeds=torch.zeros(5, 4), mm_features=[feature])

    def test_build_prompt_embeds_rejects_audio_for_model_without_audio_tower(self) -> None:
        worker = self._make_worker()
        feature = self._make_audio_feature(
            input_features=torch.zeros(128, 6),
            feature_attention_mask=torch.ones(6, dtype=torch.long),
        )

        with pytest.raises(RuntimeError, match="does not expose get_audio_features"):
            worker._build_prompt_embeds(prompt_token_ids=None, prompt_embeds=torch.zeros(5, 4), mm_features=[feature])

    def test_build_prompt_embeds_scatters_multiple_images_and_video(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        base_prompt_embeds = torch.zeros(8, 4)
        image_calls = []
        video_calls = []

        def get_image_features(**kwargs):
            # Both images of the prompt arrive in one call, joined the way a processor joins them.
            image_calls.append(kwargs)
            embeds = torch.cat([torch.full((2, 4), float(index + 1)) for index in range(len(kwargs["image_grid_thw"]))])
            return ((embeds,), [embeds + 10])

        def get_video_features(**kwargs):
            video_calls.append(kwargs)
            embeds = torch.full((2, 4), 3.0)
            return ((embeds,), [embeds + 10])

        worker.model = SimpleNamespace(
            config=SimpleNamespace(model_type="mobilint-qwen3_vl", dynamic_vision=True),
            get_image_features=get_image_features,
            get_video_features=get_video_features,
        )
        features = [
            self._make_mm_feature(
                "image",
                offset=0,
                data={"pixel_values": torch.zeros(1, 3), "image_grid_thw": torch.tensor([1, 1, 2])},
            ),
            self._make_mm_feature(
                "video",
                offset=3,
                data={
                    "pixel_values_videos": torch.zeros(1, 3),
                    "video_grid_thw": torch.tensor([2, 1, 1]),
                },
            ),
            self._make_mm_feature(
                "image",
                offset=6,
                data={"pixel_values": torch.zeros(1, 3), "image_grid_thw": torch.tensor([1, 1, 2])},
            ),
        ]

        merged, deepstack = worker._build_prompt_embeds(
            prompt_token_ids=None, prompt_embeds=base_prompt_embeds, mm_features=features
        )

        assert len(image_calls) == 1
        assert tuple(image_calls[0]["pixel_values"].shape) == (2, 3)
        assert image_calls[0]["image_grid_thw"].tolist() == [[1, 1, 2], [1, 1, 2]]
        assert len(video_calls) == 1
        torch.testing.assert_close(merged[0:2], torch.full((2, 4), 1.0))
        torch.testing.assert_close(merged[3:5], torch.full((2, 4), 3.0))
        torch.testing.assert_close(merged[6:8], torch.full((2, 4), 2.0))
        assert deepstack is not None
        torch.testing.assert_close(deepstack[0, 0:2], torch.full((2, 4), 11.0))
        torch.testing.assert_close(deepstack[0, 3:5], torch.full((2, 4), 13.0))
        torch.testing.assert_close(deepstack[0, 6:8], torch.full((2, 4), 12.0))

    @pytest.mark.parametrize(
        ("modality", "grid_key", "pixel_key", "grid"),
        [
            ("image", "image_grid_thw", "pixel_values", [1, 65, 64]),
            ("video", "video_grid_thw", "pixel_values_videos", [17, 16, 16]),
            ("image", "image_grid_thw", "pixel_values", [[1, 50, 41], [1, 50, 41]]),
            ("video", "video_grid_thw", "pixel_values_videos", [[9, 16, 16], [9, 16, 16]]),
        ],
    )
    def test_build_prompt_embeds_rejects_oversized_dynamic_vision_grid(
        self,
        modality: str,
        grid_key: str,
        pixel_key: str,
        grid: list[int] | list[list[int]],
    ) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.model = SimpleNamespace(
            config=SimpleNamespace(model_type="mobilint-qwen3_vl", dynamic_vision=True),
            get_image_features=lambda **_kwargs: pytest.fail("oversized image reached the NPU hook"),
            get_video_features=lambda **_kwargs: pytest.fail("oversized video reached the NPU hook"),
        )
        feature = self._make_mm_feature(
            modality,
            data={grid_key: torch.tensor(grid), pixel_key: torch.zeros(1, 2)},
        )

        with pytest.raises(RuntimeError, match="exceeding the NPU encoder limit of 4096"):
            worker._build_prompt_embeds(
                prompt_token_ids=None,
                prompt_embeds=torch.zeros(4, 4),
                mm_features=[feature],
            )

    def test_build_prompt_position_ids_passes_mixed_dynamic_features_to_model_zoo(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.cache_model = SimpleNamespace(
            get_num_model_variants=lambda: 1,
            get_model_variant_handle=lambda _idx: SimpleNamespace(
                get_model_input_shape=lambda: [(1, -1, 4), (1, -1, 2), (2, -1, 4)]
            ),
        )
        features = [self._make_mm_feature("image"), self._make_mm_feature("video", offset=3)]
        captured = {}

        def get_mrope_input_positions(prompt_token_ids, mm_features):
            captured["prompt_token_ids"] = prompt_token_ids
            captured["mm_features"] = mm_features
            return torch.arange(5).view(1, 1, -1).expand(3, 1, -1), torch.tensor([[4]])

        worker.model = SimpleNamespace(
            config=SimpleNamespace(model_type="mobilint-qwen3_vl", dynamic_vision=True),
            get_mrope_input_positions=get_mrope_input_positions,
        )

        positions, delta = worker._build_prompt_position_ids([1, 2, 3, 4, 5], features, prompt_len=5)

        assert positions is not None
        assert delta == 4
        assert captured == {"prompt_token_ids": [1, 2, 3, 4, 5], "mm_features": features}

    def test_build_prompt_position_ids_uses_qwen3_vl_rope_index_and_image_grid(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.cache_model = SimpleNamespace(
            get_num_model_variants=lambda: 1,
            get_model_variant_handle=lambda _idx: SimpleNamespace(
                get_model_input_shape=lambda: [(1, -1, 4), (1, -1, 2), (2, -1, 4)]
            ),
        )
        captured = {}

        def get_rope_index(**kwargs):
            captured["rope_kwargs"] = kwargs
            position_ids = torch.arange(5, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1) + 10
            return position_ids, torch.tensor([[7]], dtype=torch.long)

        worker.model = SimpleNamespace(
            config=SimpleNamespace(model_type="mobilint-qwen3_vl", image_token_id=3, video_token_id=4),
            model=SimpleNamespace(get_rope_index=get_rope_index),
        )
        feature = self._make_mm_feature(
            "image",
            data={"image_grid_thw": torch.tensor([1, 4, 4]), "pixel_values": torch.zeros(16, 2)},
        )

        positions, delta = worker._build_prompt_position_ids([1, 2, 3, 4, 5], [feature], prompt_len=5)

        assert delta == 7
        assert tuple(positions.shape) == (3, 1, 5)
        assert positions[0, 0].tolist() == list(range(10, 15))
        assert tuple(captured["rope_kwargs"]["image_grid_thw"].shape) == (1, 3)
        assert captured["rope_kwargs"]["video_grid_thw"] is None
        assert captured["rope_kwargs"]["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
        # transformers 5's get_rope_index takes per-token modalities: 1 image, 2 video, 0 text.
        assert captured["rope_kwargs"]["mm_token_type_ids"].tolist() == [[0, 0, 1, 2, 0]]

    def test_build_prompt_position_ids_uses_qwen3_vl_rope_index_and_video_grid(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.cache_model = SimpleNamespace(
            get_num_model_variants=lambda: 1,
            get_model_variant_handle=lambda _idx: SimpleNamespace(
                get_model_input_shape=lambda: [(1, -1, 4), (1, -1, 2), (2, -1, 4)]
            ),
        )
        captured = {}

        def get_rope_index(**kwargs):
            captured.update(kwargs)
            return torch.arange(5).view(1, 1, -1).expand(3, 1, -1), torch.tensor([[3]])

        worker.model = SimpleNamespace(
            config=SimpleNamespace(model_type="mobilint-qwen3_vl", dynamic_vision=True, video_token_id=4),
            model=SimpleNamespace(get_rope_index=get_rope_index),
        )
        feature = self._make_mm_feature(
            "video",
            data={"video_grid_thw": torch.tensor([16, 12, 20]), "pixel_values_videos": torch.zeros(3840, 2)},
        )

        positions, delta = worker._build_prompt_position_ids([1, 2, 3, 4, 5], [feature], prompt_len=5)

        assert positions is not None
        assert delta == 3
        assert captured["image_grid_thw"] is None
        assert captured["video_grid_thw"].tolist() == [[16, 12, 20]]
        assert "second_per_grid_ts" not in captured
        assert captured["mm_token_type_ids"].tolist() == [[0, 0, 0, 2, 0]]

    def test_build_prompt_position_ids_rejects_multimodal_without_mrope_helper(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        worker.cache_model = SimpleNamespace(
            get_num_model_variants=lambda: 1,
            get_model_variant_handle=lambda _idx: SimpleNamespace(
                get_model_input_shape=lambda: [(1, -1, 4), (1, -1, 2), (2, -1, 4)]
            ),
        )
        worker.model = SimpleNamespace(
            config=SimpleNamespace(model_type="mobilint-qwen3_vl", vocab_size=32000),
        )
        feature = self._make_mm_feature(
            "image",
            data={"image_grid_thw": torch.tensor([1, 4, 4]), "pixel_values": torch.zeros(16, 2)},
        )

        with pytest.raises(RuntimeError, match="requires get_mrope_input_positions"):
            worker._build_prompt_position_ids([1, 2, 3], [feature], prompt_len=3)

    def test_build_prompt_embeds_ignores_deepstack_outputs_for_non_qwen3_vl(self) -> None:
        worker = self._make_worker()
        base_prompt_embeds = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        image_embeds = torch.full((2, 4), 7.0)
        deepstack_layers = [torch.full((2, 4), 3.0)]
        worker.model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=32000, model_type="qwen2_vl"),
            get_image_features=lambda **_kwargs: ((image_embeds,), deepstack_layers),
        )
        feature = SimpleNamespace(
            modality="image",
            data={"pixel_values": torch.zeros(1, 3), "image_grid_thw": torch.tensor([1, 1, 1])},
            mm_position=SimpleNamespace(offset=1, length=2, is_embed=None),
        )
        merged, deepstack = worker._build_prompt_embeds(
            prompt_token_ids=None, prompt_embeds=base_prompt_embeds, mm_features=[feature]
        )
        assert merged is not base_prompt_embeds
        torch.testing.assert_close(merged[1:3], image_embeds)
        torch.testing.assert_close(base_prompt_embeds, torch.arange(20, dtype=torch.float32).reshape(5, 4))
        assert deepstack is None

    def test_single_request_vlm_reuses_lm_kv_prefix_and_runs_suffix_only(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen2_vl", vocab_size=32000)
        worker.req_states = {}
        base_prompt_embeds = torch.arange(130 * 4, dtype=torch.float32).reshape(130, 4)
        feature = SimpleNamespace(
            modality="image",
            data={"pixel_values": torch.zeros(1, 3), "image_grid_thw": torch.tensor([1, 1, 1])},
            mm_position=SimpleNamespace(offset=4, length=2, is_embed=None),
        )
        image_embeds = torch.full((2, 4), 9.0)
        cached_prompt_embeds = base_prompt_embeds.clone()
        cached_prompt_embeds[4:6] = image_embeds
        cached_req_state = self._make_request_state(
            worker,
            SamplingParams.from_optional(),
            list(range(130)),
        )
        cached_req_state.prompt_embeds = cached_prompt_embeds.numpy()
        cached_req_state.prompt_len = 130
        cached_req_state.explicit_prompt_embeds = True
        cached_prompt_embed_identity = worker._make_prompt_embed_cache_identity(cached_req_state)
        assert cached_prompt_embed_identity is not None
        worker.runtime_cache.store_snapshot(
            req_id="shared-text-prefix",
            blobs=make_snapshot_cache(worker, 128),
            block_ids=([11],),
            first_seq_blocks=(11,),
            num_tokens=128,
            cache_token_ids=tuple(range(128)),
            multimodal_cache_identity=MbltWorker._build_vlm_multimodal_cache_identity(
                "vlm-session",
                [feature],
            ),
            prompt_embed_cache_identity=cached_prompt_embed_identity,
        )

        image_feature_calls: list[dict[str, torch.Tensor]] = []

        def get_image_features(**kwargs):
            image_feature_calls.append(kwargs)
            return image_embeds

        infer_calls: list[tuple[int, int, np.ndarray]] = []

        def step(input_embeds, cache_size, _slot):
            infer_calls.append((int(input_embeds.shape[0]), cache_size, input_embeds.copy()))
            return np.full((1, 16), 1.0, dtype=np.float32)

        worker.model.get_image_features = get_image_features
        language_model = FakeForwardModel(step)
        worker.model.get_language_model = lambda: language_model
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, 16)])
        worker._make_sampling_metadata = lambda _states: None
        worker._sample_next_token = lambda _logits, _metadata: SimpleNamespace(
            sampled_token_ids=torch.tensor([[7]], dtype=torch.int64),
            logprobs_tensors=None,
        )

        new_req = self._make_new_request(
            "vlm-hit",
            base_prompt_embeds,
            [feature],
            num_computed_tokens=128,
            block_ids=([11, 12],),
            session_id="vlm-session",
        )
        scheduler_output = self._make_scheduler_output({"vlm-hit": 2})
        scheduler_output.scheduled_new_reqs = [new_req]

        output = worker.execute_model(scheduler_output)

        assert output is not None
        assert image_feature_calls and tuple(image_feature_calls[0]["image_grid_thw"].shape) == (1, 3)
        assert [(sequence_length, cache_size) for sequence_length, cache_size, _inputs in infer_calls] == [(2, 128)]
        np.testing.assert_array_equal(infer_calls[0][2], base_prompt_embeds[128:130].numpy())
        snapshot = worker.runtime_cache.get_snapshot("shared-text-prefix")
        assert snapshot is not None
        request_prompt_embed_identity = worker._make_prompt_embed_cache_identity(worker.req_states["vlm-hit"])
        assert request_prompt_embed_identity is not None
        assert snapshot.prompt_embed_cache_identity is not None
        assert request_prompt_embed_identity.fingerprint(128) == snapshot.prompt_embed_cache_identity.fingerprint(128)
        assert worker.req_states["vlm-hit"].num_computed_tokens == 130
        assert worker.req_states["vlm-hit"].kv_cache.get_seq_length() == 130

    def test_repeated_image_vlm_requests_still_rebuild_vision_embeddings(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen2_vl")
        worker.model.config = SimpleNamespace(model_type="mobilint-qwen2_vl", vocab_size=32000)
        worker.req_states = {}

        image_feature_call_count = 0

        def get_image_features(**_kwargs):
            nonlocal image_feature_call_count
            image_feature_call_count += 1
            return torch.full((2, 4), float(image_feature_call_count))

        infer_inputs: list[np.ndarray] = []

        def step(input_embeds, _cache_size, _slot):
            infer_inputs.append(input_embeds.copy())
            return np.full((1, 16), 1.0, dtype=np.float32)

        worker.model.get_image_features = get_image_features
        language_model = FakeForwardModel(step)
        worker.model.get_language_model = lambda: language_model
        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(1, 16)])
        worker._make_sampling_metadata = lambda _states: None
        worker._sample_next_token = lambda _logits, _metadata: SimpleNamespace(
            sampled_token_ids=torch.tensor([[7]], dtype=torch.int64),
            logprobs_tensors=None,
        )

        for index, req_id in enumerate(("vlm-first", "vlm-second"), start=1):
            prompt_embeds = torch.zeros(6, 4)
            feature = SimpleNamespace(
                modality="image",
                data={"pixel_values": torch.full((1, 3), float(index)), "image_grid_thw": torch.tensor([1, 1, 1])},
                mm_position=SimpleNamespace(offset=2, length=2, is_embed=None),
            )
            scheduler_output = self._make_scheduler_output({req_id: 6})
            scheduler_output.scheduled_new_reqs = [
                self._make_new_request(
                    req_id,
                    prompt_embeds,
                    [feature],
                    block_ids=([20 + index],),
                    session_id=f"vlm-session-{index}",
                )
            ]

            assert worker.execute_model(scheduler_output) is not None

        assert image_feature_call_count == 2
        assert len(infer_inputs) == 2
        np.testing.assert_array_equal(infer_inputs[0][2:4], np.full((2, 4), 1.0, dtype=np.float32))
        np.testing.assert_array_equal(infer_inputs[1][2:4], np.full((2, 4), 2.0, dtype=np.float32))

    def _make_qwen3_vl_encoder_worker(self) -> tuple[MbltWorker, list[dict[str, torch.Tensor]]]:
        """A Qwen3-VL worker whose image encoder returns, per image, rows filled with that image's first pixel."""
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        calls: list[dict[str, torch.Tensor]] = []

        def get_image_features(**kwargs):
            calls.append(kwargs)
            pixels = kwargs["pixel_values"]
            embeds = torch.cat([torch.full((2, 4), float(pixels[index, 0])) for index in range(len(pixels))])
            return ((embeds,), [embeds + 10, embeds + 20])

        worker.model = SimpleNamespace(
            config=SimpleNamespace(model_type="mobilint-qwen3_vl", vocab_size=32000),
            get_image_features=get_image_features,
        )
        return worker, calls

    def _make_image_feature(self, value: float, identifier: str | None = None) -> SimpleNamespace:
        feature = self._make_mm_feature(
            "image",
            offset=1,
            data={"pixel_values": torch.full((1, 3), value), "image_grid_thw": torch.tensor([1, 1, 2])},
        )
        if identifier is not None:
            feature.identifier = identifier
        return feature

    def test_images_of_several_prompts_go_through_one_encoder_call(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        first, second, third = (self._make_image_feature(value) for value in (1.0, 2.0, 3.0))

        encoded = worker._encode_vision_items([[first], [second, third], None])

        assert len(calls) == 1
        assert tuple(calls[0]["pixel_values"].shape) == (3, 3)
        assert calls[0]["image_grid_thw"].tolist() == [[1, 1, 2]] * 3
        for feature, value in ((first, 1.0), (second, 2.0), (third, 3.0)):
            item = encoded[id(feature)]
            torch.testing.assert_close(item.embeds, torch.full((2, 4), value))
            assert item.deepstack is not None
            torch.testing.assert_close(item.deepstack[0], torch.full((2, 4), value + 10))
            torch.testing.assert_close(item.deepstack[1], torch.full((2, 4), value + 20))

        merged, deepstack = worker._build_prompt_embeds(
            prompt_token_ids=None, prompt_embeds=torch.zeros(4, 4), mm_features=[second], encoded_vision=encoded
        )
        assert len(calls) == 1
        torch.testing.assert_close(merged[1:3], torch.full((2, 4), 2.0))
        assert deepstack is not None
        torch.testing.assert_close(deepstack[1, 1:3], torch.full((2, 4), 22.0))

    @pytest.mark.parametrize("container", [tuple, list])
    def test_qwen2_flat_per_image_outputs_are_combined(self, container) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        worker.model_config.hf_config.model_type = "mobilint-qwen2_vl"
        worker.model.config.model_type = "mobilint-qwen2_vl"

        def encode(**kwargs):
            calls.append(kwargs)
            return container(torch.full((2, 4), float(value)) for value in (1, 2))

        worker.model.get_image_features = encode
        first, second = self._make_image_feature(1), self._make_image_feature(2)
        result = worker._encode_vision_items([[first], [second]])
        assert len(calls) == 1
        torch.testing.assert_close(result[id(first)].embeds, torch.full((2, 4), 1.0))
        torch.testing.assert_close(result[id(second)].embeds, torch.full((2, 4), 2.0))

    def test_repeated_images_are_encoded_once_and_reused_from_the_encoder_cache(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        first, repeat = self._make_image_feature(1.0, "hash-a"), self._make_image_feature(1.0, "hash-a")
        other = self._make_image_feature(2.0, "hash-b")

        encoded = worker._encode_vision_items([[first], [repeat, other]])

        assert len(calls) == 1
        assert tuple(calls[0]["pixel_values"].shape) == (2, 3)
        assert encoded[id(repeat)] is encoded[id(first)]
        torch.testing.assert_close(encoded[id(other)].embeds, torch.full((2, 4), 2.0))

        later = self._make_image_feature(1.0, "hash-a")
        encoded_later = worker._encode_vision_items([[later]])
        assert len(calls) == 1
        assert encoded_later[id(later)] is encoded[id(first)]

    def test_vision_cache_key_includes_processed_pixels_and_grid(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        first = self._make_image_feature(1.0, "same-image")
        changed_pixels = self._make_image_feature(2.0, "same-image")
        changed_grid = self._make_image_feature(1.0, "same-image")
        changed_grid.data["image_grid_thw"] = torch.tensor([1, 2, 1])

        result = worker._encode_vision_items([[first, changed_pixels, changed_grid]])
        assert len(calls) == 1 and len(calls[0]["image_grid_thw"]) == 3
        torch.testing.assert_close(result[id(changed_pixels)].embeds, torch.full((2, 4), 2.0))
        assert result[id(changed_grid)] is not result[id(first)]
        worker._encode_vision_items([[self._make_image_feature(1.0, "same-image")]])
        assert len(calls) == 1
        worker._encode_vision_items([[self._make_image_feature(3.0, "same-image")]])
        assert len(calls) == 2

    def test_dynamic_vision_batch_respects_total_token_limit(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        worker.model.config.dynamic_vision = True
        features = [self._make_image_feature(float(i)) for i in range(3)]
        for feature in features:
            feature.data["image_grid_thw"] = torch.tensor([1, 50, 60])
        encoded = worker._encode_vision_items([features])
        assert [len(call["image_grid_thw"]) for call in calls] == [1, 1, 1]
        for i, feature in enumerate(features):
            torch.testing.assert_close(encoded[id(feature)].embeds, torch.full((2, 4), float(i)))

    def test_encoder_cache_reset_reencodes_items(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        feature = self._make_image_feature(1.0, "same-image")
        worker._encode_vision_items([[feature]])
        assert worker.encoder_output_cache.nbytes > 0
        worker.reset_encoder_cache()
        assert worker.encoder_output_cache.nbytes == 0
        worker._encode_vision_items([[feature]])
        assert len(calls) == 2

    def test_encoder_batch_limits_temporary_pixel_copies(self, monkeypatch) -> None:
        import vllm_mblt.mblt_worker as worker_module

        worker, calls = self._make_qwen3_vl_encoder_worker()
        monkeypatch.setattr(worker_module, "_VISION_BATCH_MAX_PIXEL_BYTES", 24)
        features = [self._make_image_feature(float(i)) for i in range(5)]
        encoded = worker._encode_vision_items([features])
        assert [len(call["image_grid_thw"]) for call in calls] == [2, 2, 1]
        for i, feature in enumerate(features):
            torch.testing.assert_close(encoded[id(feature)].embeds, torch.full((2, 4), float(i)))

    def test_batched_encoder_output_must_match_the_placeholders(self) -> None:
        worker, _calls = self._make_qwen3_vl_encoder_worker()
        worker.model.get_image_features = lambda **_kwargs: ((torch.zeros(3, 4),), None)

        with pytest.raises(RuntimeError, match=r"has 3 embeddings; the 2 placeholders take \[2, 2\]"):
            worker._encode_vision_items([[self._make_image_feature(1.0)], [self._make_image_feature(2.0)]])

    def _record_encoder_threads(self, worker: MbltWorker) -> list[str]:
        threads: list[str] = []
        encode = worker.model.get_image_features

        def record_thread(**kwargs):
            threads.append(threading.current_thread().name)
            return encode(**kwargs)

        worker.model.get_image_features = record_thread
        return threads

    def test_concurrent_image_calls_run_each_grids_first_call_on_the_worker_thread(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        worker._vision_call_pool = VisionEncoderCallPool(2)
        threads = self._record_encoder_threads(worker)
        try:
            features = [self._make_image_feature(value, f"image-{value}") for value in (1.0, 2.0, 3.0)]
            encoded = worker._encode_vision_items([features[:1], features[1:]])

            assert [len(call["pixel_values"]) for call in calls] == [1, 1, 1]
            assert threads[0] == threading.current_thread().name
            assert all(name.startswith("mblt-encoder") for name in threads[1:])
            for feature, value in zip(features, (1.0, 2.0, 3.0)):
                torch.testing.assert_close(encoded[id(feature)].embeds, torch.full((2, 4), value))
                assert worker.encoder_output_cache.get(worker._vision_cache_key("image", feature)) is not None

            worker._encode_vision_items([[self._make_image_feature(value) for value in (4.0, 5.0)]])
            assert len(threads) == 5 and all(name.startswith("mblt-encoder") for name in threads[3:])
        finally:
            worker._vision_call_pool.shutdown()

    def test_concurrent_image_calls_take_the_configured_images_per_call(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        worker._vision_call_pool = VisionEncoderCallPool(1)
        worker._vision_images_per_call = 2
        features = [self._make_image_feature(value) for value in (1.0, 2.0, 3.0)]

        encoded = worker._encode_vision_items([features])

        assert [len(call["pixel_values"]) for call in calls] == [2, 1]
        for feature, value in zip(features, (1.0, 2.0, 3.0)):
            torch.testing.assert_close(encoded[id(feature)].embeds, torch.full((2, 4), value))

    def test_image_encoder_calls_stay_on_the_worker_thread_by_default(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        worker._configure_vision_encoder_calls()
        threads = self._record_encoder_threads(worker)

        worker._encode_vision_items([[self._make_image_feature(value) for value in (1.0, 2.0, 3.0)]])

        assert worker._vision_call_pool is None
        assert [len(call["pixel_values"]) for call in calls] == [3]
        assert threads == [threading.current_thread().name]

    def _make_dynamic_vision_worker(self, core_mode: str, cores: int = 0, clusters: int = 0) -> MbltWorker:
        """A dynamic Qwen3-VL worker whose vision MXQ runs in ``core_mode`` on ``cores`` cores or ``clusters``."""
        worker, _calls = self._make_qwen3_vl_encoder_worker()
        worker.model.config.dynamic_vision = True
        backend = SimpleNamespace(core_mode=core_mode, target_cores=[object()] * cores, target_clusters=[0] * clusters)
        worker.model.model = SimpleNamespace(visual=SimpleNamespace(npu_backend=backend))
        return worker

    def test_default_image_encoder_calls_follow_the_vision_core_mode(self) -> None:
        assert self._make_dynamic_vision_worker("single", cores=8)._default_vision_encoder_threads() == 16
        assert self._make_dynamic_vision_worker("single", cores=3)._default_vision_encoder_threads() == 6
        assert self._make_dynamic_vision_worker("global4", clusters=2)._default_vision_encoder_threads() == 4
        assert self._make_dynamic_vision_worker("global4", clusters=1)._default_vision_encoder_threads() == 2
        assert self._make_dynamic_vision_worker("global8", clusters=2)._default_vision_encoder_threads() == 2
        assert self._make_dynamic_vision_worker("multi", clusters=2)._default_vision_encoder_threads() == 1
        static = self._make_dynamic_vision_worker("single", cores=8)
        static.model.config.dynamic_vision = False
        assert static._default_vision_encoder_threads() == 1

    def test_default_image_encoder_calls_scale_with_the_vision_models(self) -> None:
        worker = self._make_dynamic_vision_worker("global8", clusters=2)
        worker.model.model.visual.npu_backend.mxq_models = [object(), object(), object()]
        assert worker._default_vision_encoder_threads() == 6

    def _make_multi_card_vision_worker(self, cards: int) -> tuple[MbltWorker, list[tuple[str, int]]]:
        """A worker with one vision model per card; each encoder call records (thread name, model index)."""
        worker, _calls = self._make_qwen3_vl_encoder_worker()
        selected = threading.local()
        used: list[tuple[str, int]] = []

        @contextlib.contextmanager
        def use_mxq_model(index: int):
            previous = getattr(selected, "index", 0)
            selected.index = index
            try:
                yield index
            finally:
                selected.index = previous

        backend = SimpleNamespace(core_mode="global8", mxq_models=[object() for _ in range(cards)])
        global8 = SimpleNamespace(get_core_mode=lambda: "CoreMode.Global8")
        worker.model.model = SimpleNamespace(
            visual=SimpleNamespace(npu_backend=backend, use_mxq_model=use_mxq_model, get_mxq_model=lambda: global8)
        )
        encode = worker.model.get_image_features
        lock = threading.Lock()

        def record(**kwargs):
            with lock:
                used.append((threading.current_thread().name, getattr(selected, "index", 0)))
            time.sleep(0.01)
            return encode(**kwargs)

        worker.model.get_image_features = record
        worker._vision_call_pool = VisionEncoderCallPool(2 * cards)
        worker._vision_model_lease = VisionModelLease(cards)
        return worker, used

    def test_concurrent_image_calls_spread_over_the_vision_models(self) -> None:
        worker, used = self._make_multi_card_vision_worker(3)
        try:
            features = [self._make_image_feature(float(value), f"image-{value}") for value in range(9)]
            encoded = worker._encode_vision_items([features])

            # The grid's first call runs once on each card's model on the worker thread, then calls overlap.
            assert used[:3] == [(threading.current_thread().name, index) for index in range(3)]
            overlapped = used[3:]
            assert len(overlapped) == 6
            assert all(name.startswith("mblt-encoder") for name, _ in overlapped)
            assert {index for _, index in overlapped} == {0, 1, 2}
            for value, feature in enumerate(features):
                torch.testing.assert_close(encoded[id(feature)].embeds, torch.full((2, 4), float(value)))

            used.clear()
            worker._encode_vision_items([[self._make_image_feature(float(value)) for value in range(10, 13)]])
            assert len(used) == 3 and all(name.startswith("mblt-encoder") for name, _ in used)
        finally:
            worker._vision_call_pool.shutdown()

    def test_vision_models_are_spread_only_with_use_mxq_model(self, monkeypatch) -> None:
        for name in ("THREADS", "IMAGES_PER_CALL", "PENDING_PIXEL_MIB"):
            monkeypatch.delenv(f"VLLM_MBLT_ENCODER_{name}", raising=False)
        worker = self._make_dynamic_vision_worker("global8", clusters=2)
        worker.model.model.visual.npu_backend.mxq_models = [object(), object()]
        worker._configure_vision_encoder_calls()
        try:
            assert worker._vision_call_pool.worker_count == 4
            assert worker._vision_model_lease is None
        finally:
            worker._vision_call_pool.shutdown()

        worker = self._make_dynamic_vision_worker("global8", clusters=2)
        worker.model.model.visual.npu_backend.mxq_models = [object(), object()]
        worker.model.model.visual.use_mxq_model = lambda index: contextlib.nullcontext(index)
        worker._configure_vision_encoder_calls()
        try:
            assert worker._vision_model_lease is not None and worker._vision_model_lease.count == 2
        finally:
            worker._vision_call_pool.shutdown()

    def test_configured_image_encoder_calls_override_the_core_mode_default(self, monkeypatch) -> None:
        for name in ("THREADS", "IMAGES_PER_CALL", "PENDING_PIXEL_MIB"):
            monkeypatch.delenv(f"VLLM_MBLT_ENCODER_{name}", raising=False)
        worker = self._make_dynamic_vision_worker("single", cores=8)
        worker._configure_vision_encoder_calls()
        try:
            assert worker._vision_call_pool.worker_count == 16
            assert worker._vision_pending_pixel_bytes == 16 * 64 * 1024 * 1024
        finally:
            worker._vision_call_pool.shutdown()

        worker = self._make_dynamic_vision_worker("single", cores=8)
        worker.vllm_config.load_config = SimpleNamespace(
            model_loader_extra_config={"vision_encoder_threads": 1, "vision_encoder_pending_pixel_mib": 32}
        )
        worker._configure_vision_encoder_calls()
        assert worker._vision_call_pool is None

        monkeypatch.setenv("VLLM_MBLT_ENCODER_THREADS", "3")
        worker._configure_vision_encoder_calls()
        try:
            assert worker._vision_call_pool.worker_count == 3
            assert worker._vision_pending_pixel_bytes == 32 * 1024 * 1024
        finally:
            worker._vision_call_pool.shutdown()

    def test_execute_model_encodes_a_steps_new_vision_requests_together(self) -> None:
        worker, calls = self._make_qwen3_vl_encoder_worker()
        worker._supports_deepstack_input = lambda: False
        encoded_batches: list[list[int]] = []
        encode = worker._encode_vision_items

        def record_encode(feature_lists):
            encoded_batches.append([len(features or ()) for features in feature_lists])
            return encode(feature_lists)

        built: dict[str, torch.Tensor] = {}

        def build_prompt_embeds(prompt_token_ids, prompt_embeds, mm_features, encoded_vision=None):
            assert encoded_vision is not None and all(id(feature) in encoded_vision for feature in mm_features)
            merged, _ = MbltWorker._build_prompt_embeds(
                worker, prompt_token_ids, prompt_embeds, mm_features, encoded_vision
            )
            built[str(float(mm_features[0].data["pixel_values"][0, 0]))] = merged
            raise _StopAfterPromptEmbeds

        worker._encode_vision_items = record_encode
        worker._build_prompt_embeds = build_prompt_embeds
        scheduler_output = self._make_scheduler_output({"a": 4, "b": 4})
        scheduler_output.scheduled_new_reqs = [
            self._make_new_request(req_id, torch.zeros(4, 4), [self._make_image_feature(value)], session_id=req_id)
            for req_id, value in (("a", 1.0), ("b", 2.0))
        ]

        with pytest.raises(_StopAfterPromptEmbeds):
            worker.execute_model(scheduler_output)

        assert encoded_batches == [[1, 1]]
        assert len(calls) == 1 and tuple(calls[0]["pixel_values"].shape) == (2, 3)
        torch.testing.assert_close(built["1.0"][1:3], torch.full((2, 4), 1.0))

    def test_build_deepstack_input_embeds_pads_decode_tokens(self) -> None:
        worker = self._make_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), [1, 2])
        req_state.prompt_len = 4
        req_state.prompt_deepstack_embeds = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
        sliced = worker._build_deepstack_input_embeds(req_state, 2, 6)
        assert sliced is not None
        assert sliced is not None
        assert tuple(sliced.shape) == (2, 4, 3)
        np.testing.assert_array_equal(sliced[:, :2, :], req_state.prompt_deepstack_embeds[:, 2:4, :])
        np.testing.assert_array_equal(sliced[:, 2:, :], np.zeros((2, 2, 3), dtype=np.float32))

    def test_batch_vlm_no_longer_fails_fast_for_qwen3_vl(self) -> None:
        worker = self._make_worker()
        worker.model_config.hf_config = SimpleNamespace(model_type="mobilint-qwen3_vl")
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), [1, 2])
        req_state.is_multimodal = True
        req_state.prompt_deepstack_embeds = np.zeros((2, 3, 4), dtype=np.float32)
        worker._ensure_batch_vlm_supported(req_state)

    def test_request_caches_route_global_slot_to_backend_model(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 4
        model0 = FakeKVSlotModel("zero")
        model1 = FakeKVSlotModel("one")
        worker.cache_model = model0
        worker.cache_backend = SimpleNamespace(mxq_models=[model0, model1], k_per_model=2)
        worker._reset_cache_slots()

        # Slots go round-robin over the cards: slot s is (s % 2, s // 2), so slots 1 and 3 are model1's.
        cache = worker.request_caches.new_cache(3)
        worker.request_caches.prepare(cache, 3, 0)
        cache.update_seen_tokens(4)
        moved = worker.request_caches.relocate(cache, 1, 4)
        worker.request_caches.prepare(moved, 1, 4)

        assert cache.slot_of(0) == (1, 1)
        assert moved.slot_of(0) == (1, 0)
        assert model1.dumps == [1]
        assert [cache_id for cache_id, _ in model1.loads] == [0]
        assert model0.dumps == [] and model0.loads == []

    def test_concurrent_requests_spread_over_the_cards(self) -> None:
        """Three cards x K=4: the first requests get one slot on each card, and their caches sit there."""
        worker = self._make_worker()
        worker.max_batch_size = 12
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=12, block_size=128)
        models = [FakeKVSlotModel(f"card{i}") for i in range(3)]
        worker.cache_model = models[0]
        worker.cache_backend = SimpleNamespace(mxq_models=models, k_per_model=4)
        worker._reset_cache_slots()

        slots = [worker._assign_cache_slot(f"r{i}") for i in range(4)]
        rows = [worker.request_caches.new_cache(slot_id).slot_of(0) for slot_id in slots]

        assert rows == [(0, 0), (1, 0), (2, 0), (0, 1)]

    def test_request_cache_slots_cover_every_row_once(self) -> None:
        """A capacity that is not a multiple of the card count still maps to distinct rows inside each card's K."""
        request_caches = RequestCacheSlots([FakeKVSlotModel(f"card{i}") for i in range(3)], k_per_model=16)

        rows = [request_caches._row_slot(slot_id) for slot_id in range(40)]

        assert len(set(rows)) == 40
        assert all(cache_id < 16 for _model_idx, cache_id in rows)
        assert {model_idx for model_idx, _cache_id in rows[:3]} == {0, 1, 2}
        assert sorted(request_caches._row_slot(slot_id) for slot_id in range(48)) == [
            (m, c) for m in range(3) for c in range(16)
        ]
        with pytest.raises(RuntimeError, match="exceeds the loaded multi-card capacity"):
            request_caches._row_slot(48)

    def test_single_card_slots_keep_their_cache_ids(self) -> None:
        request_caches = RequestCacheSlots([FakeKVSlotModel()], k_per_model=8)

        assert [request_caches._row_slot(slot_id) for slot_id in range(8)] == [(0, i) for i in range(8)]

    @pytest.mark.parametrize("multimodal", [False, True])
    def test_resolve_cache_backend_finds_text_backend(self, multimodal: bool) -> None:
        worker = self._make_worker()
        cache_model = object()
        backend = SimpleNamespace(mxq_models=[cache_model], k_per_model=1)
        text_model = SimpleNamespace(npu_backend=backend)
        worker.cache_model = cache_model
        worker.model = SimpleNamespace(model=SimpleNamespace(language_model=text_model)) if multimodal else text_model

        assert worker._resolve_cache_backend() is backend

    def test_single_request_on_a_batch_model_runs_on_its_slot(self) -> None:
        worker = self._make_worker()
        worker.max_batch_size = 16
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=16, block_size=128)
        worker.req_states = {}

        req_state = self._make_request_state(worker, SamplingParams.from_optional(temperature=0.0), [1, 2, 3, 4, 5])
        req_state.prompt_len = 5
        req_state.prompt_embeds = np.ones((5, 4), dtype=np.float32)
        worker.req_states = {"text": req_state}

        worker.cache_model = SimpleNamespace(get_model_output_shape=lambda: [(16, 8)])
        forward = self._install_zero_forward(worker, vocab_size=8)
        worker._load_snapshot_if_needed = lambda _req_id, req_state, **_kwargs: int(req_state.num_computed_tokens)
        worker._infer_logits_with_sequence = lambda *_args, **_kwargs: pytest.fail(
            "batch-compiled single request used cache_size-only infer"
        )
        worker._make_sampling_metadata = lambda _states: None
        worker._sample_next_token = lambda _logits, _metadata: SimpleNamespace(
            sampled_token_ids=torch.tensor([[9]], dtype=torch.int64),
            logprobs_tensors=None,
        )

        output = worker.execute_model(self._make_scheduler_output({"text": 5}))

        assert output is not None
        assert output.sampled_token_ids[output.req_id_to_index["text"]] == [9]
        assert forward.calls == [((5, 0, 0),)]

    def test_init_uses_text_runtime_max_batch_size_for_cache_slots(self, monkeypatch) -> None:
        def worker_base_init(self, vllm_config, local_rank, rank, distributed_init_method, is_driver_worker=False):
            self.vllm_config = vllm_config
            self.local_rank = local_rank
            self.rank = rank

        monkeypatch.setattr("vllm_mblt.mblt_worker.WorkerBase.__init__", worker_base_init)
        config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=128),
            load_config=SimpleNamespace(
                model_loader_extra_config={"core_mode": "global4", "max_batch_size": 16, "text_max_batch_size": 4}
            ),
            model_config=SimpleNamespace(max_model_len=1024, hf_config=SimpleNamespace(model_type="mobilint-qwen3_vl")),
            scheduler_config=SimpleNamespace(enable_chunked_prefill=True, max_num_batched_tokens=128),
        )

        worker = MbltWorker(config, local_rank=0, rank=0, distributed_init_method="env://")

        assert worker.max_batch_size == 4
        assert worker.runtime_cache.free_slots == [0, 1, 2, 3]

    def test_init_uses_vlm_text_config_max_batch_size_for_cache_slots(self, monkeypatch) -> None:
        def worker_base_init(self, vllm_config, local_rank, rank, distributed_init_method, is_driver_worker=False):
            self.vllm_config = vllm_config
            self.local_rank = local_rank
            self.rank = rank

        monkeypatch.setattr("vllm_mblt.mblt_worker.WorkerBase.__init__", worker_base_init)
        config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=128),
            load_config=SimpleNamespace(model_loader_extra_config={}),
            model_config=SimpleNamespace(
                max_model_len=1024,
                hf_config=SimpleNamespace(
                    model_type="mobilint-qwen3_vl",
                    text_config=SimpleNamespace(max_batch_size=16),
                ),
            ),
            scheduler_config=SimpleNamespace(enable_chunked_prefill=True, max_num_batched_tokens=128),
        )

        worker = MbltWorker(config, local_rank=0, rank=0, distributed_init_method="env://")

        assert worker.max_batch_size == 16
        assert worker.runtime_cache.free_slots == list(range(16))

    def test_init_uses_shared_text_only_max_batch_size_for_cache_slots(self, monkeypatch) -> None:
        def worker_base_init(self, vllm_config, local_rank, rank, distributed_init_method, is_driver_worker=False):
            self.vllm_config = vllm_config
            self.local_rank = local_rank
            self.rank = rank

        monkeypatch.setattr("vllm_mblt.mblt_worker.WorkerBase.__init__", worker_base_init)
        config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=128),
            load_config=SimpleNamespace(
                model_loader_extra_config={"core_mode": "global4", "max_batch_size": 16, "text_max_batch_size": 4}
            ),
            model_config=SimpleNamespace(max_model_len=1024, hf_config=SimpleNamespace(model_type="qwen2")),
            scheduler_config=SimpleNamespace(enable_chunked_prefill=True, max_num_batched_tokens=128),
        )

        worker = MbltWorker(config, local_rank=0, rank=0, distributed_init_method="env://")

        assert worker.max_batch_size == 16
        assert worker.runtime_cache.free_slots == list(range(16))

    def test_load_model_passes_text_runtime_layout_kwargs_to_from_pretrained(self, monkeypatch) -> None:
        worker = MbltWorker.__new__(MbltWorker)
        worker.rank = 0
        worker.local_rank = 0
        worker.model = None
        worker.cache_model = None
        worker.max_batch_size = 1
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=1, block_size=128)
        worker.load_config = SimpleNamespace(
            model_loader_extra_config={
                "dev_no": 2,
                "mxq_path": "/tmp/model.mxq",
                "max_batch_size": 8,
                "npu_prefill_chunk_size": {"global8": 512},
                "target_cores": ["1:0"],
                "target_clusters": [0, 1],
                "core_mode": "global8",
                "text_core_mode": "single",
                "text_target_cores": ["0:0"],
                "vision_mxq_path": "/tmp/vision.mxq",
                "vision_core_mode": "global4",
                "vision_target_clusters": [0],
                "unrelated": "ignored",
            }
        )
        worker.model_config = SimpleNamespace(
            model="mobilint/test-model", hf_config=SimpleNamespace(model_type="qwen2"), model_kwargs={}, hf_overrides={}
        )
        worker.vllm_config = SimpleNamespace(
            load_config=SimpleNamespace(model_loader_extra_config={}), model_config=worker.model_config
        )
        fake_model = SimpleNamespace(
            eval=lambda: None,
            get_input_embeddings=lambda: SimpleNamespace(),
            get_cache_mxq_model=lambda: SimpleNamespace(),
        )
        calls = []

        def from_pretrained(*args, **kwargs):
            calls.append((args, kwargs))
            return fake_model

        monkeypatch.setattr("vllm_mblt.mblt_worker.AutoModelForCausalLM.from_pretrained", from_pretrained)

        worker.load_model()

        assert calls == [
            (
                ("mobilint/test-model",),
                {
                    "trust_remote_code": True,
                    "dtype": torch.float32,
                    "dev_no": 2,
                    "mxq_path": "/tmp/model.mxq",
                    "max_batch_size": 8,
                    "npu_prefill_chunk_size": {"global8": 512},
                    "target_cores": ["1:0"],
                    "target_clusters": [0, 1],
                    "core_mode": "global8",
                    "text_core_mode": "single",
                    "text_target_cores": ["0:0"],
                    "vision_mxq_path": "/tmp/vision.mxq",
                    "vision_core_mode": "global4",
                    "vision_target_clusters": [0],
                },
            )
        ]

    def test_load_model_expands_vlm_runtime_layout_kwargs_to_subconfigs(self, monkeypatch) -> None:
        worker = MbltWorker.__new__(MbltWorker)
        worker.rank = 0
        worker.local_rank = 0
        worker.model = None
        worker.cache_model = None
        worker.max_batch_size = 1
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=1, block_size=128)
        worker.load_config = SimpleNamespace(
            model_loader_extra_config={
                "dev_no": 0,
                "mxq_path": "/tmp/ignored-top-level.mxq",
                "max_batch_size": 4,
                "npu_prefill_chunk_size": {"global4": 256},
                "target_cores": ["1:0"],
                "target_clusters": [0, 1],
                "core_mode": "global4",
                "text_core_mode": "single",
                "text_target_cores": ["0:0"],
                "vision_mxq_path": "/tmp/vision.mxq",
                "vision_core_mode": "multi",
                "vision_target_clusters": [0],
            }
        )
        worker.model_config = SimpleNamespace(
            model="mobilint/Qwen3-VL-2B-Instruct",
            hf_config=SimpleNamespace(model_type="mobilint-qwen3_vl"),
            model_kwargs={},
            hf_overrides={},
        )
        worker.vllm_config = SimpleNamespace(
            load_config=SimpleNamespace(model_loader_extra_config={}), model_config=worker.model_config
        )
        fake_model = SimpleNamespace(
            eval=lambda: None,
            get_input_embeddings=lambda: SimpleNamespace(),
            get_cache_mxq_model=lambda: SimpleNamespace(),
        )
        calls = []

        def from_pretrained(*args, **kwargs):
            calls.append((args, kwargs))
            return fake_model

        monkeypatch.setattr("vllm_mblt.mblt_worker.AutoModelForImageTextToText.from_pretrained", from_pretrained)

        worker.load_model()

        assert calls == [
            (
                ("mobilint/Qwen3-VL-2B-Instruct",),
                {
                    "trust_remote_code": True,
                    "dtype": torch.float32,
                    "vision_dev_no": 0,
                    "text_dev_no": 0,
                    "vision_max_batch_size": 4,
                    "text_max_batch_size": 4,
                    "vision_npu_prefill_chunk_size": {"global4": 256},
                    "text_npu_prefill_chunk_size": {"global4": 256},
                    "vision_target_cores": ["1:0"],
                    "text_target_cores": ["0:0"],
                    "vision_target_clusters": [0],
                    "text_target_clusters": [0, 1],
                    "vision_core_mode": "multi",
                    "text_core_mode": "single",
                    "vision_mxq_path": "/tmp/vision.mxq",
                },
            )
        ]

    @pytest.mark.parametrize(
        ("model_type", "loader"),
        [("qwen2", "AutoModelForCausalLM"), ("mobilint-qwen3_vl", "AutoModelForImageTextToText")],
    )
    @pytest.mark.parametrize(
        ("revision", "code_revision"),
        [(None, None), ("bs16", None), ("0123456789abcdef0123456789abcdef01234567", "bs16")],
    )
    def test_load_model_forwards_hub_revision_to_from_pretrained(
        self, monkeypatch, model_type, loader, revision, code_revision
    ) -> None:
        worker = MbltWorker.__new__(MbltWorker)
        worker.rank = 0
        worker.local_rank = 0
        worker.model = None
        worker.cache_model = None
        worker.max_batch_size = 1
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=1, block_size=128)
        worker.load_config = SimpleNamespace(model_loader_extra_config={"dev_no": 0, "core_mode": "global4"})
        worker.model_config = SimpleNamespace(
            model="mobilint/test-model",
            revision=revision,
            code_revision=code_revision,
            hf_config=SimpleNamespace(model_type=model_type),
            model_kwargs={},
            hf_overrides={},
        )
        worker.vllm_config = SimpleNamespace(
            load_config=SimpleNamespace(model_loader_extra_config={}), model_config=worker.model_config
        )
        fake_model = SimpleNamespace(
            eval=lambda: None,
            get_input_embeddings=lambda: SimpleNamespace(),
            get_cache_mxq_model=lambda: SimpleNamespace(),
        )
        calls = []

        def from_pretrained(*args, **kwargs):
            calls.append((args, kwargs))
            return fake_model

        monkeypatch.setattr(f"vllm_mblt.mblt_worker.{loader}.from_pretrained", from_pretrained)

        worker.load_model()

        if model_type == "qwen2":
            backend_kwargs = {"dev_no": 0, "core_mode": "global4"}
        else:
            backend_kwargs = {
                "vision_dev_no": 0,
                "text_dev_no": 0,
                "vision_core_mode": "global4",
                "text_core_mode": "global4",
            }
        hub_kwargs = {
            key: value for key, value in (("revision", revision), ("code_revision", code_revision)) if value is not None
        }
        assert calls == [
            (
                ("mobilint/test-model",),
                {"trust_remote_code": True, "dtype": torch.float32, **backend_kwargs, **hub_kwargs},
            )
        ]

    def test_load_model_reconciles_qwen3_vl_dynamic_vision_when_available(self, monkeypatch) -> None:
        worker = MbltWorker.__new__(MbltWorker)
        worker.rank = 0
        worker.local_rank = 0
        worker.model = None
        worker.cache_model = None
        worker.max_batch_size = 1
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=1, block_size=128)
        worker.load_config = SimpleNamespace(model_loader_extra_config={})
        worker.model_config = SimpleNamespace(
            model="mobilint/Qwen3-VL-8B-Instruct-Batch16",
            hf_config=SimpleNamespace(model_type="mobilint-qwen3_vl", text_config=SimpleNamespace(max_batch_size=16)),
            model_kwargs={},
            hf_overrides={},
        )
        worker.vllm_config = SimpleNamespace(
            load_config=SimpleNamespace(model_loader_extra_config={}), model_config=worker.model_config
        )
        calls = []
        fake_model = SimpleNamespace(
            eval=lambda: None,
            get_input_embeddings=lambda: SimpleNamespace(),
            # A Batch16 text MXQ with its RoPE input: inputs_embeds, rope, deepstack.
            get_cache_mxq_model=lambda: SimpleNamespace(
                get_num_model_variants=lambda: 1,
                get_model_variant_handle=lambda _idx: SimpleNamespace(
                    get_model_input_shape=lambda: [(1, -1, 4), (1, -1, 2), (3, -1, 4)]
                ),
            ),
            sync_dynamic_vision_from_model=lambda: calls.append("sync"),
        )

        monkeypatch.setattr(
            "vllm_mblt.mblt_worker.AutoModelForImageTextToText.from_pretrained",
            lambda *_args, **_kwargs: fake_model,
        )

        worker.load_model()

        assert calls == ["sync"]

    def _run_request_cache(self, worker: MbltWorker, req_state: RequestState, num_tokens: int) -> None:
        """Have ``num_tokens`` tokens of the request run on its slot, as an infer leaves its cache."""
        slot_key = worker._slot_key(req_state.cache_slot_id)
        cache = worker._request_cache(req_state, req_state.cache_slot_id)
        worker.request_caches.prepare(cache, slot_key, 0)
        cache.update_seen_tokens(num_tokens)

    def _make_two_slot_worker(self) -> MbltWorker:
        worker = self._make_worker()
        worker.max_batch_size = 2
        worker.runtime_cache = MbltRuntimeCacheManager(max_batch_size=2, block_size=128)
        worker.prefix_cache_cost_model = PrefixCacheCostModel(block_size=128)
        return worker

    def test_batch_request_cache_is_reused_without_load(self) -> None:
        worker = self._make_two_slot_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        req_state.cache_slot_id = 1
        self._run_request_cache(worker, req_state, 16)
        req_state.num_computed_tokens = 16

        cache_size = worker._load_snapshot_if_needed("request", req_state, slot_id=1)

        assert cache_size == 16
        assert worker.kv_slot_models[0].loads == []
        assert worker.kv_slot_models[0].dumps == []

    def test_batch_request_cache_shorter_than_scheduler_continues_from_it_and_warns(self, caplog) -> None:
        worker = self._make_two_slot_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        req_state.cache_slot_id = 1
        # The cache holds 8 tokens while the scheduler believes 16 are computed.
        self._run_request_cache(worker, req_state, 8)
        req_state.num_computed_tokens = 16

        with caplog.at_level("WARNING"):
            cache_size = worker._load_snapshot_if_needed("request", req_state, slot_id=1)

        assert cache_size == 8
        assert worker._live_cache_prefix_incomplete_count == 1
        assert "holds fewer tokens than the scheduler expects" in caplog.text

    def test_single_request_cache_shorter_than_scheduler_continues_from_it_and_warns(self, caplog) -> None:
        worker = self._make_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        self._run_request_cache(worker, req_state, 8)
        req_state.num_computed_tokens = 16

        with caplog.at_level("WARNING"):
            cache_size = worker._load_snapshot_if_needed("request", req_state)

        assert cache_size == 8
        assert worker._live_cache_prefix_incomplete_count == 1
        assert "holds fewer tokens than the scheduler expects" in caplog.text

    def test_execute_model_runs_the_request_on_its_own_cache(self) -> None:
        worker = self._make_two_slot_worker()
        worker.max_seq_len = 256
        req_state = self._make_request_state(worker, SamplingParams.from_optional(temperature=0.0), [1, 2, 3, 4])
        req_state.prompt_embeds = np.zeros((4, 8), dtype=np.float32)
        req_state.prompt_len = 4
        req_state.cache_slot_id = 0
        worker.req_states = {"req": req_state}
        worker.runtime_cache.req_to_slot = {"req": 0}
        worker.runtime_cache.slot_to_req = {0: "req"}
        worker.runtime_cache.free_slots = [1]
        worker._infer_normal_logits_batch_chunked = lambda **kwargs: {
            index: InferenceLogits(
                last_token_logits=np.zeros((32000,), dtype=np.float32),
                full_sequence_logits=None,
            )
            for index in kwargs["output_indices"]
        }

        output = worker.execute_model(self._make_scheduler_output({"req": 4}))

        assert output.req_ids == ["req"]
        assert req_state.num_computed_tokens == 4
        assert req_state.kv_cache.slot_of(0) == (0, 0)
        assert req_state.kv_cache.is_resident
        assert worker._slot_caches[0] == ("req", req_state.kv_cache)

    def test_finished_batch_request_that_never_ran_is_not_snapshotted(self) -> None:
        worker = self._make_two_slot_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(16)))
        req_state.num_computed_tokens = 16
        req_state.cache_slot_id = 0
        worker.req_states = {"aborted": req_state}
        worker.runtime_cache.req_to_slot = {"aborted": 0}
        worker.runtime_cache.slot_to_req = {0: "aborted"}
        worker.runtime_cache.free_slots = [1]

        worker._finalize_finished_request("aborted")

        assert worker.kv_slot_models[0].dumps == []
        assert worker.runtime_cache.get_snapshot("aborted") is None
        assert worker.runtime_cache.free_slots == [0, 1]

    def test_finished_batch_request_keeps_its_cache_as_snapshot_without_dumping(self) -> None:
        worker = self._make_two_slot_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(16)))
        req_state.num_computed_tokens = 16
        req_state.cache_slot_id = 0
        self._run_request_cache(worker, req_state, 16)
        worker.req_states = {"done": req_state}
        worker.runtime_cache.req_to_slot = {"done": 0}
        worker.runtime_cache.slot_to_req = {0: "done"}
        worker.runtime_cache.free_slots = [1]
        model = worker.kv_slot_models[0]

        worker._finalize_finished_request("done")

        snapshot = worker.runtime_cache.get_snapshot("done")
        assert snapshot is not None and snapshot.blobs is req_state.kv_cache
        assert model.dumps == []
        # The KV leaves the slot only when another request's cache takes it.
        other = self._make_request_state(worker, SamplingParams.from_optional(), list(range(4)))
        other.cache_slot_id = 0
        self._run_request_cache(worker, other, 4)
        assert model.dumps == [0]
        assert snapshot.blobs.get_seq_length() == 16

    def test_finished_request_without_prefix_caching_is_dropped_without_dumping(self) -> None:
        worker = self._make_two_slot_worker()
        worker.vllm_config.cache_config.enable_prefix_caching = False
        worker.runtime_cache.enable_prefix_caching = False
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(16)))
        req_state.num_computed_tokens = 16
        req_state.cache_slot_id = 0
        self._run_request_cache(worker, req_state, 16)
        worker.req_states = {"done": req_state}
        worker.runtime_cache.req_to_slot = {"done": 0}
        worker.runtime_cache.slot_to_req = {0: "done"}
        worker.runtime_cache.free_slots = [1]

        worker._finalize_finished_request("done")
        del req_state
        other = self._make_request_state(worker, SamplingParams.from_optional(), list(range(4)))
        other.cache_slot_id = 0
        self._run_request_cache(worker, other, 4)

        assert worker.runtime_cache.get_snapshot("done") is None
        assert worker.kv_slot_models[0].dumps == []

    def test_sampling_penalties_are_enabled_by_default(self) -> None:
        assert _resolve_enable_sampling_penalties(None)
        assert _resolve_enable_sampling_penalties("1")
        assert _resolve_enable_sampling_penalties("true")
        assert not _resolve_enable_sampling_penalties("0")
        assert not _resolve_enable_sampling_penalties("")

    def test_requested_sampling_penalties_reach_the_sampler_by_default(self) -> None:
        worker = self._make_worker()
        sampling_params = SamplingParams.from_optional(
            frequency_penalty=0.5, presence_penalty=0.2, repetition_penalty=1.1
        )
        req_state = self._make_request_state(worker, sampling_params, [1, 2, 3])

        metadata = worker._make_sampling_metadata([req_state])

        assert not metadata.no_penalties
        assert metadata.frequency_penalties.tolist() == [pytest.approx(0.5)]
        assert metadata.presence_penalties.tolist() == [pytest.approx(0.2)]
        assert metadata.repetition_penalties.tolist() == [pytest.approx(1.1)]
        assert metadata.prompt_token_ids is not None

    def test_repetition_penalty_is_applied_to_logits_on_cpu(self) -> None:
        worker = self._make_worker()
        worker.model = SimpleNamespace(config=SimpleNamespace(vocab_size=4))
        sampling_params = SamplingParams.from_optional(temperature=0.0, repetition_penalty=2.0)
        req_state = self._make_request_state(worker, sampling_params, [0], output_token_ids=[1])
        sampling_metadata = worker._make_sampling_metadata([req_state])
        logits = torch.tensor([[1.0, 4.0, 3.0, 0.5]], dtype=torch.float32)

        sampler_output = worker._sample_next_token(logits=logits, sampling_metadata=sampling_metadata)

        # Token 0 is in the prompt and token 1 was generated, so both are
        # penalised; the unpenalised token 2 must win instead of token 1.
        assert int(sampler_output.sampled_token_ids[0, 0].item()) == 2

    def test_switched_out_request_is_saved_once_and_snapshotted_for_prefix_reuse(self) -> None:
        worker = self._make_worker()
        model = worker.kv_slot_models[0]
        live = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        live.block_ids = ([10],)
        live.first_seq_blocks = (10,)
        live.num_computed_tokens = 8
        other = self._make_request_state(worker, SamplingParams.from_optional(), list(range(100, 104)))
        worker.req_states = {"live": live, "other": other}
        worker._start_request_step("live", live, 0)
        self._run_request_cache(worker, live, 8)

        worker._start_request_step("other", other, worker._load_snapshot_if_needed("other", other))

        # The slot's owner table saved "live" when "other" took the slot; the snapshot copies that save.
        assert model.dumps == [0]
        snapshot = worker.runtime_cache.get_snapshot("live")
        assert snapshot is not None
        assert snapshot.num_tokens == 8
        assert snapshot.cache_token_ids == tuple(range(8))
        assert snapshot.blobs is not live.kv_cache

    def test_switched_out_snapshot_does_not_advertise_more_tokens_than_cached(self) -> None:
        worker = self._make_worker()
        live = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        live.block_ids = ([10],)
        live.first_seq_blocks = (10,)
        other = self._make_request_state(worker, SamplingParams.from_optional(), list(range(4)))
        worker.req_states = {"live": live, "other": other}
        worker._start_request_step("live", live, 0)
        self._run_request_cache(worker, live, 8)
        # The scheduler view says 32 tokens, the cache only holds 8.
        live.num_computed_tokens = 32

        worker._start_request_step("other", other, worker._load_snapshot_if_needed("other", other))

        snapshot = worker.runtime_cache.get_snapshot("live")
        assert snapshot is not None
        assert snapshot.num_tokens == 8
        assert snapshot.cache_token_ids == tuple(range(8))

    def test_switched_out_request_with_empty_cache_is_not_snapshotted(self) -> None:
        worker = self._make_worker()
        live = self._make_request_state(worker, SamplingParams.from_optional(), list(range(32)))
        live.num_computed_tokens = 32
        other = self._make_request_state(worker, SamplingParams.from_optional(), list(range(4)))
        worker.req_states = {"live": live, "other": other}
        worker._start_request_step("live", live, 0)

        worker._start_request_step("other", other, worker._load_snapshot_if_needed("other", other))

        assert worker.kv_slot_models[0].dumps == []
        assert worker.runtime_cache.get_snapshot("live") is None

    def test_finalize_clamps_snapshot_to_the_tokens_the_cache_holds(self) -> None:
        worker = self._make_two_slot_worker()
        req_state = self._make_request_state(worker, SamplingParams.from_optional(), list(range(64)))
        req_state.block_ids = ([10],)
        req_state.first_seq_blocks = (10,)
        req_state.cache_slot_id = 0
        self._run_request_cache(worker, req_state, 16)
        req_state.num_computed_tokens = 64
        worker.req_states = {"done": req_state}
        worker.runtime_cache.req_to_slot = {"done": 0}
        worker.runtime_cache.slot_to_req = {0: "done"}
        worker.runtime_cache.free_slots = [1]

        worker._finalize_finished_request("done")

        snapshot = worker.runtime_cache.get_snapshot("done")
        assert snapshot is not None
        assert snapshot.num_tokens == 16

    def test_switched_back_request_resumes_from_the_kv_its_cache_holds(self) -> None:
        worker = self._make_worker()
        model = worker.kv_slot_models[0]
        live = self._make_request_state(worker, SamplingParams.from_optional(), list(range(256)))
        live.block_ids = ([10, 11],)
        live.first_seq_blocks = (10, 11)
        other = self._make_request_state(worker, SamplingParams.from_optional(), list(range(4)))
        worker.req_states = {"live": live, "other": other}
        worker._start_request_step("live", live, 0)
        self._run_request_cache(worker, live, 128)
        live.num_computed_tokens = 256
        # Another request takes the slot, then "live" comes back.
        worker._start_request_step("other", other, worker._load_snapshot_if_needed("other", other))
        self._run_request_cache(worker, other, 4)

        cache_size = worker._load_snapshot_if_needed("live", live)
        worker._start_request_step("live", live, cache_size)

        # Decoding resumes at the 128 tokens of real KV, not at the scheduler's 256.
        assert cache_size == 128
        assert live.kv_cache.is_resident
        assert [cache_id for cache_id, _ in model.loads] == [0]

    def test_sampling_penalties_do_not_require_pinned_memory(self, monkeypatch, request) -> None:
        # Reproduces the CPU-runner failure: vLLM's penalty path builds its
        # output-token tensor through make_tensor_with_pad(), which calls
        # Tensor.pin_memory() whenever the platform claims pinned memory is
        # available. On a host without an NVIDIA driver that raises
        # "Found no NVIDIA driver on your system".
        def _explode(self, *args, **kwargs):
            raise RuntimeError("Found no NVIDIA driver on your system.")

        monkeypatch.setattr(torch.Tensor, "pin_memory", _explode, raising=True)
        # Force the plain-Linux branch of Platform.is_pin_memory_available, and
        # drop the @cache'd answer computed earlier in the process, so this
        # test fails without the MbltPlatform override even on a WSL host.
        monkeypatch.setattr("vllm.platforms.interface.in_wsl", lambda: False)
        is_pin_memory_available.cache_clear()
        request.addfinalizer(is_pin_memory_available.cache_clear)

        worker = self._make_worker()
        worker.model = SimpleNamespace(config=SimpleNamespace(vocab_size=4))
        sampling_params = SamplingParams.from_optional(temperature=0.0, repetition_penalty=2.0)
        req_state = self._make_request_state(worker, sampling_params, [0], output_token_ids=[1])
        sampling_metadata = worker._make_sampling_metadata([req_state])
        logits = torch.tensor([[1.0, 4.0, 3.0, 0.5]], dtype=torch.float32)

        sampler_output = worker._sample_next_token(logits=logits, sampling_metadata=sampling_metadata)

        assert int(sampler_output.sampled_token_ids[0, 0].item()) == 2


def _encoded(rows: int, value: float) -> EncodedVisionItem:
    return EncodedVisionItem(torch.full((rows, 256), value))  # 1 KiB per row


def test_encoder_output_cache_evicts_least_recently_used_items_within_its_budget() -> None:
    cache = EncoderOutputCache(3 * 1024)
    cache.put("a", _encoded(1, 1.0))
    cache.put("b", _encoded(1, 2.0))
    cache.put("c", _encoded(1, 3.0))
    assert cache.get("a") is not None  # "b" is now the least recently used

    cache.put("d", _encoded(1, 4.0))

    assert cache.get("b") is None
    assert {key for key in "acd" if cache.get(key) is not None} == {"a", "c", "d"}
    assert cache.nbytes == 3 * 1024

    cache.put("big", _encoded(4, 5.0))  # larger than the whole budget: not cached, nothing evicted
    assert cache.get("big") is None and len(cache) == 3


def test_encoder_output_cache_with_no_budget_keeps_nothing() -> None:
    cache = EncoderOutputCache(0)
    cache.put("a", _encoded(1, 1.0))
    assert cache.get("a") is None and len(cache) == 0


def test_concurrent_image_encoder_settings_come_from_the_environment_or_loader_config(monkeypatch) -> None:
    from vllm_mblt.mblt_worker import _resolve_vision_encoder_setting

    def threads(config: object) -> int:
        return _resolve_vision_encoder_setting(config, "VLLM_MBLT_ENCODER_THREADS", "vision_encoder_threads", 0, 1)

    config = SimpleNamespace(load_config=SimpleNamespace(model_loader_extra_config={"vision_encoder_threads": 4}))
    monkeypatch.delenv("VLLM_MBLT_ENCODER_THREADS", raising=False)
    assert threads(SimpleNamespace()) == 0  # unset: the core-mode default applies
    assert threads(config) == 4
    monkeypatch.setenv("VLLM_MBLT_ENCODER_THREADS", "8")
    assert threads(config) == 8
    for invalid in ("0", "many"):
        monkeypatch.setenv("VLLM_MBLT_ENCODER_THREADS", invalid)
        assert threads(config) == 0


def test_encoder_cache_budget_comes_from_the_environment(monkeypatch) -> None:
    from vllm_mblt.mblt_worker import DEFAULT_ENCODER_CACHE_MAX_HOST_MIB, _resolve_encoder_cache_max_host_mib

    monkeypatch.delenv("VLLM_MBLT_ENCODER_CACHE_MAX_HOST_MIB", raising=False)
    assert _resolve_encoder_cache_max_host_mib() == DEFAULT_ENCODER_CACHE_MAX_HOST_MIB
    monkeypatch.setenv("VLLM_MBLT_ENCODER_CACHE_MAX_HOST_MIB", "0")
    assert _resolve_encoder_cache_max_host_mib() == 0
    monkeypatch.setenv("VLLM_MBLT_ENCODER_CACHE_MAX_HOST_MIB", "lots")
    assert _resolve_encoder_cache_max_host_mib() == DEFAULT_ENCODER_CACHE_MAX_HOST_MIB
