"""Opt-in encoder observations owned by the existing named profiler hook.

No SDK source files or serialization security settings are changed. The owned
instance hook lives only for the profile window; records serialize as JSON.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class EncoderCallObservation(BaseModel):
    thread_id: int
    thread_name: str
    start_ns: int
    infer_end_ns: int
    input_shapes: list[list[int]]
    input_dtypes: list[str]
    input_sha256: list[str]
    output_shapes: list[list[int]]
    output_dtypes: list[str]
    output_sha256: list[str]
    finite_outputs: bool
    input_buffer_bytes: int
    output_copy_bytes: int


class EncoderDeviceIdentity(BaseModel):
    visible_device_path: str
    character_major: int
    character_minor: int
    sysfs_device_path: str | None
    host_device_name: str | None
    pci_subsystem_device_id: str | None


class EncoderProbeResult(BaseModel):
    mode_observed: str
    frontend_mode: str
    configured_threads: int
    configured_group_images: int
    worker_module_sha256: str
    encoder_cache_mib_environment: str
    target_cores_observed: list[str]
    device_identity: EncoderDeviceIdentity | None
    device_identity_unavailable_reason: str | None
    configured_pending_pixel_bytes: int
    peak_pending_pixel_bytes: int = 0
    peak_pending_calls: int = 0
    peak_scoped_native_input_bytes: int = 0
    peak_scoped_output_copy_bytes: int = 0
    worker_high_water_rss_bytes: int | None = None
    worker_rss_observation_error: str | None = None
    calls: list[EncoderCallObservation]


class EncoderProbeState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    native: Any
    original_infer: Any
    observer: Any = None
    lock: Any = Field(default_factory=threading.Lock)
    calls: list[EncoderCallObservation] = Field(default_factory=list)
    active_input_buffer_bytes: int = 0
    active_output_copy_bytes: int = 0
    peak_input_buffer_bytes: int = 0
    peak_output_copy_bytes: int = 0


def install_encoder_probe(worker: Any) -> str:
    from pathlib import Path

    import vllm_mblt.mblt_worker as worker_module

    if hasattr(worker, "_encoder_benchmark_probe_state"):
        raise RuntimeError("owned encoder diagnostic already installed")
    visual = worker.model.model.visual
    native = visual.get_mxq_model()
    if "infer" in vars(native):
        raise RuntimeError("refuse replacing an existing native instance hook")
    state = EncoderProbeState(native=native, original_infer=native.infer)

    def observe(inputs: Any, *args: Any, **kwargs: Any) -> Any:
        arrays = inputs if isinstance(inputs, list) else [inputs]
        arrays = [np.asarray(array) for array in arrays]
        input_hashes = [hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() for array in arrays]
        input_bytes = sum(array.nbytes for array in arrays)
        output_copy_bytes = 0
        output_copy_accounted = False
        with state.lock:
            state.active_input_buffer_bytes += input_bytes
            state.peak_input_buffer_bytes = max(state.peak_input_buffer_bytes, state.active_input_buffer_bytes)
        try:
            start = time.perf_counter_ns()
            output = state.original_infer(inputs, *args, **kwargs)
            ended = time.perf_counter_ns()
            output_copy_bytes = sum(np.asarray(array).nbytes for array in output)
            with state.lock:
                # Scoped payload reservation, not unique physical RSS or SDK-internal allocation.
                state.active_output_copy_bytes += output_copy_bytes
                output_copy_accounted = True
                state.peak_output_copy_bytes = max(state.peak_output_copy_bytes, state.active_output_copy_bytes)
            copies = [np.asarray(array).copy(order="C") for array in output]
            observation = EncoderCallObservation(
                thread_id=threading.get_native_id(),
                thread_name=threading.current_thread().name,
                start_ns=start,
                infer_end_ns=ended,
                input_shapes=[list(array.shape) for array in arrays],
                input_dtypes=[str(array.dtype) for array in arrays],
                input_sha256=input_hashes,
                output_shapes=[list(array.shape) for array in copies],
                output_dtypes=[str(array.dtype) for array in copies],
                output_sha256=[hashlib.sha256(array.tobytes()).hexdigest() for array in copies],
                finite_outputs=all(bool(np.isfinite(array).all()) for array in copies),
                input_buffer_bytes=input_bytes,
                output_copy_bytes=output_copy_bytes,
            )
            with state.lock:
                state.calls.append(observation)
            return output
        finally:
            with state.lock:
                state.active_input_buffer_bytes -= input_bytes
                if output_copy_accounted:
                    state.active_output_copy_bytes -= output_copy_bytes

    # Optional physical metadata is collected before installing any observer/state.
    # Never substitute aries0 for an unavailable or differently selected backend.
    device_identity = None
    device_identity_unavailable_reason = None
    try:
        backend = visual.npu_backend
        device_number_selected = getattr(backend, "dev_no", None)
        device_family = str(getattr(backend, "target_device", "")).lower()
        if (
            not isinstance(device_number_selected, int)
            or isinstance(device_number_selected, bool)
            or device_number_selected < 0
        ):
            device_identity_unavailable_reason = "actual visual backend dev_no is not observable"
        elif device_family not in ("aries", "aries-rb"):
            device_identity_unavailable_reason = (
                f"physical path resolution not supported for observed backend target_device={device_family!r}"
            )
        else:
            device_path = Path(f"/dev/aries{device_number_selected}")
            device_number = device_path.stat().st_rdev
            device_major, device_minor = os.major(device_number), os.minor(device_number)
            sysfs_character = Path(f"/sys/dev/char/{device_major}:{device_minor}")
            sysfs_device = sysfs_character / "device"
            host_device_name = None
            uevent = sysfs_character / "uevent"
            if uevent.is_file():
                host_device_name = next(
                    (line.split("=", 1)[1] for line in uevent.read_text().splitlines() if line.startswith("DEVNAME=")),
                    None,
                )
            subsystem = sysfs_device / "subsystem_device"
            device_identity = EncoderDeviceIdentity(
                visible_device_path=str(device_path),
                character_major=device_major,
                character_minor=device_minor,
                sysfs_device_path=str(sysfs_device.resolve()) if sysfs_device.exists() else None,
                host_device_name=host_device_name,
                pci_subsystem_device_id=subsystem.read_text().strip() if subsystem.is_file() else None,
            )
    except Exception as error:
        device_identity_unavailable_reason = f"physical device metadata unavailable: {error!r}"
    result = EncoderProbeResult(
        mode_observed=str(native.get_core_mode()),
        frontend_mode=str(visual.npu_backend.core_mode),
        target_cores_observed=[str(core) for core in native.get_target_cores()],
        device_identity=device_identity,
        device_identity_unavailable_reason=device_identity_unavailable_reason,
        configured_threads=worker._vision_call_pool.worker_count,
        configured_group_images=worker._vision_group_images,
        configured_pending_pixel_bytes=worker._vision_pending_pixel_budget_bytes,
        worker_module_sha256=hashlib.sha256(Path(worker_module.__file__).read_bytes()).hexdigest(),
        encoder_cache_mib_environment=os.environ.get("VLLM_MBLT_ENCODER_CACHE_MAX_HOST_MIB", ""),
        calls=[],
    )
    payload = result.model_dump_json()
    state.observer = observe
    pool = worker._vision_call_pool
    pool.peak_pending_pixel_bytes = 0
    pool.peak_pending_calls = 0
    try:
        native.infer = observe
        worker._encoder_benchmark_probe_state = state
        worker._encoder_benchmark_probe_metadata = result
    except BaseException:
        if vars(native).get("infer") is observe:
            del native.infer
        if vars(worker).get("_encoder_benchmark_probe_state") is state:
            del worker._encoder_benchmark_probe_state
        if vars(worker).get("_encoder_benchmark_probe_metadata") is result:
            del worker._encoder_benchmark_probe_metadata
        raise
    return payload


def remove_encoder_probe(worker: Any) -> str:
    state = worker._encoder_benchmark_probe_state
    if vars(state.native).get("infer") is not state.observer:
        raise RuntimeError("native instance hook changed; refuse replacing another observer")
    del state.native.infer
    try:
        worker_rss = None
        worker_rss_error = None
        try:
            import resource
            import sys

            if sys.platform == "linux":
                worker_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
            else:
                worker_rss_error = "RSS units are only resolved for Linux workers"
        except Exception as error:
            worker_rss_error = f"worker RSS unavailable: {error!r}"
        result = worker._encoder_benchmark_probe_metadata.model_copy(
            update={
                "calls": list(state.calls),
                "peak_pending_pixel_bytes": worker._vision_call_pool.peak_pending_pixel_bytes,
                "peak_pending_calls": worker._vision_call_pool.peak_pending_calls,
                "peak_scoped_native_input_bytes": state.peak_input_buffer_bytes,
                "peak_scoped_output_copy_bytes": state.peak_output_copy_bytes,
                "worker_high_water_rss_bytes": worker_rss,
                "worker_rss_observation_error": worker_rss_error,
            }
        )
        return result.model_dump_json()
    finally:
        del worker._encoder_benchmark_probe_state
        del worker._encoder_benchmark_probe_metadata
