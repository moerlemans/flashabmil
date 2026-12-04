"""Kernel dispatch for the pool kernels: device queries, fp32 dot precision, the per-shape config
cache with autotuning (`run_with_fallback`), shared-memory pre-filtering and the CUDA-graph GC guard.
Host code only: no Triton kernels here."""
import contextlib
import functools
import gc
import os

import torch
import triton
from triton.runtime.errors import OutOfResources


def _capturing() -> bool:
    """True while a CUDA graph is being captured; False without CUDA (Triton interpreter, CPU CI)."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@functools.lru_cache(maxsize=None)
def _cuda_props(index: int):
    p = torch.cuda.get_device_properties(index)
    return p.major, p.multi_processor_count


def device_guard(device):
    """Triton launches on the *current* CUDA device; make that the tensors' device (cuda:1 etc.)."""
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _dev_index(device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def tf32_allowed() -> bool:
    """Same switch PyTorch's own fp32 matmuls obey: torch.backends.cuda.matmul.allow_tf32, i.e.
    torch.set_float32_matmul_precision("high"/"medium"). PyTorch's default is full fp32."""
    return torch.backends.cuda.matmul.allow_tf32


def dot_precision(dtype, device) -> str:
    """fp32 inputs: TF32 on sm_80+ only if PyTorch allows TF32 matmuls, else IEEE fp32 (Turing has no
    TF32, and Triton's lowering crashes on it there). Ignored by tl.dot for fp16/bf16 inputs."""
    if (dtype == torch.float32 and device.type == "cuda" and tf32_allowed()
            and _cuda_props(_dev_index(device))[0] >= 8):
        return "tf32"
    return "ieee"


def _num_sms(device) -> int:
    if device.type == "cuda":
        return _cuda_props(_dev_index(device))[1]
    return 4


_CHOSEN: dict = {}


def autotune_enabled(device) -> bool:
    return device.type == "cuda" and os.environ.get("FLASHABMIL_AUTOTUNE", "1") != "0"


def shape_bucket(B: int, N: int):
    """Autotune cache granularity: the best config depends on the total rows and parallelism."""
    return (triton.next_power_of_2(B), triton.next_power_of_2(max(N, 16)))


def _time_ms(launch, cfg, reps: int = 5) -> float:
    launch(cfg)                                  # compile + warm up
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        launch(cfg)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def no_gc_while_capturing(fn):
    """Pause Python's cyclic GC inside `fn` while a CUDA graph is being captured.

    torch >= 2.15 no longer gc.collect()s before a capture (torch.compiler.config.force_cudagraph_gc),
    so a dead cycle holding a Triton CompiledKernel (e.g. a previous model's Inductor kernels) can be
    collected mid-capture; its __del__ unloads a CUDA module, which is illegal while capturing and
    invalidates the capture. Our ops run the most Python per launch, so a GC pass is most likely to
    fire inside them. Outside capture this is one cheap check per call."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not (gc.isenabled() and _capturing()):
            return fn(*args, **kwargs)
        gc.disable()
        try:
            return fn(*args, **kwargs)
        finally:
            gc.enable()
    return wrapper


def run_with_fallback(key, candidates, launch, autotune: bool = False):
    """Call launch(cfg) for each candidate until one compiles; remember the winner per key.
    `candidates` is a zero-arg callable so the filtering only runs on a cache miss.

    A failed candidate's exception is kept without its traceback: the traceback references this
    frame (which holds `err`), and that cycle kept the failed launch's buffers alive until a later
    GC pass, which could free them in the middle of a CUDA-graph warmup / capture (torch.compile
    reduce-overhead failed with "not allocated in pool" / "operation not permitted when stream is
    capturing"). Timing is skipped while a CUDA graph is being captured (sync / events are illegal)."""
    cfg = _CHOSEN.get(key)
    if cfg is not None:
        return launch(cfg)
    cands = candidates()
    if autotune and _capturing():
        autotune = False
    if autotune and len(cands) > 1:
        # launches are idempotent (they only overwrite their outputs), so time each candidate,
        # then run the winner once more so every returned buffer comes from the same config
        best, err = None, None
        for c in cands:
            try:
                ms = _time_ms(launch, c)
            except OutOfResources as e:
                err = e.with_traceback(None)
                continue
            if best is None or ms < best[0]:
                best = (ms, c)
        if best is None:
            raise err if err is not None else RuntimeError(f"no kernel config for {key}")
        _CHOSEN[key] = best[1]
        return launch(best[1])
    err = None
    for cfg in cands:
        try:
            out = launch(cfg)
        except OutOfResources as e:
            err = e.with_traceback(None)
            continue
        _CHOSEN[key] = cfg
        return out
    raise err if err is not None else RuntimeError(f"no kernel config for {key}")


def max_shared_mem(device) -> int | None:
    if device.type != "cuda":
        return None                              # interpreter: no limit
    return _max_shared_mem(_dev_index(device))


@functools.lru_cache(maxsize=None)
def _max_shared_mem(index: int) -> int:
    from triton.runtime import driver
    return driver.active.utils.get_device_properties(index)["max_shared_mem"]


def _filter_generic(cands, config, device, smem_fn):
    """Candidates that fit the device's shared memory (estimated before compiling), or the caller's
    explicit config."""
    if config is not None:
        return [config]
    limit = max_shared_mem(device) if device is not None else None
    out = []
    for c in cands:
        if (limit is None or smem_fn(c) <= limit) and c not in out:
            out.append(c)
    return out


def chosen_configs() -> dict:
    """Which config each (kernel, device, dtype, H, ...) key resolved to (for logging/benchmarks)."""
    return dict(_CHOSEN)
