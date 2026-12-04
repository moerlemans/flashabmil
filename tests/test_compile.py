"""torch.compile compatibility: the flash encoder inside a compiled model (custom ops in ops.py)."""
import pytest
import torch

from conftest import DEVICE, gpu_only, make_bags
from flashabmil import ABMILEncoder, FlashABMILEncoder


def pair(hidden=(64,), F_=256, d=64):
    torch.manual_seed(0)
    ref = ABMILEncoder(F_, d, 1.0, list(hidden), [0.0] * len(hidden)).to(DEVICE)
    fl = FlashABMILEncoder(F_, d, 1.0, list(hidden), [0.0] * len(hidden)).to(DEVICE)
    fl.load_state_dict(ref.state_dict())
    return ref, fl


def step(m, x, mask, g):
    for p in m.parameters():
        p.grad = None
    z = m(x, mask)
    (z * g).sum().backward()
    return [z.detach()] + [p.grad.clone() for p in m.parameters()]


@gpu_only
def test_no_graph_breaks():
    _, fl = pair()
    x, mask = make_bags(2, 300, 256, ragged=True)
    expl = torch._dynamo.explain(fl)(x.to(DEVICE), mask.to(DEVICE))
    assert expl.graph_break_count == 0, [str(b.reason) for b in expl.break_reasons]


@gpu_only
@pytest.mark.parametrize("mode", ["default", "max-autotune-no-cudagraphs", "reduce-overhead"])
@pytest.mark.parametrize("hidden", [(64,), ()])          # ReLU-fold path and single-Linear path
def test_compiled_matches_eager(mode, hidden):
    torch._dynamo.reset()
    ref, fl = pair(hidden)
    comp = torch.compile(fl, mode=mode)
    x, mask = make_bags(2, 300, 256, ragged=True)
    x, mask = x.to(DEVICE), mask.to(DEVICE)
    g = torch.randn(2, 64, device=DEVICE)
    want = step(ref, x, mask, g)
    for _ in range(3):                                   # cudagraph warmup + recorded replays
        got = step(comp, x, mask, g)
    for a, b in zip(got, want):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (a - b).abs().max()


@gpu_only
def test_no_recompile_on_second_call():
    torch._dynamo.reset()
    _, fl = pair()
    comp = torch.compile(fl, fullgraph=True)
    x, mask = make_bags(2, 300, 256, ragged=True)
    x, mask = x.to(DEVICE), mask.to(DEVICE)
    comp(x, mask).sum().backward()
    with torch._dynamo.config.patch(error_on_recompile=True):
        comp(x, mask).sum().backward()


@gpu_only
def test_reduce_overhead_survives_failed_autotune_candidates(monkeypatch):
    """Regression: a candidate failing with OutOfResources during autotune (common for wide hidden
    layers / small-smem GPUs) used to leave a traceback cycle holding that launch's buffers; a later
    GC freed them inside the CUDA-graph warmup / capture and reduce-overhead crashed. Variable bag
    lengths: each new shape is autotuned during cudagraph warmup, then recorded and replayed."""
    from flashabmil.kernels import _dispatch as kd
    from triton.runtime.errors import OutOfResources

    monkeypatch.setenv("FLASHABMIL_AUTOTUNE", "1")
    monkeypatch.setattr(kd, "_CHOSEN", {})
    real, calls = kd._time_ms, [0]

    def flaky(launch, cfg, reps=5):                       # every third timed candidate "fails"
        out = launch(cfg)                                 # this frame holds the launch's buffers
        calls[0] += 1
        if calls[0] % 3 == 1:
            raise OutOfResources(1 << 20, 1 << 16, "shared memory")
        del out
        return real(launch, cfg, reps)

    monkeypatch.setattr(kd, "_time_ms", flaky)
    torch._dynamo.reset()
    ref, fl = pair()
    comp = torch.compile(fl, mode="reduce-overhead")
    for n in (300, 600, 300, 900, 600, 900, 300):
        x, mask = make_bags(2, n, 256, ragged=True)
        x, mask = x.to(DEVICE), mask.to(DEVICE)
        g = torch.randn(2, 64, device=DEVICE)
        want = step(ref, x, mask, g)
        got = step(comp, x, mask, g)
        for a, b in zip(got, want):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (a - b).abs().max()
    assert calls[0] > 3                                   # autotune actually ran


@gpu_only
def test_gc_paused_inside_ops_during_capture(monkeypatch):
    """torch >= 2.15 does not gc.collect() before a CUDA-graph capture; a GC pass inside our op could
    collect a dead Triton kernel whose __del__ unloads a module and invalidates the capture."""
    import gc
    from flashabmil.kernels import pool as kp

    _, fl = pair()
    fl.eval()
    x, mask = make_bags(2, 300, 256, ragged=True)
    x, mask = x.to(DEVICE), mask.to(DEVICE)
    real, states = kp.run_with_fallback, []

    def spy(*a, **k):
        states.append((torch.cuda.is_current_stream_capturing(), gc.isenabled()))
        return real(*a, **k)

    monkeypatch.setattr(kp, "run_with_fallback", spy)
    s = torch.cuda.Stream()
    with torch.no_grad():
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fl(x, mask)                                   # warmup: autotune + compile outside capture
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fl(x, mask)
    graph.replay()
    torch.cuda.synchronize()
    assert gc.isenabled()
    assert (False, True) in states and (True, False) in states, states
    assert torch.isfinite(out).all()
