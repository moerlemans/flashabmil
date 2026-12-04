"""Fused forward/backward vs eager PyTorch vs fp64 oracle (dropout off).

Two axes are tested separately instead of as one cartesian product:
  * specializations: every config x dtype x mask (each is its own compiled kernel)
    at one multi-tile shape (3 x 200: several tiles, N not a multiple of BLOCK_N);
  * shapes: tile/split edge cases (N < BLOCK_N, N == BLOCK_N, multi-split) for two configs only,
    since indexing/merge bugs don't depend on the config.
The full cartesian grid still exists: `pytest --full` (run before a release, on a big GPU).
"""
import pytest
import torch

from flashabmil.kernels import _dispatch
from conftest import (BF16_OK, CONFIGS, DEVICE, ON_GPU, assert_close_vs_oracle, full, make_bags,
                      make_pair)

DTYPES = [torch.float32] + ([torch.float16] if ON_GPU else []) + ([torch.bfloat16] if BF16_OK else [])
SPEC_SHAPE = (3, 200)
EDGE_SHAPES = [(1, 1), (1, 15), (2, 64)]
FWD_SHAPES = EDGE_SHAPES + ([(2, 5000), (1, 60000)] if ON_GPU else [])
BWD_SHAPES = EDGE_SHAPES + ([(2, 5000)] if ON_GPU else [])
# shape sweep: the standard UNI2 config (1536 -> 128 -> 128) and the 256-wide one
SWEEP_CONFIGS = ([(1536, [128], [0.0], 128, True, 1.0), (1536, [256], [0.0], 128, True, 1.0)]
                 if ON_GPU else [CONFIGS[1], CONFIGS[3]])
SWEEP_DTYPE = torch.float16 if ON_GPU else torch.float32
ALL_SHAPES = sorted(set(FWD_SHAPES + [SPEC_SHAPE]))


def check_forward(cfg, dtype, B, N, ragged):
    ref, fused, oracle = make_pair(cfg, dtype)
    ref.eval(); fused.eval()
    x, mask = make_bags(B, N, cfg[0], dtype, ragged)
    xo, mo = x.cpu().double(), (mask.cpu() if mask is not None else None)
    with torch.no_grad():                       # inference path: no activations stored
        zf, af = fused(x, mask, return_attention_weights=True)
        ze, ae = ref(x, mask, return_attention_weights=True)
        zo, ao = oracle(xo, mo, return_attention_weights=True)
    assert zf.shape == ze.shape and af.shape == ae.shape
    assert zf.dtype == ze.dtype and af.dtype == ae.dtype, (zf.dtype, ze.dtype, af.dtype, ae.dtype)
    assert_close_vs_oracle(zf, ze, zo, dtype)
    assert_close_vs_oracle(af, ae, ao, dtype)


def check_backward(cfg, dtype, B, N, ragged):
    ref, fused, oracle = make_pair(cfg, dtype)
    ref.train(); fused.train(); oracle.train()     # dropout p == 0 in CONFIGS -> deterministic
    x, mask = make_bags(B, N, cfg[0], dtype, ragged)
    xo, mo = x.cpu().double(), (mask.cpu() if mask is not None else None)
    g = torch.randn(B, cfg[3], generator=torch.Generator().manual_seed(3))
    for m, inp, msk in ((fused, x, mask), (ref, x, mask), (oracle, xo, mo)):
        inp = inp.clone().requires_grad_(True)
        z = m(inp, msk)
        (z * g.to(inp.device, inp.dtype)).sum().backward()
        m._x_grad, m._z = inp.grad, z.detach()
    assert fused._z.dtype == ref._z.dtype
    assert_close_vs_oracle(fused._z, ref._z, oracle._z, dtype)   # training-path forward
    for (n, pf), (_, pe), (_, po) in zip(fused.named_parameters(), ref.named_parameters(),
                                         oracle.named_parameters()):
        assert pf.grad is not None, n
        assert_close_vs_oracle(pf.grad, pe.grad, po.grad, dtype)
    assert_close_vs_oracle(fused._x_grad, ref._x_grad, oracle._x_grad, dtype)


# ---- every compiled specialization, one multi-tile shape ----
@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ragged", [False, True])
def test_forward_specializations(cfg, dtype, ragged):
    check_forward(cfg, dtype, *SPEC_SHAPE, ragged)


@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ragged", [False, True])
def test_backward_specializations(cfg, dtype, ragged):
    check_backward(cfg, dtype, *SPEC_SHAPE, ragged)


# ---- tile / split edge shapes, two configs ----
@pytest.mark.parametrize("cfg", SWEEP_CONFIGS)
@pytest.mark.parametrize("B,N", FWD_SHAPES)
@pytest.mark.parametrize("ragged", [False, True])
def test_forward_shapes(cfg, B, N, ragged):
    check_forward(cfg, SWEEP_DTYPE, B, N, ragged)


@pytest.mark.parametrize("cfg", SWEEP_CONFIGS)
@pytest.mark.parametrize("B,N", BWD_SHAPES)
@pytest.mark.parametrize("ragged", [False, True])
def test_backward_shapes(cfg, B, N, ragged):
    check_backward(cfg, SWEEP_DTYPE, B, N, ragged)


# ---- exhaustive cartesian grid (pytest --full) ----
@full
@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B,N", ALL_SHAPES)
@pytest.mark.parametrize("ragged", [False, True])
def test_forward_full(cfg, dtype, B, N, ragged):
    check_forward(cfg, dtype, B, N, ragged)


@full
@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B,N", sorted(set(BWD_SHAPES + [SPEC_SHAPE])))
@pytest.mark.parametrize("ragged", [False, True])
def test_backward_full(cfg, dtype, B, N, ragged):
    check_backward(cfg, dtype, B, N, ragged)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_configs_take_fused_path(cfg):
    """Guard against parity tests passing trivially because the module silently fell back to eager."""
    _, fused, _ = make_pair(cfg)
    x, _ = make_bags(1, 16, cfg[0])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fused._can_fuse(x)


@pytest.mark.skipif(not ON_GPU, reason="autotuning only runs on CUDA")
def test_autotune_picks_a_fitting_config_and_is_correct(monkeypatch):
    import flashabmil.kernels.pool as kp
    monkeypatch.setenv("FLASHABMIL_AUTOTUNE", "1")
    monkeypatch.setattr(_dispatch, "_CHOSEN", {})
    check_backward(SWEEP_CONFIGS[0], SWEEP_DTYPE, 2, 300, True)
    chosen = _dispatch.chosen_configs()
    assert {k[0] for k in chosen} == {"pool_fwd", "pool_bwd"} | ({"pool_dw"} if kp._split_enabled() else set())
    assert all(k[-1] is not None for k in chosen)          # keyed by shape bucket



@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["fwd", "bwd"])
def test_every_pool_candidate_config(kind, dtype, monkeypatch):
    """Hybrid: every gated-pool kernel config that fits must be correct (autotune may pick any)."""
    import flashabmil.hybrid as hy
    import flashabmil.kernels.pool as kp
    cfg = SWEEP_CONFIGS[1]                                  # hw = 256: the widest case
    es = 4 if dtype == torch.float32 else 2
    pool = kp._for_device(kp.POOL_FWD_CANDIDATES if kind == "fwd" else kp.POOL_BWD_CANDIDATES,
                          torch.device(DEVICE))
    HWP = 256 if ON_GPU else kp.pad_pow2(cfg[1][0] if cfg[1] else cfg[3])
    cands = _dispatch._filter_generic(pool, None, torch.device(DEVICE),
                               lambda c: kp.pool_smem_estimate(c, HWP, 128 if ON_GPU else 64, es, kind))
    assert cands
    name = "gated_pool_forward" if kind == "fwd" else "gated_pool_backward"
    orig = getattr(kp, name)
    from triton.runtime.errors import OutOfResources
    ran = 0
    for c in cands:      # hybrid imported the kernel entry points by name: patch them there
        monkeypatch.setattr(hy, name, lambda *a, _c=c, **k: orig(*a, **{**k, "config": _c}))
        try:
            (check_forward if kind == "fwd" else check_backward)(cfg, dtype, 3, 200, True)
        except OutOfResources:       # smem estimate is a lower bound; the dispatcher skips these too
            continue
        ran += 1
    assert ran > 0, "no pool config fits this GPU"


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_pool_dw_candidate_config(dtype, monkeypatch):
    """E11b: every dUc/dVc kernel config that fits must be correct (autotune may pick any)."""
    import flashabmil.hybrid as hy
    import flashabmil.kernels.pool as kp
    from triton.runtime.errors import OutOfResources
    monkeypatch.setenv("FLASHABMIL_POOL_DW", "split")       # opt-in path (default is the GEMM)
    orig = kp.gated_pool_backward
    ran = 0
    for c in kp._for_device(kp.POOL_DW_CANDIDATES, torch.device(DEVICE)):
        monkeypatch.setattr(hy, "gated_pool_backward", lambda *a, _c=c, **k: orig(*a, **{**k, "dw_config": _c}))
        try:
            check_backward(SWEEP_CONFIGS[1], dtype, 3, 200, True)
        except OutOfResources:
            continue
        ran += 1
    assert ran > 0, "no pool_dw config fits this GPU"


@pytest.mark.parametrize("relu,extra,inv_T,N,strided", [(True, False, 1.0, 333, False),
                                                       (False, True, 0.5, 333, True),
                                                       (True, True, 2.0, 20000, False)])   # multi-iteration chunks
@pytest.mark.parametrize("dtype", DTYPES)
def test_split_matches_gemm_path(dtype, relu, extra, inv_T, N, strided):
    """E11b: split backward (dh kernel + dw kernel) vs the DPUV + cuBLAS path, same inputs."""
    import flashabmil.kernels.pool as kp
    g = torch.Generator(device=DEVICE).manual_seed(0) if ON_GPU else torch.Generator().manual_seed(0)
    B, hw, d = 3, 96, 80                                      # non-pow2 widths: padding paths
    rnd = lambda *s: torch.randn(*s, generator=g, device=DEVICE)
    h = rnd(B, N, hw + 8)[..., :hw] if strided else rnd(B, N, hw)      # strided: stride_hn != hw
    h = h.relu().to(dtype)
    UcT, VcT = (rnd(hw, d) / hw ** 0.5).to(dtype), (rnd(hw, d) / hw ** 0.5).to(dtype)
    bU, bV, w = (0.1 * rnd(d)).to(dtype), (0.1 * rnd(d)).to(dtype), rnd(d).to(dtype)
    bw = torch.zeros(1, device=DEVICE, dtype=dtype)
    mask = torch.ones(B, N, dtype=torch.bool, device=DEVICE)
    mask[1, 200:] = False
    mask[2] = False                                           # empty bag
    _, p32, logits, lse = kp.gated_pool_forward(h, mask, UcT, bU, VcT, bV, w, bw, inv_T)
    gp = rnd(B, hw).to(dtype)
    ex = torch.where(torch.isfinite(logits), rnd(B, N), torch.zeros_like(logits)).contiguous() if extra else None
    kw = dict(ds_extra=ex, relu=relu)
    a = kp.gated_pool_backward(h, logits, lse, p32, gp, UcT, bU, VcT, bV, w, inv_T, split=True, **kw)
    b = kp.gated_pool_backward(h, logits, lse, p32, gp, UcT, bU, VcT, bV, w, inv_T, split=False, **kw)
    assert (a[4] is None) == (not relu)
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    for x, y in zip(a, b):
        x, y = x.float(), y.float()
        assert torch.isfinite(x).all()
        assert torch.allclose(x, y, rtol=tol, atol=tol * max(1.0, y.abs().max().item())), (x - y).abs().max()


def test_dw_fallback_and_empty(monkeypatch):
    """E11b: no dw config fits -> backward re-runs on the GEMM path (and remembers it); R = 0 is fine."""
    import flashabmil.kernels.pool as kp
    h = torch.randn(2, 100, 64, device=DEVICE).relu()
    UcT, VcT = torch.randn(64, 32, device=DEVICE) / 8, torch.randn(64, 32, device=DEVICE) / 8
    bU, bV, w, bw = torch.zeros(32, device=DEVICE), torch.zeros(32, device=DEVICE), torch.randn(32, device=DEVICE), \
        torch.zeros(1, device=DEVICE)
    _, p32, logits, lse = kp.gated_pool_forward(h, None, UcT, bU, VcT, bV, w, bw, 1.0)
    gp = torch.randn(2, 64, device=DEVICE)
    ref = kp.gated_pool_backward(h, logits, lse, p32, gp, UcT, bU, VcT, bV, w, 1.0, split=False)
    monkeypatch.setattr(kp, "POOL_DW_CANDIDATES", [])
    monkeypatch.setattr(kp, "_DW_UNAVAILABLE", set())
    out = kp.gated_pool_backward(h, logits, lse, p32, gp, UcT, bU, VcT, bV, w, 1.0, split=True)
    for x, y in zip(out[:4], ref[:4]):
        assert torch.allclose(x.float(), y.float(), rtol=1e-5, atol=1e-6)
    assert kp._DW_UNAVAILABLE
    g = kp.gated_pool_dw(h[:, :0], logits[:, :0], logits.new_zeros(0), UcT, bU, VcT, bV, w)
    assert all(float(t.abs().sum()) == 0 for t in g)
