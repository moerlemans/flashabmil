"""Fused gated-attention pooling (the "tail" of the hybrid design), forward and backward.

Input h: (B, N, hw) embeddings (any producer; in the hybrid, PyTorch/cuBLAS computes them).
Gate weights given TRANSPOSED, UcT, VcT: (hw, d) contiguous (the layout every dot reads), biases
bU, bV: (d,), w: (d,), b_w: (1,), temperature T:
    s_i  = (w . (tanh(Uc h_i + bU) * sigmoid(Vc h_i + bV)) + b_w) / T     (-inf on padding)
    a    = softmax_N(s)        pooled = sum_i a_i h_i        (B, hw)
No padded copies: widths hw, d are runtime values, the kernels mask to the power-of-two tiles.

Forward: one program per (bag, split); online softmax over BLOCK_N tiles; one merge kernel combines
the split partials in fixed order. The gate is computed in BLOCK_D output-column slices so only
(hw x BLOCK_D) weight tiles are dot operands: the score is a reduction over d, so no slice ever has
to be concatenated; h stays in registers for pooling (no scratch memory, no barriers).

Backward (one program per tile, no atomics):
    ds_i  = a_i (h_i . dP - pooled . dP) + ds_extra_i        dsc = ds / T
    dpu   = dsc w sigma (1 - t^2)      dpv = dsc w t sigma (1 - sigma)       (per column slice)
    dh_i  = a_i dP + dpu_i Uc + dpv_i Vc     (Uc slice = trans of the UcT tile already loaded)
    DPUV  = [dpu | dpv]  (B*N, 2d) in h's dtype -> [dUc; dVc] = DPUV^T h by one cuBLAS GEMM
    dbU, dbV, dw, db_w: per-tile partials, reduced by one sum in fixed order.

Host work per call is kept to allocations + launches: at realistic sizes every extra tiny op costs
~10-50 us of CPU time, which used to dominate (122 launches per training step, see PERF_LOG).
"""
import os

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

from . import _dispatch
from ._dispatch import (_filter_generic, autotune_enabled, device_guard, dot_precision, no_gc_while_capturing,
                  run_with_fallback, shape_bucket)


@triton.jit
def _tanh(x, FAST: tl.constexpr):
    """FAST (docs/PERF_LOG.md #12, fp16/bf16 only): hardware tanh.approx.f32 (1 MUFU, abs err ~5e-4 << bf16 eps).
    Otherwise the exact 2*sigmoid(2x)-1 (exp + reciprocal = 2 MUFU)."""
    if FAST:
        return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=r,r", [x], dtype=tl.float32,
                                         is_pure=True, pack=1)
    else:
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _sigmoid(x, FAST: tl.constexpr):
    if FAST:
        return 0.5 * _tanh(0.5 * x, True) + 0.5
    else:
        return tl.sigmoid(x)


@triton.jit
def _gated_pool_fwd_kernel(
    Hp, MASK, UT, BU, VT, BV, WG, BW,
    LOGITS, M, LSUM, ACC,
    N, hw, d, chunk, n_split, inv_T, stride_hb, stride_hn,
    HWP: tl.constexpr, DP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_MASK: tl.constexpr, DOT_PREC: tl.constexpr, FAST_ACT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    k = tl.arange(0, HWP)
    c = tl.arange(0, BLOCK_D)
    kmask = k < hw
    lo = pid_s * chunk
    hi = tl.minimum(lo + chunk, N)
    bw = tl.load(BW).to(tl.float32)

    m_run = tl.zeros([], dtype=tl.float32) - float("inf")
    l_run = tl.zeros([], dtype=tl.float32)
    acc = tl.zeros([HWP], dtype=tl.float32)

    for start in range(lo, hi, BLOCK_N):
        rows = start + tl.arange(0, BLOCK_N)
        in_rng = rows < hi
        valid = in_rng
        if HAS_MASK:
            mv = tl.load(MASK + pid_b.to(tl.int64) * N + rows, mask=in_rng, other=0)
            valid = valid & (mv != 0)
        base = pid_b.to(tl.int64) * N + rows.to(tl.int64)
        hp = Hp + pid_b.to(tl.int64) * stride_hb + rows.to(tl.int64)[:, None] * stride_hn + k[None, :]
        h = tl.load(hp, mask=valid[:, None] & kmask[None, :], other=0.0)       # (BLOCK_N, HWP)

        sc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for j0 in range(0, DP, BLOCK_D):
            cols = j0 + c
            cm = cols < d
            wmask = kmask[:, None] & cm[None, :]
            ut = tl.load(UT + k[:, None] * d + cols[None, :], mask=wmask, other=0.0)   # (HWP, BLOCK_D)
            vt = tl.load(VT + k[:, None] * d + cols[None, :], mask=wmask, other=0.0)
            bu = tl.load(BU + cols, mask=cm, other=0.0).to(tl.float32)
            bv = tl.load(BV + cols, mask=cm, other=0.0).to(tl.float32)
            pu = tl.dot(h, ut, input_precision=DOT_PREC) + bu[None, :]
            pv = tl.dot(h, vt, input_precision=DOT_PREC) + bv[None, :]
            g = _tanh(pu, FAST_ACT) * _sigmoid(pv, FAST_ACT)
            wg = tl.load(WG + cols, mask=cm, other=0.0).to(tl.float32)
            sc += tl.sum(g * wg[None, :], axis=1)
        sc = (sc + bw) * inv_T
        sc = tl.where(valid, sc, float("-inf"))
        tl.store(LOGITS + base, sc, mask=in_rng)

        m_new = tl.maximum(m_run, tl.max(sc, axis=0))
        safe = m_new > float("-inf")
        alpha = tl.where(safe, tl.exp(m_run - m_new), 1.0)
        pr = tl.where(valid, tl.exp(sc - m_new), 0.0)
        l_run = l_run * alpha + tl.sum(pr, axis=0)
        acc = acc * alpha + tl.sum(pr[:, None] * h.to(tl.float32), axis=0)
        m_run = m_new

    o = pid_b * n_split + pid_s
    tl.store(M + o, m_run)
    tl.store(LSUM + o, l_run)
    tl.store(ACC + o.to(tl.int64) * HWP + k, acc)


@triton.jit
def _merge_kernel(M, LSUM, ACC, OUT, OUT32, LSE, n_split, hw,
                  HWP: tl.constexpr, BLOCK_S: tl.constexpr):
    """Fixed-order merge of one bag's split partials. Empty bag -> pooled 0, lse -inf."""
    b = tl.program_id(0)
    s = tl.arange(0, BLOCK_S)
    k = tl.arange(0, HWP)
    mp = tl.load(M + b * n_split + s, mask=s < n_split, other=float("-inf"))
    m = tl.max(mp, axis=0)
    ok = m > float("-inf")
    m_s = tl.where(ok, m, 0.0)
    acc = tl.zeros([HWP], dtype=tl.float32)
    l = tl.zeros([], dtype=tl.float32)
    for i in range(0, n_split):
        mi = tl.load(M + b * n_split + i)
        wi = tl.where(mi > float("-inf"), tl.exp(mi - m_s), 0.0)
        l += wi * tl.load(LSUM + b * n_split + i)
        acc += wi * tl.load(ACC + (b * n_split + i).to(tl.int64) * HWP + k)
    good = l > 0.0
    pooled = tl.where(good, acc / tl.where(good, l, 1.0), 0.0)
    tl.store(OUT32 + b * HWP + k, pooled)
    tl.store(OUT + b * hw + k, pooled.to(OUT.dtype.element_ty), mask=k < hw)
    tl.store(LSE + b, tl.where(good, m_s + tl.log(tl.where(good, l, 1.0)), float("-inf")))


@triton.jit
def _gated_pool_bwd_kernel(
    Hp, LOGITS, LSE, GPOOL, POOLED32, DS_EXTRA, UT, BU, VT, BV, WG,
    DH, DPUV, PARTS, DB1, DSC,
    N, hw, d, n_tiles, inv_T, stride_hb, stride_hn, part_stride,
    HWP: tl.constexpr, DP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_EXTRA: tl.constexpr, RELU: tl.constexpr, SPLIT: tl.constexpr, DOT_PREC: tl.constexpr,
    FAST_ACT: tl.constexpr,
):
    # SPLIT (low-memory backward, PERF_LOG #11b): only dh (+ db_w, db1) here; the per-row score gradient goes to DSC and
    # _gated_pool_dw_kernel recomputes the gate to form dUc/dVc/dbU/dbV/dw (no DPUV buffer).
    # RELU: h is a ReLU output; DH receives the gradient of the PRE-activation (dh * (h > 0)) and DB1
    # the per-tile column sums of it (= that Linear's bias gradient), replacing two PyTorch kernels.
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    k = tl.arange(0, HWP)
    c = tl.arange(0, BLOCK_D)
    kmask = k < hw
    rows = pid_t * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    base = pid_b.to(tl.int64) * N + rows.to(tl.int64)
    o = (pid_b * n_tiles + pid_t).to(tl.int64)

    sc = tl.load(LOGITS + base, mask=rmask, other=float("-inf"))
    lse = tl.load(LSE + pid_b)
    valid = sc > float("-inf")
    a = tl.where(valid, tl.exp(sc - lse), 0.0)
    hp = Hp + pid_b.to(tl.int64) * stride_hb + rows.to(tl.int64)[:, None] * stride_hn + k[None, :]
    h = tl.load(hp, mask=valid[:, None] & kmask[None, :], other=0.0)
    dpool = tl.load(GPOOL + pid_b * hw + k, mask=kmask, other=0.0).to(tl.float32)    # d loss / d pooled
    pdp = tl.sum(tl.load(POOLED32 + pid_b * HWP + k) * dpool, axis=0)
    ds = a * (tl.sum(h.to(tl.float32) * dpool[None, :], axis=1) - pdp)
    if HAS_EXTRA:
        ds += tl.load(DS_EXTRA + base, mask=rmask, other=0.0)
    dsc = tl.where(valid, ds * inv_T, 0.0)

    dh = a[:, None] * dpool[None, :]                                           # (BLOCK_N, HWP) fp32
    tl.store(PARTS + 3 * part_stride + o * DP, tl.sum(dsc, axis=0))            # db_w (column 0)
    if SPLIT:
        tl.store(DSC + base, dsc, mask=rmask)
    for j0 in range(0, DP, BLOCK_D):
        cols = j0 + c
        cm = cols < d
        wmask = kmask[:, None] & cm[None, :]
        ut = tl.load(UT + k[:, None] * d + cols[None, :], mask=wmask, other=0.0)       # (HWP, BLOCK_D)
        vt = tl.load(VT + k[:, None] * d + cols[None, :], mask=wmask, other=0.0)
        bu = tl.load(BU + cols, mask=cm, other=0.0).to(tl.float32)
        bv = tl.load(BV + cols, mask=cm, other=0.0).to(tl.float32)
        pu = tl.dot(h, ut, input_precision=DOT_PREC) + bu[None, :]
        pv = tl.dot(h, vt, input_precision=DOT_PREC) + bv[None, :]
        t = _tanh(pu, FAST_ACT)
        sg = _sigmoid(pv, FAST_ACT)
        wg = tl.load(WG + cols, mask=cm, other=0.0).to(tl.float32)
        dg = dsc[:, None] * wg[None, :]
        dpu = dg * sg * (1.0 - t * t)
        dpv = dg * t * sg * (1.0 - sg)
        dpu_c = dpu.to(h.dtype)
        dpv_c = dpv.to(h.dtype)
        dh += tl.dot(dpu_c, tl.trans(ut), input_precision=DOT_PREC)
        dh += tl.dot(dpv_c, tl.trans(vt), input_precision=DOT_PREC)
        if not SPLIT:
            pp = DPUV + base[:, None] * (2 * d) + cols[None, :]
            smask = rmask[:, None] & cm[None, :]
            tl.store(pp, dpu_c, mask=smask)
            tl.store(pp + d, dpv_c, mask=smask)
            tl.store(PARTS + o * DP + cols, tl.sum(dpu, axis=0))                   # dbU
            tl.store(PARTS + part_stride + o * DP + cols, tl.sum(dpv, axis=0))     # dbV
            tl.store(PARTS + 2 * part_stride + o * DP + cols, tl.sum(dsc[:, None] * (t * sg), axis=0))
    keep = valid[:, None]
    if RELU:
        keep = keep & (h > 0)
    dh = tl.where(keep, dh, 0.0)
    if RELU:
        tl.store(DB1 + o * HWP + k, tl.sum(dh, axis=0))
    tl.store(DH + base[:, None] * hw + k[None, :], dh.to(DH.dtype.element_ty),
             mask=rmask[:, None] & kmask[None, :])


@triton.jit
def _gated_pool_dw_kernel(
    Hp, LOGITS, DSC, UT, BU, VT, BV, WG, PG, PB,
    R, N, hw, d, rows_per_chunk, n_slices, stride_hb, stride_hn,
    HWP: tl.constexpr, DP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    DOT_PREC: tl.constexpr, FAST_ACT: tl.constexpr,
):
    """Low-memory backward (PERF_LOG #11b): dUcT/dVcT slice partials = h^T dpu / h^T dpv over a chunk of rows (flattened B*N),
    with the gate recomputed from h for this program's BLOCK_D column slice (weights loaded once).
    Program = (chunk, slice), slice fastest so a chunk's slice programs share h through L2.
    PG: (2, n_chunks, HWP, DP) fp32; PB: (3, n_chunks, DP) fp32 = dbU, dbV, dw partials."""
    pid = tl.program_id(0)
    sl = pid % n_slices
    ch = pid // n_slices
    k = tl.arange(0, HWP)
    kmask = k < hw
    cols = sl * BLOCK_D + tl.arange(0, BLOCK_D)
    cm = cols < d
    wmask = kmask[:, None] & cm[None, :]
    ut = tl.load(UT + k[:, None] * d + cols[None, :], mask=wmask, other=0.0)
    vt = tl.load(VT + k[:, None] * d + cols[None, :], mask=wmask, other=0.0)
    bu = tl.load(BU + cols, mask=cm, other=0.0).to(tl.float32)
    bv = tl.load(BV + cols, mask=cm, other=0.0).to(tl.float32)
    wg = tl.load(WG + cols, mask=cm, other=0.0).to(tl.float32)
    gu = tl.zeros([HWP, BLOCK_D], dtype=tl.float32)
    gv = tl.zeros([HWP, BLOCK_D], dtype=tl.float32)
    sbu = tl.zeros([BLOCK_D], dtype=tl.float32)
    sbv = tl.zeros([BLOCK_D], dtype=tl.float32)
    sw = tl.zeros([BLOCK_D], dtype=tl.float32)
    r0 = ch.to(tl.int64) * rows_per_chunk
    r_end = tl.minimum(r0 + rows_per_chunk, R)
    for start in range(r0, r_end, BLOCK_N):
        rows = start + tl.arange(0, BLOCK_N).to(tl.int64)
        rmask = rows < r_end
        sc = tl.load(LOGITS + rows, mask=rmask, other=float("-inf"))
        valid = sc > float("-inf")                       # padding rows: h never read (0 * garbage)
        bi = rows // N
        ni = rows - bi * N
        hp = Hp + bi[:, None] * stride_hb + ni[:, None] * stride_hn + k[None, :]
        h = tl.load(hp, mask=valid[:, None] & kmask[None, :], other=0.0)
        dsc = tl.load(DSC + rows, mask=valid, other=0.0)
        pu = tl.dot(h, ut, input_precision=DOT_PREC) + bu[None, :]
        pv = tl.dot(h, vt, input_precision=DOT_PREC) + bv[None, :]
        t = _tanh(pu, FAST_ACT)                           # same formulas as the bwd kernel
        sg = _sigmoid(pv, FAST_ACT)
        dg = dsc[:, None] * wg[None, :]
        dpu = dg * sg * (1.0 - t * t)
        dpv = dg * t * sg * (1.0 - sg)
        ht = tl.trans(h)
        gu += tl.dot(ht, dpu.to(h.dtype), input_precision=DOT_PREC)
        gv += tl.dot(ht, dpv.to(h.dtype), input_precision=DOT_PREC)
        sbu += tl.sum(dpu, axis=0)
        sbv += tl.sum(dpv, axis=0)
        sw += tl.sum(dsc[:, None] * (t * sg), axis=0)
    n_chunks = tl.num_programs(0) // n_slices
    gbase = ch.to(tl.int64) * HWP * DP + k[:, None] * DP + cols[None, :]
    tl.store(PG + gbase, gu)
    tl.store(PG + n_chunks.to(tl.int64) * HWP * DP + gbase, gv)
    pb = ch.to(tl.int64) * DP + cols
    tl.store(PB + pb, sbu)
    tl.store(PB + n_chunks.to(tl.int64) * DP + pb, sbv)
    tl.store(PB + 2 * n_chunks.to(tl.int64) * DP + pb, sw)


# --------------------------------------------------------------------------------------------
# num_stages: on sm_80+ Triton software-pipelines the weight-slice loads (cp.async, one buffer per
# stage); with hw=256 in fp32 the default 3 stages need ~146 KB smem on an A6000 (99 KB). The gate
# loop is short (d/BLOCK_D iterations), so 1 stage loses little. Turing has no cp.async: no effect.
_POOL_FWD_BASE = [
    dict(BLOCK_N=64, BLOCK_D=64, num_warps=4),
    dict(BLOCK_N=64, BLOCK_D=32, num_warps=4),
    dict(BLOCK_N=128, BLOCK_D=32, num_warps=8),
    dict(BLOCK_N=128, BLOCK_D=64, num_warps=8),
    dict(BLOCK_N=32, BLOCK_D=32, num_warps=4),
    dict(BLOCK_N=64, BLOCK_D=16, num_warps=4),
    dict(BLOCK_N=32, BLOCK_D=16, num_warps=4),
    dict(BLOCK_N=16, BLOCK_D=16, num_warps=2),
    # PERF_LOG #11a (A6000 sweep, 1x262144): best bf16 fwd 0.368 vs 0.415 ms; best fp32 fwd 0.749 vs 0.838 ms
    dict(BLOCK_N=128, BLOCK_D=32, num_warps=4),
    dict(BLOCK_N=128, BLOCK_D=16, num_warps=4),
    dict(BLOCK_N=128, BLOCK_D=16, num_warps=8),
]
_POOL_BWD_BASE = [
    dict(BLOCK_N=64, BLOCK_D=32, num_warps=4),
    dict(BLOCK_N=64, BLOCK_D=16, num_warps=4),
    dict(BLOCK_N=32, BLOCK_D=32, num_warps=4),
    dict(BLOCK_N=128, BLOCK_D=16, num_warps=8),
    dict(BLOCK_N=64, BLOCK_D=64, num_warps=8),
    dict(BLOCK_N=32, BLOCK_D=16, num_warps=4),
    dict(BLOCK_N=16, BLOCK_D=16, num_warps=2),
    # PERF_LOG #11a: fp32 bwd (+RELU) 1.61-1.69 vs 2.24 ms for the best config already listed
    dict(BLOCK_N=32, BLOCK_D=64, num_warps=8),
]
POOL_FWD_CANDIDATES = [dict(c, num_stages=s) for s in (3, 1) for c in _POOL_FWD_BASE]
POOL_BWD_CANDIDATES = [dict(c, num_stages=s) for s in (3, 1) for c in _POOL_BWD_BASE]


def _for_device(cands, device):
    """Below sm_80 there is no cp.async pipelining, so num_stages variants compile to the same thing."""
    if device.type == "cuda" and _dispatch._cuda_props(_dispatch._dev_index(device))[0] < 8:
        return [c for c in cands if c.get("num_stages", 3) == 3]
    return cands


def pool_smem_estimate(cfg, HWP, DP, es, kind):
    """LOWER BOUND on shared memory: dot operands alive at once. Measured on sm_75 (Triton 3.8) the
    real requirement is 1.0-1.8x this (layout/buffering depends on dtype and warps), so it is only a
    pre-filter for configs that certainly cannot fit; Triton's OutOfResources rejects the rest and the
    dispatcher moves on to the next candidate."""
    BN, BD = cfg["BLOCK_N"], min(cfg["BLOCK_D"], DP)
    fwd = BN * HWP + 2 * HWP * BD
    if kind == "fwd":
        return es * fwd
    # backward: (h @ UT_j, h @ VT_j) then (dpu_j @ UT_j^T, dpv_j @ VT_j^T); smem allocated by lifetime
    return es * max(fwd, 2 * BN * BD + 2 * BD * HWP)


def fast_act(h) -> bool:
    """PERF_LOG #12: hardware tanh.approx for fp16/bf16 on CUDA (sm_75+); FLASHABMIL_FAST_ACT=0 disables.
    fp32 always uses the exact formulas (parity with eager at fp32 tolerances)."""
    return (h.dtype in (torch.float16, torch.bfloat16) and h.device.type == "cuda"
            and os.environ.get("FLASHABMIL_FAST_ACT", "1") != "0")


def pad_pow2(n: int) -> int:
    return max(16, triton.next_power_of_2(n))


def _key(kind, dev, dtype, HWP, DP, flag, config, B, N, tune):
    return (kind, dev, dtype, HWP, DP, flag, dot_precision(dtype, dev),
            None if config is None else tuple(sorted(config.items())), shape_bucket(B, N) if tune else None)


@no_gc_while_capturing
def gated_pool_forward(h, mask, UcT, bU, VcT, bV, w, bw, inv_T, config=None):
    """h: (B, N, hw) last dim contiguous; UcT/VcT: (hw, d) contiguous; bU/bV/w: (d,) contiguous; bw (1,).
    Returns pooled (B, hw) in h.dtype, pooled32 (B, HWP) fp32, logits (B, N) fp32, lse (B,) fp32."""
    B, N, hw = h.shape
    d = UcT.shape[1]
    dev = h.device
    HWP, DP = pad_pow2(hw), pad_pow2(d)
    logits = torch.empty(B, N, dtype=torch.float32, device=dev)
    if mask is None:
        mask_arg = logits
    elif mask.dtype == torch.bool and mask.is_contiguous():
        mask_arg = mask.view(torch.uint8)                # zero-copy reinterpretation
    else:
        mask_arg = mask.to(torch.uint8).contiguous()
    prec = dot_precision(h.dtype, dev)

    def launch(cfg):
        BLOCK_N = cfg["BLOCK_N"]
        n_tiles = triton.cdiv(N, BLOCK_N)
        n_split = max(1, min(n_tiles, triton.cdiv(4 * _dispatch._num_sms(dev), B)))   # module ref: tests patch it
        chunk = triton.cdiv(n_tiles, n_split) * BLOCK_N
        n_split = triton.cdiv(N, chunk)
        Mp = torch.empty(B, n_split, dtype=torch.float32, device=dev)
        Lp = torch.empty(B, n_split, dtype=torch.float32, device=dev)
        Ap = torch.empty(B, n_split, HWP, dtype=torch.float32, device=dev)
        _gated_pool_fwd_kernel[(B, n_split)](
            h, mask_arg, UcT, bU, VcT, bV, w, bw,
            logits, Mp, Lp, Ap, N, hw, d, chunk, n_split, inv_T, h.stride(0), h.stride(1),
            HWP=HWP, DP=DP, BLOCK_N=BLOCK_N, BLOCK_D=min(cfg["BLOCK_D"], DP),
            HAS_MASK=mask is not None, DOT_PREC=prec, FAST_ACT=fast_act(h), num_warps=cfg["num_warps"],
            num_stages=cfg.get("num_stages", 3))
        return Mp, Lp, Ap

    tune = config is None and autotune_enabled(dev)
    key = _key("pool_fwd", dev, h.dtype, HWP, DP, mask is not None, config, B, N, tune)
    es = 4 if h.dtype == torch.float32 else 2
    cands = lambda: _filter_generic(_for_device(POOL_FWD_CANDIDATES, dev), config, dev,
                                    lambda c: pool_smem_estimate(c, HWP, DP, es, "fwd"))
    with device_guard(dev):
        Mp, Lp, Ap = run_with_fallback(key, cands, launch, autotune=tune)
        n_split = Mp.shape[1]
        pooled = torch.empty(B, hw, dtype=h.dtype, device=dev)
        pooled32 = torch.empty(B, HWP, dtype=torch.float32, device=dev)
        lse = torch.empty(B, dtype=torch.float32, device=dev)
        _merge_kernel[(B,)](Mp, Lp, Ap, pooled, pooled32, lse, n_split, hw,
                            HWP=HWP, BLOCK_S=max(2, triton.next_power_of_2(n_split)), num_warps=4)
    return pooled, pooled32, logits, lse


_DW_UNAVAILABLE = set()          # dw keys for which no config fits: go straight to the GEMM path


def _split_enabled() -> bool:
    """FLASHABMIL_POOL_DW=split opts into the low-memory backward (dh kernel + dw kernel). Default gemm: on the A6000
    the dw kernel (0.59 ms bf16) lost to DPUV + cuBLAS GEMM (0.29 ms) + the bigger bwd kernel."""
    return os.environ.get("FLASHABMIL_POOL_DW", "gemm") == "split"


@no_gc_while_capturing
def gated_pool_backward(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, inv_T,
                        ds_extra=None, config=None, relu=False, dw_config=None, split=None):
    """Returns dh (B, N, hw) in h.dtype; dUcT, dVcT (hw, d) fp32; sums (4, DP) fp32 with rows
    dbU, dbV, dw, [db_w, 0, ...]; db1 (hw,) fp32 or None.
    relu=True: h is a ReLU output; dh is then the pre-activation gradient and db1 its column sum.
    split (default off, see _split_enabled): dh kernel + _gated_pool_dw_kernel; off: DPUV + cuBLAS GEMM."""
    B, N, hw = h.shape
    d = UcT.shape[1]
    dev = h.device
    split = _split_enabled() if split is None else split
    dw_key = (dev, h.dtype, hw, d)
    if split and dw_config is None and dw_key in _DW_UNAVAILABLE:
        split = False
    HWP, DP = pad_pow2(hw), pad_pow2(d)
    gpool = gpool.contiguous()
    dh = torch.empty(B, N, hw, dtype=h.dtype, device=dev)
    dpuv = dh if split else torch.empty(B * N, 2 * d, dtype=h.dtype, device=dev)
    dsc = torch.empty(B * N, dtype=torch.float32, device=dev) if split else logits
    prec = dot_precision(h.dtype, dev)

    def launch(cfg):
        BLOCK_N = cfg["BLOCK_N"]
        n_tiles = triton.cdiv(N, BLOCK_N)
        if n_tiles > 65535:                          # CUDA grid-y limit: skip like a resource miss
            raise OutOfResources(n_tiles, 65535, "grid y (tiles per bag)")
        parts = torch.zeros(4, B * n_tiles, DP, dtype=torch.float32, device=dev)
        db1p = torch.empty(B * n_tiles, HWP, dtype=torch.float32, device=dev) if relu else parts
        _gated_pool_bwd_kernel[(B, n_tiles)](
            h, logits, lse, gpool, pooled32, ds_extra if ds_extra is not None else logits,
            UcT, bU, VcT, bV, w, dh, dpuv, parts, db1p, dsc,
            N, hw, d, n_tiles, inv_T, h.stride(0), h.stride(1), B * n_tiles * DP,
            HWP=HWP, DP=DP, BLOCK_N=BLOCK_N, BLOCK_D=min(cfg["BLOCK_D"], DP),
            HAS_EXTRA=ds_extra is not None, RELU=relu, SPLIT=split, DOT_PREC=prec, FAST_ACT=fast_act(h),
            num_warps=cfg["num_warps"], num_stages=cfg.get("num_stages", 3))
        return parts, db1p

    tune = config is None and autotune_enabled(dev)
    key = _key("pool_bwd", dev, h.dtype, HWP, DP, (ds_extra is not None, relu, split), config, B, N, tune)
    es = 4 if h.dtype == torch.float32 else 2
    cands = lambda: _filter_generic(_for_device(POOL_BWD_CANDIDATES, dev), config, dev,
                                    lambda c: pool_smem_estimate(c, HWP, DP, es, "bwd"))
    with device_guard(dev):
        parts, db1p = run_with_fallback(key, cands, launch, autotune=tune)
        sums = parts.sum(1)
        db1 = db1p.sum(0)[:hw] if relu else None
        if not split:
            G = (dpuv.t() @ h.reshape(B * N, hw)).float()   # (2d, hw) = [dUc; dVc], one cuBLAS GEMM
            return dh, G[:d].t(), G[d:].t(), sums, db1
        try:
            dUcT, dVcT, sb = gated_pool_dw(h, logits, dsc, UcT, bU, VcT, bV, w, config=dw_config)
        except (OutOfResources, RuntimeError) as e:   # no dw config fits this GPU: redo the old way
            msg = str(e)
            if dw_config is not None or ("out of resource" not in msg.lower() and "no kernel config" not in msg):
                raise
            _DW_UNAVAILABLE.add(dw_key)
            return gated_pool_backward(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, inv_T,
                                       ds_extra=ds_extra, config=config, relu=relu, split=False)
        sums[:3] = sb
    return dh, dUcT, dVcT, sums, db1


_POOL_DW_BASE = [
    dict(BLOCK_N=64, BLOCK_D=32, num_warps=8, OCC=2),
    dict(BLOCK_N=64, BLOCK_D=32, num_warps=4, OCC=2),
    dict(BLOCK_N=32, BLOCK_D=32, num_warps=4, OCC=4),
    dict(BLOCK_N=64, BLOCK_D=64, num_warps=8, OCC=2),
    dict(BLOCK_N=128, BLOCK_D=32, num_warps=8, OCC=2),
    dict(BLOCK_N=64, BLOCK_D=16, num_warps=4, OCC=4),
    dict(BLOCK_N=32, BLOCK_D=16, num_warps=4, OCC=4),
    dict(BLOCK_N=16, BLOCK_D=16, num_warps=2, OCC=8),     # hw=256 fp32 on 64 KB-smem GPUs
]
POOL_DW_CANDIDATES = [dict(c, num_stages=s) for s in (3, 1) for c in _POOL_DW_BASE]


def pool_dw_smem_estimate(cfg, HWP, DP, es):
    """Lower bound: h tile + both weight slices + dpu/dpv operands (see pool_smem_estimate)."""
    BN, BD = cfg["BLOCK_N"], min(cfg["BLOCK_D"], DP)
    return es * (BN * HWP + 2 * HWP * BD + 2 * BN * BD)


def gated_pool_dw(h, logits, dsc, UcT, bU, VcT, bV, w, config=None):
    """dUcT, dVcT (hw, d) fp32 and (3, DP) fp32 = dbU, dbV, dw, from the per-row score gradient dsc."""
    B, N, hw = h.shape
    d = UcT.shape[1]
    dev = h.device
    HWP, DP = pad_pow2(hw), pad_pow2(d)
    R = B * N
    if R == 0:
        z = torch.zeros(hw, d, dtype=torch.float32, device=dev)
        return z, z.clone(), torch.zeros(3, DP, dtype=torch.float32, device=dev)
    prec = dot_precision(h.dtype, dev)

    def launch(cfg):
        BLOCK_N, BLOCK_D = cfg["BLOCK_N"], min(cfg["BLOCK_D"], DP)
        S = DP // BLOCK_D
        n_chunks = max(1, min(triton.cdiv(R, BLOCK_N), cfg["OCC"] * _dispatch._num_sms(dev) // S))
        rows_per_chunk = triton.cdiv(triton.cdiv(R, n_chunks), BLOCK_N) * BLOCK_N
        n_chunks = triton.cdiv(R, rows_per_chunk)
        pg = torch.empty(2, n_chunks, HWP, DP, dtype=torch.float32, device=dev)
        pb = torch.empty(3, n_chunks, DP, dtype=torch.float32, device=dev)
        _gated_pool_dw_kernel[(n_chunks * S,)](
            h, logits, dsc, UcT, bU, VcT, bV, w, pg, pb,
            R, N, hw, d, rows_per_chunk, S, h.stride(0), h.stride(1),
            HWP=HWP, DP=DP, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, DOT_PREC=prec, FAST_ACT=fast_act(h),
            num_warps=cfg["num_warps"], num_stages=cfg.get("num_stages", 3))
        return pg, pb

    tune = config is None and autotune_enabled(dev)
    key = _key("pool_dw", dev, h.dtype, HWP, DP, None, config, B, N, tune)
    es = 4 if h.dtype == torch.float32 else 2
    cands = lambda: _filter_generic(_for_device(POOL_DW_CANDIDATES, dev), config, dev,
                                    lambda c: pool_dw_smem_estimate(c, HWP, DP, es))
    with device_guard(dev):
        pg, pb = run_with_fallback(key, cands, launch, autotune=tune)
        g = pg.sum(1)                                   # fixed-order reduction: deterministic
    return g[0, :hw, :d], g[1, :hw, :d], pb.sum(1)
