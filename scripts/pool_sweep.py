#!/usr/bin/env python
"""Time the gated-pool fwd / bwd kernels over a wide config grid at one shape (E11).

Answers: is there a faster config than the autotune candidate list holds, and what does the
RELU constexpr (E10) cost per config. Also prints achieved DRAM bandwidth (bytes the kernel must
move / time) so the distance to the memory floor is visible.

  python scripts/pool_sweep.py --shape 1x262144 --dtype bfloat16
"""
import argparse
import itertools

import torch
import triton
from triton.runtime.errors import OutOfResources

from flashabmil.kernels import pool as kp


def bench(fn, reps=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(reps):
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="1x262144")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--hw", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--split", action="store_true",
                    help="E11b: sweep the dw kernel + split-mode bwd and compare with the GEMM path")
    ap.add_argument("--max-configs", type=int, default=None, help="smoke test: first n grid configs")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dt = getattr(torch, args.dtype)
    es = torch.finfo(dt).bits // 8
    B, N = (int(v) for v in args.shape.split("x"))
    hw, d = args.hw, args.d
    g = torch.Generator(device="cuda").manual_seed(0)
    h = torch.randn(B, N, hw, device="cuda", dtype=dt, generator=g).relu_()
    UcT = (torch.randn(hw, d, device="cuda", generator=g) / hw ** 0.5).to(dt)
    VcT = (torch.randn(hw, d, device="cuda", generator=g) / hw ** 0.5).to(dt)
    bU, bV, w = (torch.randn(d, device="cuda", generator=g).to(dt) * 0.1 for _ in range(3))
    bw = torch.zeros(1, device="cuda", dtype=dt)
    gpool = torch.randn(B, hw, device="cuda", dtype=dt, generator=g)
    _, pooled32, logits, lse = kp.gated_pool_forward(h, None, UcT, bU, VcT, bV, w, bw, 1.0)
    print(f"{args.shape} hw={hw} d={d} {args.dtype} on {torch.cuda.get_device_name()}  triton {triton.__version__}")
    fwd_bytes = B * N * hw * es                       # read h
    bwd_bytes = B * N * (2 * hw + 2 * d) * es         # read h, write dh, write dpuv
    grid = [dict(BLOCK_N=bn, BLOCK_D=bd, num_warps=nw, num_stages=st)
            for bn, bd, nw, st in itertools.product((32, 64, 128, 256), (16, 32, 64, 128), (4, 8), (1, 2, 3))]
    grid = grid[:args.max_configs]
    cand_f = {tuple(sorted(c.items())) for c in kp.POOL_FWD_CANDIDATES}
    cand_b = {tuple(sorted(c.items())) for c in kp.POOL_BWD_CANDIDATES}
    if args.split:
        return split_sweep(args, grid, h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w)
    for kind in ("fwd", "bwd", "bwd+relu"):
        rows = []
        for cfg in grid:
            if kind == "fwd":
                fn = lambda: kp.gated_pool_forward(h, None, UcT, bU, VcT, bV, w, bw, 1.0, config=cfg)
            else:
                fn = lambda: kp.gated_pool_backward(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, 1.0,
                                                    config=cfg, relu=kind == "bwd+relu")
            try:
                t = bench(fn)
            except (OutOfResources, RuntimeError) as e:
                if "out of resource" not in str(e).lower() and not isinstance(e, OutOfResources):
                    print(f"  {kind} {cfg}: {type(e).__name__} {str(e)[:80]}")
                continue
            rows.append((t, cfg))
        rows.sort(key=lambda r: r[0])
        nbytes = fwd_bytes if kind == "fwd" else bwd_bytes
        cands = cand_f if kind == "fwd" else cand_b
        best_c = next((r for r in rows if tuple(sorted(r[1].items())) in cands), None)
        print(f"\n== {kind}: {len(rows)} configs ran; floor-bytes {nbytes / 1e6:.0f} MB")
        for t, cfg in rows[:args.top]:
            mark = "*" if tuple(sorted(cfg.items())) in cands else " "
            print(f"  {mark} {t:7.3f} ms  {nbytes / t / 1e6:6.0f} GB/s  {cfg}")
        if best_c:
            print(f"  best in current candidate list: {best_c[0]:.3f} ms {best_c[1]}")
    print("\n(* = already in the autotune candidate list)")


def split_sweep(args, grid, h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w):
    """Best (split bwd kernel + dw kernel) vs best (bwd kernel + DPUV^T h GEMM), relu on."""
    def run(fn):
        try:
            return bench(fn)
        except (OutOfResources, RuntimeError) as e:
            if "out of resource" not in str(e).lower() and not isinstance(e, OutOfResources):
                print(f"  error {type(e).__name__} {str(e)[:80]}")
            return None
    bw_args = (h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, 1.0)
    dsc = torch.empty(h.shape[0] * h.shape[1], dtype=torch.float32, device="cuda")
    gemm = sorted((t, c) for c in grid
                  if (t := run(lambda: kp.gated_pool_backward(*bw_args, config=c, relu=True, split=False))))
    print(f"\n== gemm path (bwd kernel + cuBLAS DPUV^T h): best {gemm[0][0]:.3f} ms {gemm[0][1]}")
    # dsc for the dw kernel: one split run with the default configs fills it in the real code path;
    # values do not affect timing, so a realistic random fill is enough here.
    dsc.normal_()
    dw_grid = [dict(BLOCK_N=bn, BLOCK_D=bd, num_warps=nw, num_stages=st, OCC=occ)
               for bn, bd, nw, st, occ in itertools.product((32, 64, 128), (16, 32, 64), (4, 8), (1, 3), (1, 2, 4))]
    dws = sorted((t, c) for c in dw_grid[:args.max_configs]
                 if (t := run(lambda: kp.gated_pool_dw(h, logits, dsc, UcT, bU, VcT, bV, w, config=c))))
    print(f"== dw kernel: {len(dws)} configs ran")
    for t, c in dws[:args.top]:
        print(f"    {t:7.3f} ms  {c}")
    best_dw = dws[0][1]
    split = sorted((t - dws[0][0], c) for c in grid
                   if (t := run(lambda: kp.gated_pool_backward(*bw_args, config=c, relu=True, split=True,
                                                               dw_config=best_dw))))
    print(f"== split bwd kernel alone (total - best dw): best {split[0][0]:.3f} ms {split[0][1]}")
    tot = split[0][0] + dws[0][0]
    print(f"\nVERDICT split {tot:.3f} ms vs gemm {gemm[0][0]:.3f} ms -> "
          f"{'split wins' if tot < gemm[0][0] else 'gemm wins'} by {abs(tot - gemm[0][0]):.3f} ms")


if __name__ == "__main__":
    main()
