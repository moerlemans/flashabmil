#!/usr/bin/env python
"""Host overhead vs GPU time for one training step of the encoder (small bags are launch-bound).

For eager / flash / torch.compile, measures:
  wall ms  : synchronized wall-clock per fwd+bwd step
  gpu ms   : sum of CUDA kernel time per step (torch.profiler)
  kernels  : CUDA kernel launches per step
overhead = wall - gpu (time the GPU is idle waiting for Python/launches).

  python scripts/profile_overhead.py --shape 16x1000
"""
import argparse
import time

import torch
from torch.profiler import ProfilerActivity, profile

from flashabmil import ABMILEncoder, FlashABMILEncoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--F", type=int, default=1536)
    ap.add_argument("--hidden", type=int, nargs="*", default=[128])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dtype", default="auto", help="auto: bfloat16 on sm_80+, else float32")
    ap.add_argument("--shape", default="16x1000")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    if args.dtype == "auto":
        args.dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float32"
    torch.backends.cuda.matmul.allow_tf32 = True          # same matmul precision for every impl
    dtype = getattr(torch, args.dtype)
    B, N = (int(v) for v in args.shape.split("x"))
    hidden = args.hidden or None
    drop = [0.0] * len(hidden) if hidden else None
    torch.manual_seed(0)
    ref = ABMILEncoder(args.F, args.d, 1.0, hidden, drop).cuda().to(dtype).train()
    flash = FlashABMILEncoder(args.F, args.d, 1.0, hidden, drop).cuda().to(dtype).train()
    flash.load_state_dict(ref.state_dict())
    impls = {"eager": ref, "flash": flash}
    if not args.no_compile:
        impls["compile"] = torch.compile(ref, dynamic=True)
    x = torch.randn(B, N, args.F, device="cuda", dtype=dtype)
    g = torch.randn(B, args.d, device="cuda", dtype=dtype)

    print(f"{B}x{N} F={args.F} hidden={hidden} d={args.d} {args.dtype} on {torch.cuda.get_device_name()}")
    print(f"{'impl':>8} | {'wall ms':>8} {'gpu ms':>8} {'overhead':>8} | {'kernels':>7}")
    for name, m in impls.items():
        params = list(ref.parameters()) if name == "compile" else list(m.parameters())

        def step():
            for p in params:
                p.grad = None
            (m(x) * g).sum().backward()

        for _ in range(10):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1e3 / args.steps

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                step()
            torch.cuda.synchronize()
        evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        gpu = sum(e.device_time for e in evs) / 1e3 / 10
        print(f"{name:>8} | {wall:8.3f} {gpu:8.3f} {wall - gpu:8.3f} | {len(evs) / 10:7.0f}")


if __name__ == "__main__":
    main()
