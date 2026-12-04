#!/usr/bin/env python
"""Per-kernel GPU time breakdown of one training step (fwd+bwd), for eager / flash / torch.compile.

Answers "where does the time go" at one fixed setting, so optimisation targets the biggest piece.
Kernel names are grouped into readable buckets (GEMM, our Triton kernels, pointwise, reductions...).

  python scripts/breakdown.py --shape 1x262144 --dtype bfloat16
"""
import argparse
import collections
import os
import re

import torch
from torch.profiler import ProfilerActivity, profile

from flashabmil import ABMILEncoder, FlashABMILEncoder

BUCKETS = [
    ("triton: pool fwd", r"_gated_pool_fwd"), ("triton: merge", r"_merge_kernel"),
    ("triton: pool bwd", r"_gated_pool_bwd"), ("triton: pool dw", r"_gated_pool_dw"), ("triton: inductor", r"^triton_"),
    ("GEMM (cuBLAS)", r"gemm|sm80_xmma|ampere_|cutlass|Kernel2|gemv|dot_kernel"),
    ("reduce", r"reduce|Reduce"), ("elementwise", r"elementwise|vectorized|unrolled"),
    ("copy/fill", r"copy|fill|memset|Memcpy|Memset"), ("softmax", r"softmax"),
]


def bucket(name):
    for b, pat in BUCKETS:
        if re.search(pat, name):
            return b
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--F", type=int, default=1536)
    ap.add_argument("--hidden", type=int, nargs="*", default=[128])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--shape", default="1x262144")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--top", type=int, default=8, help="individual kernels to list per impl")
    ap.add_argument("--act", default="relu", choices=["relu", "gelu"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--ragged", action="store_true", help="padding mask, bag lengths ~ U[N/2, N]")
    ap.add_argument("--full-model", type=int, default=0, metavar="N_OUT",
                    help="wrap the encoder in the TCGA head (-> N_OUT genes) + MSE + AdamW + grad clip")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64
    dtype = getattr(torch, args.dtype)
    B, N = (int(v) for v in args.shape.split("x"))
    hidden = args.hidden or None
    drop = [args.dropout] * len(hidden) if hidden else None
    act = (lambda: torch.nn.GELU()) if args.act == "gelu" else (lambda: None)
    torch.manual_seed(0)
    ref = ABMILEncoder(args.F, args.d, 1.0, hidden, drop, embed_mlp_activation=act()).cuda().to(dtype).train()
    flash = FlashABMILEncoder(args.F, args.d, 1.0, hidden, drop, embed_mlp_activation=act()).cuda().to(dtype).train()
    flash.load_state_dict(ref.state_dict())
    comp_m = ABMILEncoder(args.F, args.d, 1.0, hidden, drop, embed_mlp_activation=act()).cuda().to(dtype).train()
    comp_m.load_state_dict(ref.state_dict())
    opts = {}
    if args.full_model:
        def wrap(enc):
            torch.manual_seed(1)
            head = torch.nn.Sequential(torch.nn.Linear(args.d, 128), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(128, 64), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(64, args.full_model)).cuda().to(dtype)
            class M(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.enc, self.head = enc, head
                def forward(self, x, mask=None):
                    return self.head(self.enc(x, mask))
            return M()
        ref, flash, comp_m = wrap(ref), wrap(flash), wrap(comp_m)
        opts = {id(m): torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (ref, flash, comp_m)}
    impls = {"eager": (ref, ref), "flash": (flash, flash), "flash-dw-split": (flash, flash),
             "compile": (torch.compile(comp_m, mode="max-autotune-no-cudagraphs"), comp_m)}
    x = torch.randn(B, N, args.F, device="cuda", dtype=dtype)
    mask = None
    if args.ragged:
        lens = torch.randint(N // 2, N + 1, (B,), generator=torch.Generator().manual_seed(0))
        mask = (torch.arange(N)[None] < lens[:, None]).cuda()
    g = torch.randn(B, args.full_model or args.d, device="cuda", dtype=dtype)
    print(f"{args.shape} F={args.F} hidden={hidden} d={args.d} {args.dtype} act={args.act} dropout={args.dropout} "
          f"ragged={args.ragged} on {torch.cuda.get_device_name()}")
    assert (flash.enc if args.full_model else flash)._can_fuse(x), "flash would fall back to eager"
    for name, (fn, owner) in impls.items():
        os.environ["FLASHABMIL_POOL_DW"] = "split" if name == "flash-dw-split" else "gemm"   # E11b A/B
        def step():
            for p in owner.parameters():
                p.grad = None
            out = fn(x, mask)
            if args.full_model:
                torch.nn.functional.mse_loss(out.float(), g.float()).backward()
                torch.nn.utils.clip_grad_norm_(owner.parameters(), 1.0)
                opts[id(owner)].step()
            else:
                (out * g).sum().backward()
        for _ in range(5):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.steps):
                step()
            torch.cuda.synchronize()
        evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        per_b, per_k = collections.Counter(), collections.Counter()
        for e in evs:
            per_b[bucket(e.name)] += e.device_time
            per_k[e.name[:90]] += e.device_time
        tot = sum(per_b.values()) / args.steps / 1e3
        print(f"\n== {name}: {tot:.3f} ms GPU per step, {len(evs) / args.steps:.0f} kernels")
        for b, t in per_b.most_common():
            print(f"   {b:20s} {t / args.steps / 1e3:8.3f} ms  {100 * t / sum(per_b.values()):5.1f}%")
        print("   top kernels:")
        for k, t in per_k.most_common(args.top):
            print(f"     {t / args.steps / 1e3:8.3f} ms  {k}")


if __name__ == "__main__":
    main()
