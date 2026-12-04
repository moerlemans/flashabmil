#!/usr/bin/env python
"""Static check of the compiled flashabmil pool kernels: registers, spills, shared memory and SASS mix.

Runs one small forward+backward per dtype to populate Triton's kernel cache, then
disassembles each cubin with Triton's bundled cuobjdump and counts what matters:
  HMMA            tensor-core MMA (expected for fp16/bf16, and fp32 with TF32 on sm_80+)
  FFMA / HFMA2    plain FMAs (fp32 dot without TF32 lands here)
  LDG.E.128 / .64 / scalar LDG   vectorized vs scalar global loads (coalescing proxy)
  LDL / STL       local memory = register spills
  BAR             block barriers
Flags anything suspicious. Run after every kernel change, before timing anything.

  python scripts/inspect_kernels.py                       # dtypes available on this GPU
  python scripts/inspect_kernels.py --dtypes float32
"""
import argparse
import os
import re
import subprocess
import tempfile
from collections import Counter

import torch
import triton
from triton.runtime.errors import OutOfResources

from flashabmil import FlashABMILEncoder
from flashabmil.kernels import _dispatch as kd
from flashabmil.kernels import pool as kp

CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
KERNELS = {"pool_fwd": kp._gated_pool_fwd_kernel, "pool_bwd": kp._gated_pool_bwd_kernel,
           "pool_dw": kp._gated_pool_dw_kernel}


def sass_counts(cubin: bytes) -> Counter:
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin); f.flush()
        sass = subprocess.check_output([CUOBJDUMP, "-sass", f.name], text=True)
    c = Counter()
    for line in sass.splitlines():
        m = re.search(r"/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)", line)
        if not m:
            continue
        op = m.group(1)
        base = op.split(".")[0]
        c[base] += 1
        if base == "LDG":
            width = "128" if ".128" in op else "64" if ".64" in op else "32-"
            c[f"LDG.{width}"] += 1
            if ".CONSTANT" in op:
                c["LDG.CONSTANT"] += 1
    return c


def report(dtype):
    rows = []
    for name, fn in KERNELS.items():
        for dev, caches in fn.device_caches.items():
            for key, k in caches[0].items():
                md = k.metadata
                try:
                    k._init_handles()
                except OutOfResources:           # compiled, then rejected by the dispatcher
                    rows.append((name, md.num_warps, md.num_stages, "-", "-", md.shared // 1024,
                                 *["-"] * 7, "rejected: smem > device limit (dispatcher skipped it)"))
                    continue
                c = sass_counts(k.asm["cubin"])
                flags = []
                if k.n_spills:
                    flags.append(f"SPILLS({k.n_spills})")
                if c["LDL"] or c["STL"]:
                    flags.append(f"local-mem LDL={c['LDL']} STL={c['STL']}")
                lowp = dtype in (torch.float16, torch.bfloat16)
                if lowp and not c["HMMA"]:
                    flags.append("no HMMA for fp16/bf16")
                if c["LDG"] and c["LDG.32-"] > 0.5 * c["LDG"]:
                    flags.append("mostly scalar loads")
                rows.append((name, md.num_warps, md.num_stages, k.n_regs, k.n_spills, md.shared // 1024,
                             c["HMMA"], c["FFMA"] + c["HFMA2"], c["LDG.128"], c["LDG.64"], c["LDG.32-"],
                             c["LDL"] + c["STL"], c["BAR"], "; ".join(flags) or "ok"))
    hdr = ("kernel", "warps", "stages", "regs", "spills", "smemKB", "HMMA", "FMA", "LDG128", "LDG64",
           "LDG<=32", "LDL/STL", "BAR", "flags")
    print(" | ".join(f"{h:>8}" for h in hdr))
    for r in rows:
        print(" | ".join(f"{str(v):>8}" for v in r))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtypes", default=None, help="comma list; default: float32 + bf16 (sm_80+) or fp16")
    ap.add_argument("--F", type=int, default=1536)
    ap.add_argument("--hidden", type=int, nargs="*", default=[128])
    ap.add_argument("--d", type=int, default=128)
    args = ap.parse_args()
    sm80 = torch.cuda.get_device_capability()[0] >= 8
    dtypes = args.dtypes.split(",") if args.dtypes else ["float32", "bfloat16" if sm80 else "float16"]
    os.environ["FLASHABMIL_AUTOTUNE"] = "0"
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"{torch.cuda.get_device_name()}  torch {torch.__version__}  triton {triton.__version__}")
    for dt in dtypes:
        dtype = getattr(torch, dt)
        for fn in KERNELS.values():
            for c in fn.device_caches.values():
                c[0].clear()
        kd._CHOSEN.clear()
        enc = FlashABMILEncoder(args.F, args.d, 1.0, args.hidden or None,
                                [0.0] * len(args.hidden) if args.hidden else None).cuda().to(dtype).train()
        x = torch.randn(2, 500, args.F, device="cuda", dtype=dtype)
        mask = torch.ones(2, 500, dtype=torch.bool, device="cuda")
        try:
            enc(x, mask).float().sum().backward()
            with torch.no_grad():
                enc(x, mask)
        except (RuntimeError, AssertionError) as e:
            print(f"\n== {dt}: not runnable here ({str(e)[:80]})")
            continue
        print(f"\n== {dt}, chosen: {list(kd.chosen_configs().values())}")
        report(dtype)


if __name__ == "__main__":
    main()
