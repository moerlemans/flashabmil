#!/usr/bin/env python
"""Benchmark flashabmil vs eager PyTorch vs torch.compile across input shapes, with and without mask.

One model config per run; the sweep is over input shapes (B x N) and mask modes.
  * timing  : fwd (no_grad) and fwd+bwd, median + IQR over --repeats, seed 0
  * memory  : peak extra allocation for fwd and fwd+bwd
  * numerics: per seed (fresh weights + inputs), max-rel error vs an fp64 oracle for z,
              attention weights and all parameter grads; mean / max over seeds
Results: one JSON line per (shape, mask, impl) in --out, plus an environment header line.

  python scripts/benchmark.py
  python scripts/benchmark.py --shapes 1x20000,8x20000 --masks none,ragged --seeds 5
  python scripts/benchmark.py --F 1024 --hidden 256 128 --d 128 --dtype float16

Defaults follow the TCGA-BRCA / UNI2 setup: F=1536, hidden=[128], d=128; 16x1000 is the training
batch (1000 sampled tiles per slide), 1x40000 a whole slide.
"""
import argparse
import copy
import json
import os
import platform
import subprocess
import time
import warnings

import torch

from flashabmil import ABMILEncoder, FlashABMILEncoder

DEFAULT_SHAPES = "32x1000,64x1000,128x1000,256x1000,16x10000,1x100000,1x200000"   # 32k-256k rows: GPU-bound loads


def env_info():
    info = {"python": platform.python_version(), "torch": torch.__version__}
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception:
        pass
    p = torch.cuda.get_device_properties(0)
    info.update(gpu=p.name, compute_capability=f"{p.major}.{p.minor}", sms=p.multi_processor_count,
                vram_gb=round(p.total_memory / 2**30, 1), cuda=torch.version.cuda)
    for key, cmd in [("driver", ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                     ("commit", ["git", "rev-parse", "--short", "HEAD"]),
                     ("dirty", ["git", "status", "--porcelain"])]:
        try:
            out = subprocess.check_output(cmd, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).strip()
            info[key] = bool(out) if key == "dirty" else out.splitlines()[0]
        except Exception:
            pass
    return info


def parse_shapes(s):
    return [tuple(int(v) for v in t.lower().split("x")) for t in s.split(",") if t]


def make_inputs(B, N, F, mask_mode, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    gc = torch.Generator(device="cuda").manual_seed(seed)   # generate on the GPU: 4M x 1536 would need
    x = torch.randn(B, N, F, generator=gc, device="cuda", dtype=dtype)   # 25 GB of host RAM otherwise
    if mask_mode == "none":
        mask = None
    elif mask_mode == "full":                       # mask passed but all valid: pure mask overhead
        mask = torch.ones(B, N, dtype=torch.bool, device="cuda")
    elif mask_mode == "ragged":                     # padded batch, bag lengths ~ U[N/2, N]
        lens = torch.randint(N // 2, N + 1, (B,), generator=g)
        lens[0] = N
        mask = (torch.arange(N)[None] < lens[:, None]).cuda()
    else:
        raise ValueError(mask_mode)
    grad_out = torch.randn(B, 1, generator=g).cuda()  # broadcast over d below
    return x, mask, grad_out


def build_models(args, seed, dtype):
    hidden = args.hidden or None
    drop = [0.0] * len(hidden) if hidden else None   # dropout off: deterministic comparison
    torch.manual_seed(seed)
    ref = ABMILEncoder(args.F, args.d, 1.0, hidden, drop).cuda().to(dtype).train()
    flash = FlashABMILEncoder(args.F, args.d, 1.0, hidden, drop).cuda().to(dtype).train()
    flash.load_state_dict(ref.state_dict())
    impls = {"eager": (ref, ref), "flash": (flash, flash)}
    if not args.no_compile:
        for mode in args.compile_modes.split(","):
            # separate module copy per mode so compiled graphs/caches don't interfere
            m = copy.deepcopy(ref)
            impls[f"compile:{mode}"] = (torch.compile(m, dynamic=args.compile_dynamic, mode=mode), m)
    for mode in filter(None, args.flash_compile_modes.split(",")):
        # flash inside torch.compile (custom ops): the model a user would actually compile
        m = copy.deepcopy(flash)
        impls[f"flash+compile:{mode}"] = (torch.compile(m, dynamic=args.compile_dynamic, mode=mode), m)
    return ref, impls


def timeit_interleaved(fns, repeats, warmup):
    """Time several implementations round-robin (one call each per round) so clock/thermal drift
    hits all of them equally. Returns {name: {p25, median, p75}} in ms."""
    for fn in fns.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    ts = {k: [] for k in fns}
    for _ in range(repeats):
        for k, fn in fns.items():
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record()
            torch.cuda.synchronize()
            ts[k].append(s.elapsed_time(e))
    out = {}
    for k, v in ts.items():
        t = torch.tensor(v)
        out[k] = {"p25": t.quantile(0.25).item(), "median": t.median().item(), "p75": t.quantile(0.75).item()}
    return out


def timeit(fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    t = torch.tensor(ts)
    return {"p25": t.quantile(0.25).item(), "median": t.median().item(), "p75": t.quantile(0.75).item()}


def peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def rel_err(a, b):
    a, b = a.detach().double(), b.detach().double()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def numerics_one_seed(args, seed, dtype, B, N, mask_mode):
    ref, impls = build_models(args, seed, dtype)
    x, mask, go = make_inputs(B, N, args.F, mask_mode, dtype, seed)
    oracle = copy.deepcopy(ref).double()
    zo, ao = oracle(x.double(), mask, return_attention_weights=True)
    (zo * go.double()).sum().backward()
    gro = [p.grad for p in oracle.parameters()]
    out = {}
    for name, (fn, owner) in impls.items():
        owner.zero_grad(set_to_none=True)
        try:
            z, a = fn(x, mask, return_attention_weights=True)
            (z.float() * go).sum().backward()
        except Exception as e:                 # one broken impl must not cost the others
            out[name] = {"error": repr(e)[:300]}
            torch.cuda.empty_cache()
            continue
        out[name] = {
            "err_z": rel_err(z, zo),
            "err_attn": rel_err(a, ao),
            # all grads as one vector: per-tensor relative error is meaningless for grads that are
            # analytically ~0 (e.g. the bias of w, by softmax shift invariance)
            "err_grad": rel_err(torch.cat([p.grad.flatten().double() for p in owner.parameters()]),
                                torch.cat([q.flatten() for q in gro])),
        }
    del oracle, x
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--F", type=int, default=1536)
    ap.add_argument("--hidden", type=int, nargs="*", default=[128])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
                    help="auto: bfloat16 on sm_80+, else float32 (use float16 on Turing with tensor cores)")
    ap.add_argument("--shapes", default=DEFAULT_SHAPES, help="comma list of BxN")
    ap.add_argument("--suite", default=None, choices=["scaling"],
                    help="scaling: one bag 16k..4M tiles + 64..2048 bags x 1000; OOM recorded per impl; "
                         "no mask, eager/flash/compile only, fp64 numerics capped at 256k rows")
    ap.add_argument("--masks", default="none,ragged", help="subset of none,full,ragged (ragged skipped for B=1)")
    ap.add_argument("--seeds", type=int, default=3, help="seeds for numerics (timing uses seed 0)")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--oracle-max-rows", type=int, default=400_000, help="skip fp64 oracle above B*N")
    ap.add_argument("--compile-modes", default="default,max-autotune-no-cudagraphs,reduce-overhead",
                    help="comma list of torch.compile modes, each a separate baseline; speedups are vs the best")
    ap.add_argument("--flash-compile-modes", default="",
                    help="also time flash wrapped in torch.compile with these modes (e.g. reduce-overhead)")
    ap.add_argument("--compile-dynamic", action="store_true",
                    help="torch.compile(dynamic=True); default static shapes (the strongest baseline)")
    ap.add_argument("--no-tf32", action="store_true",
                    help="fp32: disable TF32 for every implementation (default: TF32 on for all, a fair fight)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", default=None, help="JSONL path (default bench/<gpu>-<time>.jsonl)")
    args = ap.parse_args()
    if args.suite == "scaling":
        args.shapes = ",".join([f"1x{2 ** k}" for k in range(14, 23)] +
                               [f"{b}x1000" for b in (64, 128, 256, 512, 1024, 2048)])
        args.masks = "none"
        args.compile_modes = "default,max-autotune-no-cudagraphs"
        args.oracle_max_rows = min(args.oracle_max_rows, 262_144)
        args.repeats = min(args.repeats, 20)
    assert torch.cuda.is_available(), "benchmark needs a CUDA GPU"

    if args.dtype == "auto":
        args.dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float32"
    dtype = getattr(torch, args.dtype)
    # every compiled baseline shares reference.forward's code object; without a high limit dynamo
    # silently falls back to eager after 8 recompiles (grad-mode switches, seeds, modes)
    torch._dynamo.config.recompile_limit = 256
    torch._dynamo.config.accumulated_recompile_limit = 4096
    torch._dynamo.config.fail_on_recompile_limit_hit = True   # never time eager under a compile label
    torch.backends.cuda.matmul.allow_tf32 = not args.no_tf32   # flash follows the same switch
    torch.backends.cudnn.allow_tf32 = not args.no_tf32
    env = env_info()
    out = args.out or os.path.join(
        "bench", f"{env['gpu'].replace(' ', '_')}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    model = {"F": args.F, "hidden": args.hidden, "d": args.d, "dtype": args.dtype}
    fh = open(out, "w")
    fh.write(json.dumps({"type": "env", **env, "model": model, "args": vars(args)}) + "\n")
    print(json.dumps(env), "\n", json.dumps(model))

    hdr = f"{'B':>3} {'N':>7} {'mask':>6} | {'impl':>34} | {'fwd ms':>8} {'f+b ms':>8} | " \
          f"{'mem f+b MiB':>11} | {'err z':>8} {'err grad':>8} | {'vs eager':>8} {'vs comp':>8}"
    print(hdr); print("-" * len(hdr))

    for B, N in parse_shapes(args.shapes):
        for mask_mode in args.masks.split(","):
            if mask_mode == "ragged" and B == 1:
                continue
            rows = {}
            torch._dynamo.reset()                   # fresh compile caches per row
            try:
                # ---- numerics over seeds ----
                num = {}
                if B * N <= args.oracle_max_rows:
                    per_seed = [numerics_one_seed(args, s, dtype, B, N, mask_mode) for s in range(args.seeds)]
                    for name in per_seed[0]:
                        errs = [r[name]["error"] for r in per_seed if "error" in r[name]]
                        if errs:
                            num[name] = {"error": errs[0]}
                            continue
                        num[name] = {k: {"mean": sum(r[name][k] for r in per_seed) / len(per_seed),
                                         "max": max(r[name][k] for r in per_seed)}
                                     for k in per_seed[0][name]}
                # ---- timing + memory, seed 0 ----
                ref, impls = build_models(args, 0, dtype)
                x, mask, go = make_inputs(B, N, args.F, mask_mode, dtype, 0)
                with warnings.catch_warnings():      # a silent eager fallback must not be timed as flash
                    warnings.simplefilter("error")
                    assert impls["flash"][0]._can_fuse(x), "flash would fall back to eager here"
                fwds, fwdbwds = {}, {}
                for name, (fn, owner) in impls.items():
                    def fwd(fn=fn):
                        with torch.no_grad():
                            fn(x, mask)

                    def fwdbwd(fn=fn, owner=owner):
                        owner.zero_grad(set_to_none=True)
                        (fn(x, mask).float() * go).sum().backward()
                    fwds[name], fwdbwds[name] = fwd, fwdbwd
                failed = {}
                for name in list(fwds):                  # probe: drop impls that fail, keep the rest
                    try:
                        fwds[name](); fwdbwds[name]()
                        torch.cuda.synchronize()
                    except Exception as e:
                        failed[name] = ("oom" if isinstance(e, torch.cuda.OutOfMemoryError) else "error",
                                        repr(e)[:300])
                        del fwds[name], fwdbwds[name]
                        torch.cuda.empty_cache()
                t_f = timeit_interleaved(fwds, args.repeats, args.warmup)
                t_fb = timeit_interleaved(fwdbwds, args.repeats, args.warmup)
                for name, (status, err) in failed.items():
                    fh.write(json.dumps({"type": "result", "B": B, "N": N, "mask": mask_mode, "impl": name,
                                         "status": status, "err": err}) + "\n")
                    print(f"{B:>3} {N:>7} {mask_mode:>6} | {name:>34} | "
                          + ("OOM" if status == "oom" else f"ERROR {err[:90]}"))
                for name in fwds:
                    graphed = name.endswith("reduce-overhead")   # CUDA-graph pool is preallocated
                    rows[name] = {"fwd_ms": t_f[name], "fwdbwd_ms": t_fb[name],
                                  "mem_fwd_mib": None if graphed else peak_mib(fwds[name]),
                                  "mem_fwdbwd_mib": None if graphed else peak_mib(fwdbwds[name]),
                                  "numerics": num.get(name)}
                del x, impls, ref
                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                fh.write(json.dumps({"type": "result", "B": B, "N": N, "mask": mask_mode, "status": "oom"}) + "\n")
                print(f"{B:>3} {N:>7} {mask_mode:>6} | OOM")
                continue
            except Exception as e:                       # keep going with the next row
                torch._dynamo.reset(); torch.cuda.empty_cache()
                fh.write(json.dumps({"type": "result", "B": B, "N": N, "mask": mask_mode, "status": "error",
                                     "err": repr(e)[:300]}) + "\n")
                print(f"{B:>3} {N:>7} {mask_mode:>6} | ROW ERROR {repr(e)[:100]}")
                fh.flush()
                continue
            if not rows:
                continue

            from flashabmil.kernels._dispatch import chosen_configs, shape_bucket
            bucket = shape_bucket(B, N)
            kcfg = {str(k): v for k, v in chosen_configs().items()          # full key: no collisions
                    if k[2] == dtype and k[-1] in (bucket, None)}
            if "flash" in rows:
                rows["flash"]["kernel_configs"] = kcfg
            nan = float("nan")
            base_e = rows["eager"]["fwdbwd_ms"]["median"] if "eager" in rows else nan
            comp = [r["fwdbwd_ms"]["median"] for n, r in rows.items() if n.startswith("compile")]
            base_c = min(comp) if comp else float("nan")          # best compile mode
            base_ef = rows["eager"]["fwd_ms"]["median"] if "eager" in rows else nan
            comp_f = [r["fwd_ms"]["median"] for n, r in rows.items() if n.startswith("compile")]
            base_cf = min(comp_f) if comp_f else float("nan")
            for name, r in rows.items():
                fb, ff = r["fwdbwd_ms"]["median"], r["fwd_ms"]["median"]
                r.update(speedup_vs_eager=base_e / fb, speedup_vs_compile=base_c / fb,
                         fwd_speedup_vs_eager=base_ef / ff, fwd_speedup_vs_compile=base_cf / ff,
                         tiles_per_s_fwdbwd=B * N / (fb / 1e3))
                fh.write(json.dumps({"type": "result", "B": B, "N": N, "mask": mask_mode, "impl": name,
                                     "status": "ok", **r}) + "\n")
                n = r["numerics"]
                ok = n and "error" not in n
                ez = f"{n['err_z']['max']:8.1e}" if ok else f"{'-':>8}"
                eg = f"{n['err_grad']['max']:8.1e}" if ok else f"{'-':>8}"
                mem = r["mem_fwdbwd_mib"]
                mem_s = f"{mem:11.1f}" if mem is not None else f"{'n/a':>11}"
                print(f"{B:>3} {N:>7} {mask_mode:>6} | {name:>34} | {r['fwd_ms']['median']:8.3f} {fb:8.3f} | "
                      f"{mem_s} | {ez} {eg} | "
                      f"{r['speedup_vs_eager']:8.2f} {r['speedup_vs_compile']:8.2f}")
            fh.flush()
    fh.close()
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
