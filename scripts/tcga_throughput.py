#!/usr/bin/env python
"""Real-data throughput demo: ABMIL training on precomputed foundation-model tile features.

Input: a directory tree of per-slide `.pt` files, each a float (tiles, 1536) tensor (e.g. UNI2
features of TCGA-BRCA diagnostic slides), passed as --root. Model: a gene-expression regression
setup (embed [128] + ReLU (--act gelu) + optional dropout (--embed-dropout), attention 128, head [128, 64] -> 25,786 genes, MSE, AdamW 1e-3,
grad clip 1.0) with RANDOM targets: this measures training-step throughput only, not accuracy. Features are read-only (disk I/O reported
separately). --resident cpu: slides in (unpinned) host RAM, each batch built, pinned and copied in the
main thread with no overlap - a pessimistic, synchronous stand-in for a DataLoader (a real one with
workers + pin_memory overlaps this with compute). --resident gpu: slides preloaded on the GPU, i.e.
GPU compute only (upper bound of what a faster kernel can buy).

Regimes:
  tiles1000   B=16 bags x 1000 random tiles per slide (the current training recipe)
  wholeslide  B=4 whole slides per step, padded to the longest with a mask (all tiles)

  python scripts/tcga_throughput.py --root /path/to/features --slides 64 --dtype float32
"""
import argparse
import gc
import glob
import json
import os
import random
import time

import torch
from torch import nn

from flashabmil import ABMILEncoder, FlashABMILEncoder

class Model(nn.Module):
    def __init__(self, enc_cls, n_out, act="relu", embed_dropout=0.0):
        super().__init__()
        act_mod = nn.ReLU() if act == "relu" else nn.GELU()
        self.enc = enc_cls(1536, 128, 1.0, [128], [embed_dropout], embed_mlp_activation=act_mod)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, n_out))

    def forward(self, x, mask=None):
        return self.head(self.enc(x, mask))


BUCKET = 0          # wholeslide: pad the batch length up to a multiple of this (0 = to the longest)


def batches(slides, regime, bs, rng):
    g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
    order = list(range(len(slides)))
    rng.shuffle(order)
    for i in range(0, len(order) - bs + 1, bs):
        idx = order[i:i + bs]
        if regime == "tiles1000":
            xs = []
            for j in idx:
                s = slides[j]
                sel = torch.randint(0, s.shape[0], (1000,), generator=g).to(s.device)
                xs.append(s[sel])
            yield torch.stack(xs), None
        else:
            n = max(slides[j].shape[0] for j in idx)
            if BUCKET:                                 # few distinct shapes -> CUDA graphs are usable
                n = -(-n // BUCKET) * BUCKET
            x = torch.zeros(bs, n, 1536, dtype=slides[0].dtype, device=slides[0].device)
            m = torch.zeros(bs, n, dtype=torch.bool, device=slides[0].device)
            for b, j in enumerate(idx):
                k = slides[j].shape[0]
                x[b, :k] = slides[j]
                m[b, :k] = True
            yield x, m


def run(name, model, step_model, regime, bs, slides, dtype, epochs, n_out, resident_bytes=0):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    dev = "cuda"
    times, n_tiles = [], 0
    for ep in range(epochs + 1):                       # epoch 0 = warmup (compile / autotune)
        # same slide order every epoch: the timed epochs see only shapes the warmup already compiled /
        # autotuned for (real 400-epoch training amortises first-seen shapes the same way)
        rng = random.Random(0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tiles = 0
        for x, m in batches(slides, regime, bs, rng):
            if not x.is_cuda:                          # host-resident: the realistic copy cost
                x = x.pin_memory().to(dev, dtype, non_blocking=True)
                m = m.pin_memory().to(dev, non_blocking=True) if m is not None else None
            y = torch.randn(x.shape[0], n_out, device=dev, dtype=dtype)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(step_model(x, m).float(), y.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tiles += int(m.sum()) if m is not None else x.shape[0] * x.shape[1]
        torch.cuda.synchronize()
        if ep > 0:
            times.append(time.perf_counter() - t0)
            n_tiles = tiles
        else:
            torch.cuda.reset_peak_memory_stats()       # peak = steady state, not autotune temporaries
    t = sorted(times)[len(times) // 2]
    mem = (torch.cuda.max_memory_allocated() - resident_bytes) / 2 ** 20
    return dict(impl=name, regime=regime, epoch_s=t, tiles_per_s=n_tiles / t, peak_mib=mem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("FLASHABMIL_FEATURES"),
                    help="feature directory: <root>/*/*.pt (default: $FLASHABMIL_FEATURES)")
    ap.add_argument("--act", default="relu", choices=["relu", "gelu"], help="embed MLP activation")
    ap.add_argument("--embed-dropout", type=float, default=0.0,
                    help="dropout after the embed activation (> 0 disables flash's Linear+ReLU fold)")
    ap.add_argument("--slides", type=int, default=64)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--regimes", default="tiles1000,wholeslide")
    ap.add_argument("--n-out", type=int, default=25786)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resident", default="cpu,gpu",
                    help="cpu: slides in pinned host RAM, batches copied each step (realistic); "
                         "gpu: slides preloaded in GPU memory (compute-bound upper bound)")
    ap.add_argument("--bucket", type=int, default=0,
                    help="wholeslide: pad batch length to a multiple of this; enables reduce-overhead runs")
    ap.add_argument("--synthetic", type=int, default=0, help="smoke test: n random slides, no data")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64
    dtype = getattr(torch, args.dtype)
    global BUCKET
    BUCKET = args.bucket
    if not args.synthetic and not args.root:
        ap.error("--root (or $FLASHABMIL_FEATURES) is required unless --synthetic")
    files = sorted(glob.glob(f"{args.root}/*/*.pt"))[:args.slides] if not args.synthetic else []
    t0 = time.perf_counter()
    if args.synthetic:
        slides = [torch.randn(random.Random(i).randint(500, 3000), 1536, dtype=dtype) for i in range(args.synthetic)]
    else:
        slides = [torch.load(f, map_location="cpu", weights_only=True).to(dtype) for f in files]
    load_s = time.perf_counter() - t0
    ns = [s.shape[0] for s in slides]
    print(f"{len(slides)} slides, tiles/slide min {min(ns)} median {sorted(ns)[len(ns)//2]} max {max(ns)}, "
          f"disk load {load_s:.1f} s ({load_s / len(slides) * 1e3:.0f} ms/slide) on {torch.cuda.get_device_name()}")
    rows = []
    host_slides = slides
    for resident in args.resident.split(","):
        slides = [s.cuda() for s in host_slides] if resident == "gpu" else host_slides
        res_bytes = sum(s.numel() * s.element_size() for s in slides) if resident == "gpu" else 0
        for regime in args.regimes.split(","):
            bs = 16 if regime == "tiles1000" else 4
            impls = [("eager", ABMILEncoder, None), ("flash", FlashABMILEncoder, None),
                     ("compile:max-autotune-no-cudagraphs", ABMILEncoder, "max-autotune-no-cudagraphs"),
                     ("flash+compile:default", FlashABMILEncoder, "default")]
            if regime == "tiles1000" or BUCKET:        # fixed / few shapes: CUDA graphs are an option
                impls += [("compile:reduce-overhead", ABMILEncoder, "reduce-overhead"),
                          ("flash+compile:reduce-overhead", FlashABMILEncoder, "reduce-overhead")]
            for name, cls, mode in impls:
                torch._dynamo.reset()
                gc.collect()                           # free the previous model's kernels now, not during a later CUDA-graph capture
                torch.manual_seed(0)
                model = Model(cls, args.n_out, args.act, args.embed_dropout).cuda().to(dtype).train()
                step_model = model if mode is None else torch.compile(
                    model, mode=mode, dynamic=(regime == "wholeslide" and not BUCKET) or None)
                try:
                    r = run(name, model, step_model, regime, bs, slides, dtype, args.epochs, args.n_out,
                            res_bytes)
                except torch.OutOfMemoryError:
                    r = dict(impl=name, regime=regime, epoch_s=float("nan"), tiles_per_s=0,
                             peak_mib=float("nan"))
                r["resident"] = resident
                rows.append(r)
                print(f"  {resident} {regime:10s} {name:34s} epoch {r['epoch_s']:7.3f} s  "
                      f"{r['tiles_per_s'] / 1e3:8.1f} k tiles/s  peak {r['peak_mib']:7.0f} MiB", flush=True)
                del model, step_model
                torch.cuda.empty_cache()
        del slides
    if args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
