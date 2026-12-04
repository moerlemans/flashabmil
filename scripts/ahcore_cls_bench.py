#!/usr/bin/env python
"""End-to-end: public ahcore's ABMIL classifier (1 output, BCE) on real TCGA-BRCA UNI2 features, naive vs flash.

Model: ahcore.models.classifiers.ab_mil.ABMIL(feature_dim=1536, num_classes=1, embed_mlp_hidden=[128]) with
ahcore's defaults (ReLU, attention 128, classifier [128, 64], no dropout). "flash" is the same model with
model.encoder = FlashABMILEncoder.from_ahcore(model.encoder). Labels are random 0/1 per slide (throughput only).
AdamW 1e-3, grad clip 1.0. fp32 (TF32 matmuls) or bf16 autocast with fp32 weights.

Regimes (--regimes, each kind:batch_size):
  sub:B    B bags x 1000 random tiles per slide (the usual subsampled recipe), ahcore model as is
  whole:1  1 whole slide per step, no padding (public ahcore's encoder has no mask, so this is how it does whole slides)
  whole:B  B>1 whole slides per step, padded (to a multiple of --bucket) + mask. Naive = flashabmil.ABMILEncoder
           (ahcore's encoder + mask support, same weights), since public ahcore cannot mask.

Data (--data):
  gpu     all slides preloaded on the GPU at the compute dtype: model step time only
  ram     all slides loaded once into one pinned host buffer (fp16); whole slides: async copy of each slide's
          rows into a (padded) GPU batch; sub: a background thread gathers bags into pinned staging buffers
  ram-prefetch  same buffer, but --gather-threads threads build sub bags and batch k+1 is copied to the GPU on a
          side CUDA stream while step k computes (a DataLoader's pin_memory copy runs on the compute stream)
  loader  torch DataLoader over the .pt files (full read, --workers processes, pin_memory, fp16 over PCIe, cast on
          GPU): the full epoch wall clock incl. reading features (from page cache after the first epoch)
Epoch 0 is warmup (compile / autotune) and not timed; every epoch sees the same slide order, so timed epochs
see only shapes already compiled.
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
from torch.utils.data import DataLoader, Dataset

from ahcore.models.classifiers.ab_mil import ABMIL
from flashabmil import ABMILEncoder, FlashABMILEncoder
from loader_tune import RAM

def build(impl, masked):
    torch.manual_seed(0)
    m = ABMIL(input_key="features", feature_dim=1536, num_classes=1, embed_mlp_hidden=[128])
    if impl.startswith("flash"):
        m.encoder = FlashABMILEncoder.from_ahcore(m.encoder)
    elif masked:                                      # ahcore's encoder + mask (identical weights / math)
        ref = ABMILEncoder(1536, 128, 1.0, [128])
        ref.load_state_dict(m.encoder.state_dict())
        m.encoder = ref
    return m.cuda().train()


class Step(nn.Module):
    """unmasked: ahcore's own forward(sample dict); masked: encoder(x, mask) then ahcore's classifier."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, mask=None):
        if mask is None:
            return self.m({"features": x})["logits"]
        return self.m.classifier(self.m.encoder(x, mask))


def pad(xs, bucket):
    n = max(x.shape[0] for x in xs)
    if bucket:
        n = -(-n // bucket) * bucket
    out = xs[0].new_zeros(len(xs), n, xs[0].shape[1])
    m = torch.zeros(len(xs), n, dtype=torch.bool, device=xs[0].device)
    for b, x in enumerate(xs):
        out[b, :x.shape[0]] = x
        m[b, :x.shape[0]] = True
    return out, m


class SlideDS(Dataset):
    def __init__(self, files, kind):
        self.files, self.kind = files, kind

    def __getitem__(self, i):
        # full read: faster than mmap for 1000 random rows too (loader_tune: 30.7 vs 24.7 bags/s, disk-bound)
        x = torch.load(self.files[i], map_location="cpu", weights_only=True)
        if self.kind == "sub":
            x = x[torch.randint(0, x.shape[0], (1000,))]
        return x.contiguous(), i                       # fp16 as stored; cast on the GPU


def collate_for(kind, bs, bucket):
    def collate(items):
        xs, idx = zip(*items)
        idx = torch.tensor(idx)
        if kind == "whole" and bs > 1:             # padded on the GPU (padding in workers costs host RAM)
            return list(xs), None, idx
        return torch.stack(xs), None, idx
    return collate


def gpu_batches(slides, kind, bs, order, bucket, g):
    for i in range(0, len(order) - bs + 1, bs):
        idx = order[i:i + bs]
        if kind == "sub":
            x = torch.stack([slides[j][torch.randint(0, slides[j].shape[0], (1000,), generator=g).cuda()]
                             for j in idx])
            yield x, None, torch.tensor(idx)
        elif bs == 1:
            yield slides[idx[0]][None], None, torch.tensor(idx)
        else:
            x, m = pad([slides[j] for j in idx], bucket)
            yield x, m, torch.tensor(idx)


class RamSource:
    def __init__(self, ram, prefetch, threads):
        self.ram, self.prefetch, self.threads = ram, prefetch, threads


def ram_host(ram, kind, bs, order, threads):
    """Host side: pinned (sub) or slices of the pinned buffer (whole), plus slide indices."""
    if kind == "sub":
        yield from ram.sub_host(order, bs, threads)
        return
    for i in range(0, len(order) - bs + 1, bs):
        idx = order[i:i + bs]
        yield [ram.buf[ram.off[j]:ram.off[j + 1]] for j in idx], idx


def to_device(item, kind, bs, bucket, dtype):
    """H2D copy (async, pinned) + cast + pad on the current stream."""
    x, idx = item
    idx = torch.tensor(idx)
    if kind == "sub":
        return x.cuda(non_blocking=True).view(bs, 1000, 1536).to(dtype), None, idx
    if bs == 1:
        return x[0].cuda(non_blocking=True).to(dtype)[None], None, idx
    ns = [t.shape[0] for t in x]
    n = -(-max(ns) // bucket) * bucket if bucket else max(ns)
    out = torch.zeros(bs, n, 1536, dtype=dtype, device="cuda")
    m = torch.zeros(bs, n, dtype=torch.bool, device="cuda")
    for b, t in enumerate(x):
        out[b, :ns[b]] = t.cuda(non_blocking=True)
        m[b, :ns[b]] = True
    return out, m, idx


def ram_batches(src, kind, bs, order, bucket, dtype):
    host = ram_host(src.ram, kind, bs, order, src.threads)
    if not src.prefetch:                               # = DataLoader(pin_memory) + .cuda(non_blocking): copy on the compute stream
        for item in host:
            yield to_device(item, kind, bs, bucket, dtype)
        return
    # prefetch: batch k+1 is copied on a side stream while step k computes
    side, main = torch.cuda.Stream(), torch.cuda.current_stream()

    def stage():
        item = next(host, None)
        if item is None:
            return None
        side.wait_stream(main)                         # its memory may be reused from tensors main just freed
        with torch.cuda.stream(side):
            return to_device(item, kind, bs, bucket, dtype)
    nxt = stage()
    while nxt is not None:
        main.wait_stream(side)
        cur = nxt
        for t in cur[:2]:
            if t is not None:
                t.record_stream(main)
        nxt = stage()
        yield cur


def run(model, step, kind, bs, source, labels, dtype, epochs, order, bucket):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    amp = dtype == torch.bfloat16
    times, steps, tiles = [], 0, 0
    for ep in range(epochs + 1):
        g = torch.Generator().manual_seed(ep)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = n_tiles = 0
        if isinstance(source, list):
            it = gpu_batches(source, kind, bs, order, bucket, g)
        elif isinstance(source, RamSource):
            it = ram_batches(source, kind, bs, order, bucket, dtype)
        else:
            it = source
        for x, m, idx in it:
            if isinstance(x, list):
                x, m = pad([t.cuda(non_blocking=True).to(dtype) for t in x], bucket)
            elif not x.is_cuda:
                x = x.cuda(non_blocking=True).to(dtype)
                m = m.cuda(non_blocking=True) if m is not None else None
            y = labels[idx.cuda(non_blocking=True)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = step(x, m)
            loss = nn.functional.binary_cross_entropy_with_logits(logits.float().squeeze(1), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n_steps += 1
            n_tiles += int(m.sum()) if m is not None else x.shape[0] * x.shape[1]
        torch.cuda.synchronize()
        if ep == 0:
            torch.cuda.reset_peak_memory_stats()
        else:
            times.append(time.perf_counter() - t0)
            steps, tiles = n_steps, n_tiles
    t = sorted(times)[len(times) // 2]
    return dict(epoch_s=t, ms_per_step=t / steps * 1e3, steps=steps, tiles_per_s=tiles / t,
                peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20, spread=(min(times), max(times)))


def impls_for(kind, bs, bucket):
    if kind == "whole" and bs == 1:                             # every slide is its own shape: no CUDA graphs
        return [("eager", None), ("compile:default", "default"),
                ("compile:max-autotune-no-cudagraphs", "max-autotune-no-cudagraphs"),
                ("flash", None), ("flash+compile:default", "default")]
    out = [("eager", None), ("compile:max-autotune-no-cudagraphs", "max-autotune-no-cudagraphs"),
           ("flash", None), ("flash+compile:default", "default")]
    if kind == "sub" or bucket:
        out += [("compile:reduce-overhead", "reduce-overhead"), ("flash+compile:reduce-overhead", "reduce-overhead")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("FLASHABMIL_FEATURES"))
    ap.add_argument("--slides", type=int, default=0, help="0 = all")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--regimes", default="sub:16,sub:64,sub:128,whole:1,whole:4,whole:16")
    ap.add_argument("--data", default="gpu,loader")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--gather-threads", type=int, default=6, help="ram-prefetch: threads gathering sub bags")
    ap.add_argument("--sub-passes", type=int, default=8, help="sub: bags per epoch = this x slides")
    ap.add_argument("--bucket", type=int, default=8192)
    ap.add_argument("--only", default=None, help="comma list of impl names to run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.recompile_limit = 64
    dtype = getattr(torch, args.dtype)
    files = sorted(glob.glob(f"{args.root}/*/*.pt"))
    files = files[:args.slides] if args.slides else files
    labels = torch.randint(0, 2, (len(files),), generator=torch.Generator().manual_seed(0)).float().cuda()
    order = list(range(len(files)))
    random.Random(0).shuffle(order)
    out = open(args.out, "a") if args.out else None
    ram = None
    for data in args.data.split(","):
        slides = None
        if data == "gpu":
            t0 = time.perf_counter()
            slides = [torch.load(f, map_location="cpu", weights_only=True).cuda().to(dtype) for f in files]
            ns = sorted(s.shape[0] for s in slides)
            print(f"{len(slides)} slides on {torch.cuda.get_device_name()}, tiles/slide min {ns[0]} median "
                  f"{ns[len(ns) // 2]} max {ns[-1]}, load {time.perf_counter() - t0:.0f} s", flush=True)
        for regime in args.regimes.split(","):
            kind, bs = regime.split(":")
            bs = int(bs)
            ordr = order * args.sub_passes if kind == "sub" else order   # sub: epoch = sub_passes x slides bags
            if data.startswith("ram") and ram is None:
                ram = RAM(files, args.workers)
                print(f"{len(files)} slides in pinned RAM ({ram.buf.numel() * 2 / 1e9:.1f} GB), load "
                      f"{ram.load_s:.0f} s", flush=True)
            if data.startswith("ram"):
                slides = RamSource(ram, data == "ram-prefetch", args.gather_threads if data == "ram-prefetch" else 1)
            if data == "loader":
                ds = SlideDS(files, kind)
                sampler = [j for k in range(0, len(ordr) - bs + 1, bs) for j in ordr[k:k + bs]]
                loader = DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=args.workers,
                                    pin_memory=True, persistent_workers=True, prefetch_factor=2,
                                    collate_fn=collate_for(kind, bs, args.bucket))
            for name, mode in impls_for(kind, bs, args.bucket):
                if args.only and name not in args.only.split(","):
                    continue
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
                model = build(name, kind == "whole" and bs > 1)
                step = Step(model)
                if mode:
                    step = torch.compile(step, mode=mode, dynamic=True if (kind == "whole" and bs == 1) else None)
                try:
                    r = run(model, step, kind, bs, loader if data == "loader" else slides, labels, dtype,
                            args.epochs, ordr, args.bucket)
                except torch.OutOfMemoryError:
                    r = dict(epoch_s=float("nan"), ms_per_step=float("nan"), peak_mib=float("nan"))
                r.update(impl=name, regime=regime, data=data, dtype=args.dtype)
                print(f"  {args.dtype:8s} {data:6s} {regime:8s} {name:36s} {r['ms_per_step']:8.2f} ms/step  "
                      f"epoch {r['epoch_s']:7.3f} s  peak {r['peak_mib']:7.0f} MiB", flush=True)
                if out:
                    out.write(json.dumps(r) + "\n")
                    out.flush()
                del model, step
            if data == "loader":
                del loader
        del slides


if __name__ == "__main__":
    main()
