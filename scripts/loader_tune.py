#!/usr/bin/env python
"""How fast can features reach the GPU? Data pipeline only, no model: bags (sub) or slides (whole) per second.

Variants:
  disk:*  torch DataLoader over the per-slide .pt files (workers, pin_memory). Pass 0 warms the page cache,
          pass 1 is timed (so "disk" here = OS page cache when RAM allows, i.e. steady-state epochs).
          mmap   torch.load(mmap=True): sub reads only the sampled rows
          full   torch.load(): whole file read, then indexed
  ram     all slides loaded once into ONE pinned host buffer (fp16). whole: async copy of each slide's
          contiguous rows; sub: a background thread gathers B x 1000 rows into a pinned staging buffer.
Compare with the model step (A6000, flash+compile): ~2.6-7 ms per sub:16 step, ~4 ms per whole slide.
"""
import argparse
import glob
import os
import time

import torch
from torch.utils.data import DataLoader, Dataset


class DS(Dataset):
    def __init__(self, files, kind, mmap):
        self.files, self.kind, self.mmap = files, kind, mmap

    def __getitem__(self, i):
        x = torch.load(self.files[i], map_location="cpu", weights_only=True, mmap=self.mmap)
        if self.kind == "sub":
            idx = torch.randint(0, x.shape[0], (1000,))
            if self.mmap:
                idx = idx.sort().values            # sequential-ish page access
            x = x[idx]
        elif self.mmap:
            x = x.clone()
        return x

    def __len__(self):
        return len(self.files)


def collate(xs):
    return torch.stack(xs) if len({x.shape[0] for x in xs}) == 1 else list(xs)


def to_gpu(b):
    if isinstance(b, list):
        return [x.cuda(non_blocking=True) for x in b]
    return b.cuda(non_blocking=True)


def time_disk(files, kind, bs, mmap, workers, passes=2):
    dl = DataLoader(DS(files, kind, mmap), batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True,
                    persistent_workers=True, prefetch_factor=2, collate_fn=collate, drop_last=True)
    for p in range(passes):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 0
        for b in dl:
            to_gpu(b)
            n += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    del dl
    return n * bs / dt


class RAM:
    def __init__(self, files, workers):
        t0 = time.perf_counter()
        shapes = []
        for f in files:                              # headers only (mmap) to size the buffer
            shapes.append(torch.load(f, map_location="cpu", weights_only=True, mmap=True).shape[0])
        self.off = torch.tensor([0] + shapes).cumsum(0)
        self.buf = torch.empty(int(self.off[-1]), 1536, dtype=torch.float16, pin_memory=True)

        def fill(i):
            self.buf[self.off[i]:self.off[i + 1]] = torch.load(files[i], map_location="cpu", weights_only=True)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(fill, range(len(files))))
        self.load_s = time.perf_counter() - t0
        self.n = torch.tensor(shapes)

    def whole(self, order):
        for j in order:
            yield self.buf[self.off[j]:self.off[j + 1]].cuda(non_blocking=True)

    def sub_host(self, order, bs, threads=1, depth=4):
        """Yield (pinned host batch (bs*1000, 1536), slide idx), gathered by `threads` worker threads, in order.
        Staging buffers rotate; at most depth (pending) + 2 (held by the consumer: in copy / in use) are live."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        stage = [torch.empty(bs * 1000, 1536, dtype=torch.float16, pin_memory=True) for _ in range(depth + 3)]

        def work(k, idx):
            rows = (self.off[idx, None] + (torch.rand(bs, 1000) * self.n[idx, None]).long()).flatten()
            out = stage[k % len(stage)]
            torch.index_select(self.buf, 0, rows, out=out)
            return out, idx
        with ThreadPoolExecutor(threads) as ex:
            futs = deque()
            for k, i in enumerate(range(0, len(order) - bs + 1, bs)):
                futs.append(ex.submit(work, k, order[i:i + bs]))
                if len(futs) >= depth:
                    yield futs.popleft().result()
            while futs:
                yield futs.popleft().result()

    def sub(self, order, bs, threads=1):
        for s, idx in self.sub_host(order, bs, threads):
            yield s.cuda(non_blocking=True).view(bs, 1000, 1536), idx


def time_ram(ram, kind, bs, n_slides, passes=2):
    for p in range(passes):
        order = torch.randperm(n_slides).tolist()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = sum(1 for _ in (ram.whole(order) if kind == "whole" else ram.sub(order, bs)))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return n * (1 if kind == "whole" else bs) / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("FLASHABMIL_FEATURES"))
    ap.add_argument("--slides", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", default="8,15")
    args = ap.parse_args()
    files = sorted(glob.glob(f"{args.root}/*/*.pt"))
    files = files[:args.slides] if args.slides else files
    gb = sum(os.path.getsize(f) for f in files) / 1e9
    print(f"{len(files)} files, {gb:.1f} GB on disk, {os.cpu_count()} cpus visible, "
          f"sched {len(os.sched_getaffinity(0))}", flush=True)
    t0 = time.perf_counter()
    ram = RAM(files, 15)
    print(f"ram: preload into pinned host buffer {ram.load_s:.0f} s ({gb / ram.load_s:.2f} GB/s, "
          f"page cache now warm), {ram.buf.numel() * 2 / 1e9:.1f} GB", flush=True)
    for kind, bs in [("sub", 16), ("sub", 64), ("whole", 1)]:
        r = time_ram(ram, kind, bs, len(files))
        print(f"  ram   {kind}:{bs:<3d}                 {r:8.1f} {'bags' if kind == 'sub' else 'slides'}/s", flush=True)
    for w in map(int, args.workers.split(",")):
        for mmap in (True, False):
            for kind, bs in [("sub", 16), ("whole", 1)]:
                r = time_disk(files, kind, bs, mmap, w)
                print(f"  disk  {kind}:{bs:<3d} {'mmap' if mmap else 'full'} workers={w:<3d} {r:8.1f} "
                      f"{'bags' if kind == 'sub' else 'slides'}/s", flush=True)


if __name__ == "__main__":
    main()
