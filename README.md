# FlashABMIL

Fused Triton kernels for gated-attention MIL pooling (ABMIL). Drop-in for ahcore's `ABMILEncoder`:
same parameters and state_dict, any embed-MLP depth and activation (ReLU, GELU, SiLU, ...), dropout,
padding masks and temperature. Works inside `torch.compile` (incl. CUDA graphs). Top-k attention is
not supported (`from_ahcore` raises `UnsupportedConfig` for a top-k model).

Blog post with the story behind it: [FlashABMIL: up to 2× faster attention-MIL training](https://moerlemans.github.io/2026/12/04/flashabmil.html).

**Design (hybrid):** the embed MLP runs as plain PyTorch (cuBLAS does the big 1536→h GEMM), the last
Linear is folded into the gate (it commutes with attention pooling), and one fused Triton op does
gate + masked softmax + pooling in one pass over the embeddings, forward and backward. A ReLU right
before the last Linear is folded too (ReLU in the GEMM epilogue, mask + bias gradient in our kernel).
See docs/DESIGN.md and docs/PERF_LOG.md (every experiment, including the ones that lost).

## Speed

All numbers: one RTX A6000, one full training step (forward + backward + optimizer), F=1536 → 128 → 128, gate width 128, medians of interleaved runs. Full logs in docs/PERF_LOG.md. "flash" = `FlashABMILEncoder`; "best compile" = the fastest `torch.compile` mode of the plain model.

### 1. Model step, synthetic input (ms)

| shape | dtype | eager | best compile | flash | flash inside compile | flash vs eager | best flash vs best compile |
|---|---|---|---|---|---|---|---|
| 1 × 262,144 | bf16 | 9.23 | 6.28 | **4.44** | ≈ flash¹ | 2.08× | 1.41× |
| 32 × 40,000 | bf16 | 43.7 | 29.1 | **20.9** | ≈ flash¹ | 2.09× | 1.39× |
| 32 × 40,000, ragged | bf16 | 43.7 | 30.0 | **21.0** | ≈ flash¹ | 2.08× | 1.43× |
| 64 × 1,000 | bf16 | 3.83 | 2.23 | 3.72 | **2.06**² | 1.03× | 1.08× |
| 16 × 1,000 | bf16 | 3.55 | 1.57 | 3.54 | **1.55**² | 1.00× | 1.01× |
| 16 × 1,000, ragged | bf16 | 3.96 | 1.61 | 3.86 | **1.61**² | 0.97× | 1.00× |
| 1 × 262,144 | fp32 (TF32) | 17.2 | 13.1 | **8.63** | ≈ flash¹ | 1.99× | 1.51× |
| 32 × 40,000 | fp32 (TF32) | 82.0 | 61.8 | **39.7** | ≈ flash¹ | 2.07× | 1.56× |

¹ `torch.compile` (default mode) with flash inside measures the same as flash alone at these sizes. Don't use `mode="reduce-overhead"` for big bags: CUDA graphs copy the input into a static buffer every step (6.7 ms at 1 × 262k, 32.2 ms at 32 × 40k).
² `torch.compile(mode="reduce-overhead")`. Small steps are bound by CPU launch overhead, so the gain here comes from CUDA graphs, not from the kernels.

### 2. Scaling with tiles per step (1 bag, ms)

| tiles | bf16 eager / best compile / flash | bf16 flash vs compile | fp32 eager / best compile / flash | fp32 flash vs compile |
|---|---|---|---|---|
| 16k | 3.49 / 2.02 / 3.53 | 0.57× | 2.26 / 1.39 / 2.10 | 0.66× |
| 65k | 3.80 / 2.18 / 3.58 | 0.61× | 4.93 / 3.84 / 2.74 | 1.40× |
| 131k | 4.75 / 3.26 / 2.37 | 1.37× | 9.00 / 7.06 / 4.62 | 1.53× |
| 262k | 9.30 / 6.25 / 4.43 | 1.41× | 17.2 / 13.1 / 8.63 | 1.51× |
| 1M | 35.5 / 23.9 / 17.2 | 1.39× | 67.1 / 51.2 / 32.1 | 1.59× |
| 2M | 73.1 / 47.5 / 36.0 | 1.32× | 136 / 103 / 72.5 | 1.43× |
| 4M | 147 / 94.8 / 79.8 | 1.19× | 274 / 214 / 148 | 1.44× |

Below ~100k tiles per step (bf16), the step is limited by CPU launch overhead and plain flash is no faster than eager. There, put flash inside `torch.compile(mode="reduce-overhead")` (table 1, footnote 2).

### 3. Peak memory (32 × 40,000, bf16)

| eager | best compile | flash | flash, low-memory mode (`FLASHABMIL_POOL_DW=split`) |
|---|---|---|---|
| 2,500 MiB | 2,036 MiB | **1,416 MiB** | **795 MiB** (+4–8% time) |

### 4. Real training pipeline (TCGA-BRCA UNI2 features, ms per step)

Setup:
- ahcore `ABMIL` classifier: 1 output, BCE loss, AdamW, gradient clipping, random labels.
- The full dataset: 134 GB on disk, 67 GB as fp16.
- One GPU's share of the node: 16 CPUs, 120 GB RAM.
- "ours" = `FlashABMILEncoder.from_ahcore` inside `torch.compile`, best mode per cell.
- `sub B`: B slides × 1,000 random tiles. `whole B`: B whole slides, padded and masked. Plain ahcore cannot mask, so for B > 1 the eager row is ahcore's encoder with a mask added.
- Brackets: speedup over disk + eager in the same column.

Pipelines:
- **disk:** torch DataLoader with 15 workers, full file reads, pinned memory; 1 timed epoch.
- **RAM:** all features preloaded into pinned RAM; host-to-device copy on the compute stream.
- **RAM + prefetch:** as RAM, plus a side-stream copy of the next batch and 6 gather threads.
- **GPU:** 128 slides resident on the GPU (an upper bound).

**bf16**

| pipeline | model | sub 16 | sub 64 | sub 128 | whole 1 | whole 4 | whole 16 |
|---|---|---|---|---|---|---|---|
| disk | eager | 916 (1.00×) | 2,780 (1.00×) | 7,580 (1.00×) | 83.8 (1.00×) | 286 (1.00×) | 1,262 (1.00×) |
| disk | ours | 1,220 (0.75×) | 2,641 (1.05×) | 6,363 (1.19×) | 81.5 (1.03×) | 310 (0.92×) | 1,368 (0.92×) |
| RAM | eager | 8.1 (113×) | 11.8 (235×) | 23.3 (325×) | 7.6 (11×) | 16.0 (18×) | 67.5 (19×) |
| RAM | ours | 4.9 (187×) | 12.4 (224×) | 22.6 (336×) | 4.5 (19×) | 13.2 (22×) | 54.5 (23×) |
| RAM + prefetch | eager | 7.4 (124×) | 12.6 (221×) | 23.1 (328×) | 7.9 (11×) | 11.1 (26×) | 49.2 (26×) |
| RAM + prefetch | ours | 5.3 (172×) | 11.1 (250×) | 21.5 (352×) | 4.7 (18×) | 10.9 (26×) | 46.4 (27×) |
| GPU | eager | 6.6 (139×) | 7.9 (351×) | 11.7 (646×) | 6.7 (13×) | 8.0 (36×) | 28.0 (45×) |
| GPU | ours | 2.6 (351×) | 5.4 (516×) | 9.4 (808×) | 4.3 (19×) | 4.8 (59×) | 16.1 (79×) |

**fp32**

| pipeline | model | sub 16 | sub 64 | sub 128 | whole 1 | whole 4 | whole 16 |
|---|---|---|---|---|---|---|---|
| disk | eager | 1,304 (1.00×) | 3,298 (1.00×) | 8,107 (1.00×) | 89.6 (1.00×) | 311 (1.00×) | 1,373 (1.00×) |
| disk | ours | 1,210 (1.08×) | 2,382 (1.38×) | 8,161 (0.99×) | 86.3 (1.04×) | 293 (1.06×) | 1,296 (1.06×) |
| RAM | eager | 6.9 (190×) | 13.5 (244×) | 26.6 (305×) | 6.3 (14×) | 21.4 (15×) | 92.3 (15×) |
| RAM | ours | 4.6 (286×) | 11.6 (284×) | 22.5 (360×) | 4.2 (21×) | 16.8 (19×) | 69.1 (20×) |
| RAM + prefetch | eager | 6.2 (211×) | 12.4 (266×) | 22.8 (356×) | 6.5 (14×) | 14.0 (22×) | 76.8 (18×) |
| RAM + prefetch | ours | 4.5 (290×) | 10.7 (309×) | 21.0 (386×) | 4.7 (19×) | 12.3 (25×) | 66.6 (21×) |
| GPU | eager | 5.7 (230×) | 9.0 (365×) | 17.4 (465×) | 5.6 (16×) | 12.0 (26×) | 53.0 (26×) |
| GPU | ours | 2.6 (507×) | 7.3 (451×) | 12.8 (636×) | 4.1 (22×) | 7.3 (43×) | 31.4 (44×) |

How to read these tables:
- **Disk rows** are disk-bound (~1.5 GB/s; the dataset is larger than the page cache), so eager and ours tie and the differences are noise.
- **RAM + prefetch, batched rows** are bound by PCIe host-to-device bandwidth: about 26 GB/s, which puts the floor at ~2.6 s per epoch.
- **Where ours wins:** 1.4–1.7× for whole 1 and sub 16. Up to 1.7–1.8× when the data is already on the GPU.
- **`torch.compile` alone** was not timed in this pipeline. At these step sizes (1,000–20,000 tiles) the model on its own is about as fast with `torch.compile` alone as with ours (tables 1 and 2), so expect much of this gain from `torch.compile` alone; our kernels pull ahead from ~100k tiles per step.

### 5. Where the GPU time goes (1 × 262,144, GPU time only)

| | eager | best compile | flash | lower bound: read the input twice |
|---|---|---|---|---|
| bf16 | 9.13 ms (54 kernels) | 6.09 ms (41) | **4.11 ms** (47) | ≈ 2.1 ms |
| fp32 (TF32) | 17.06 ms (54) | 12.91 ms (44) | **8.36 ms** (41) | ≈ 4.2 ms |

About 70% of flash's time goes to the two cuBLAS GEMMs over the input features, and the forward GEMM already streams at ~77% of peak bandwidth. If the Triton kernels cost nothing, flash could be at most 1.96× (bf16) / 2.19× (fp32) faster than compile at this size.

Versions: torch 2.15, Triton 3.9, node-pinned jobs.

## Usage

```python
from flashabmil import FlashABMILEncoder
enc = FlashABMILEncoder(feature_dim=1536, attention_dim=128,
                        embed_mlp_hidden=[128], embed_mlp_dropout=[0.0]).cuda()
z = enc(features, mask)                               # (B, 128); bf16 / fp16 / fp32
z, a = enc(features, mask, return_attention_weights=True)
enc = FlashABMILEncoder.from_ahcore(ahcore_encoder)   # reuse an ahcore model / checkpoint
enc = torch.compile(enc)                              # fine; mode="reduce-overhead" for many small bags
```

Knobs (env): `FLASHABMIL_AUTOTUNE=0` (first-fit configs, no timing on first call),
`FLASHABMIL_POOL_DW=split` (low-memory backward), `FLASHABMIL_FAST_ACT=0` (exact tanh/sigmoid in
fp16/bf16).
Supported layout: the ahcore/Ilse gated ABMIL encoder — an embed MLP that ends in a Linear, then gated
attention (U, V of width d, w) on its output; pooled and gate widths ≤ 256 (`MAX_WIDTH`). Other layouts
(e.g. CLAM's `Attn_Net_Gated`, whose gate is narrower than the embedding) are not supported; unsupported
configs and forward hooks on the attention modules fall back to eager with a warning.
Results match eager PyTorch up to rounding (fp16/bf16 use a hardware tanh; `FLASHABMIL_FAST_ACT=0` for
exact formulas), not bit for bit.
Requirements: Linux, Ampere or newer CUDA GPU, torch ≥ 2.5, Triton ≥ 3.1. On Turing (RTX 20xx) the module
falls back to eager by default: current Triton generates no tensor-core code there and the kernels are
slower than eager (RTX 2080 Ti: 10× slower in fp16); `FLASHABMIL_ALLOW_PRE_AMPERE=1` forces them.
Activations other than ReLU (e.g. GELU) and dropout after the last hidden layer run, but skip the
ReLU fold; with them, bf16 `torch.compile` of the eager model can be faster (see PERF_LOG, real data).

## Layout
```
flashabmil/
├── pyproject.toml, LICENSE, NOTICE, CHANGELOG.md
├── src/flashabmil/
│   ├── module.py         # FlashABMILEncoder (falls back to the reference when unsupported)
│   ├── hybrid.py         # last-Linear fold, Linear+ReLU fold, autograd Functions
│   ├── ops.py            # torch.library custom ops (torch.compile support)
│   ├── kernels/pool.py   # gated-pool fwd / merge / bwd (+ low-memory dw) Triton kernels
│   ├── kernels/_dispatch.py  # config cache + autotuning, device queries, CUDA-graph GC guard
│   ├── reference.py      # plain-PyTorch reference (= ahcore + mask), functional fp64 oracle
│   └── params.py         # width limit, UnsupportedConfig
├── scripts/              # benchmark.py (timing/memory/numerics), breakdown.py (per-kernel GPU time),
│                         # tcga_throughput.py (real-data epochs), pool_sweep.py (config sweeps), ...
├── tests/                # see docs/TESTS.md
└── docs/                 # DESIGN.md, TESTS.md, PERF_LOG.md (every experiment), REFERENCES.md
```

## Quick start
```bash
pip install -e ".[dev]"                 # add ",ahcore" for the parity tests against ahcore (py>=3.11)
pytest -q -m "not slow"                 # GPU
TRITON_INTERPRET=1 pytest -q -m "not slow"   # no GPU (slow, small shapes)
python scripts/benchmark.py            # defaults: F=1536, hidden=[128], d=128; see --help
python scripts/breakdown.py --shape 1x262144   # per-kernel GPU time of one training step
```
