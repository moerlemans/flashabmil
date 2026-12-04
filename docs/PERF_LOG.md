# Performance log

One change per entry. Correctness gate before "kept": `pytest -m "not slow"` green (fp32/fp16 parity vs
eager + fp64 oracle). Times are medians; GPU, dtype and shape are given per entry. Ceilings come from
a per-kernel roofline model (since removed).

Model config unless noted: F=1536, hidden [128], d=128 (UNI2 / TCGA-BRCA setup). Shapes: 16×1000
(training batch), 1×40000 (whole slide).

| # | Date | Change | Hypothesis | GPU / dtype / shape | Before → after | Verdict |
|---|---|---|---|---|---|---|
| 1 | 11-16 | Sliced variant + smem pre-filter (H×H weights in BLOCK_H slices, activations via L2 scratch) | Needed to compile at all for H≥128 on ≤100 KB smem GPUs | T1000 | did not compile → compiles | kept (correctness, not speed) |
| 2 | 11-16 | More programs (split-N target 2·SMs → up to 1000·SMs) | Low occupancy (32 CTAs on 14 SMs) | T1000 fp32 16×1000 fwd kernel | 21.8 → 17.3 ms | minor; not applied (superseded by #3/#4) |
| 3 | 11-16 | Pre-transposed packed weights (contiguous (K,N) B-operands) | Strided weight reads uncoalesced: microbench 3.1 vs 14.2 ms | T1000 fp32 16×1000 fwd / bwd kernel (best cfg) | 13.8 → 6.0 ms / 2.4 → 1.04 ms | **kept** |
| 4 | 11-16 | Autotune: time all fitting candidates, cache fastest per (dtype, H, shape bucket) | First-fit default was 1.4× (fwd) / 11× (bwd) slower than best | T1000 fp32 16×1000 bwd kernel | 11.4 → ~1.0 ms (default → best) | **kept** |
| 5 | 11-16 | Cache packed weights on the module (key: data_ptr + _version) | ~15 small launches per call of host overhead | — | not measured yet | made opt-in (correctness: `.data` writes bypass it) |
| 6 | 11-16 | **Hybrid design** (cuBLAS embed MLP, last Linear folded into the gate, one Triton gated-pool op fwd+bwd) | Model: training ceiling 0.65× → 1.8× vs compile on A6000 bf16 | T1000 | correctness: 298 tests green; speed: A6000 pending | **kept, default** |
| 7 | 11-16 | **A6000 baseline of #6** (job 20716, torch 2.15 / Triton 3.9; TF32 on for all) | — | A6000 bf16 / fp32, training step | fp32: flash vs best compile 0.70× (40k rows) → 1.11× (80k) → **1.27× (100k)**; vs eager up to 1.68×. bf16: 0.27–0.71× (all shapes) | flash time flat across sizes ⇒ host-bound: 122 launches/step, 6.4 ms CPU vs 0.64 ms GPU (16×1000 bf16) |
| 8 | 11-16 | Remove host overhead: no padded weight copies (mask in kernel), fold = 4 ops, Triton merge kernel, in-kernel pooled·dP, dh reuses UT tile via `tl.trans`, one reduction for bias/w grads | 122 → ~35 launches; host time ≈ eager | T1000 fp32 1×64 (host-bound probe) | launches/step 122 → **40** (eager 43); fwd host 2284 → 966 µs (eager 701) | kept; A6000 re-run pending |
| 9 | 11-16 | Skip identity dropout (p=0) before the pool op | the 0.22 ms "launch kernel" was dropout | T1000 kernel count | 53 → 53 kernels: torch already skips p=0; that kernel is ReLU fwd | dropped |
| 10 | 11-16 | **Fold Linear+ReLU before the last Linear into the op**: ReLU in the cuBLASLt epilogue (`_addmm_activation`), ReLU mask + db1 column sums inside pool bwd (`RELU` constexpr) | breakdown: ReLU fwd 0.22 + ReLU bwd 0.34 + db1 reduce 0.27 ms of 5.55 ms GPU | A6000 bf16 / fp32, 1×262144 train step (job 20820) | GPU 5.55 → **4.84 ms** (bf16), 11.04 → 10.01 (fp32); wall flash/compile bf16 5.12/7.00 → **1.37×** (was 1.22×), 1M tiles 1.35×; fp32 10.18/14.91 → **1.46×** (was ~1.24×); vs eager 2.08× / 1.96× | **kept**. fp32 pool bwd 1.79 → 2.27 ms (mask read in acc layout: review's predicted cost) → E11 |
| 11a | 11-16 | Add sweep winners to the pool candidate lists (`scripts/pool_sweep.py`, ~80 configs): fwd BLOCK_N=128 (4/8 warps, BLOCK_D 16/32), bwd BLOCK_N=32/BLOCK_D=64/8 warps | fp32 bwd+RELU best 1.65 vs 2.24 ms for the best listed config | A6000 (job 20978; earlier runs were on another A6000 node, ~12% slower: compare ratios) | in-step fp32 pool bwd 2.27 → **1.54 ms**, bf16 fwd 0.32 → 0.27. vs best compile: 262k bf16 1.37 → 1.39×, fp32 1.46 → **1.53×**; 32×40k bf16 1.35 → 1.36× (ragged 1.39×), fp32 1.43 → **1.55×**; vs eager ≈ 2.0–2.1× everywhere | **kept** |
| 11b | 11-16 | Split pool bwd: dh-only kernel + slice-parallel dw kernel recomputing the gate (no DPUV buffer, no DPUV^T h GEMM) | roofline estimate: 0.985 → ~0.74 ms | A6000 bf16 / fp32 1×262144 (job 21074, breakdown A/B) | bf16: bwd 0.650 + GEMM 0.294 = 0.944 → bwd 0.536 + dw **0.589** = 1.125 ms (GPU step 4.19 → 4.40); fp32: 1.56 + 0.79 → 1.42 + 1.42 (8.28 → 8.83) | **lost; default back to GEMM** (`FLASHABMIL_POOL_DW=split` opt-in). Static: split bwd still 255 regs + spills (no room for BLOCK_N=64), dw kernel 234 regs → low occupancy. One bounded config sweep (`pool_sweep.py --split`) before dropping the line |
| 11b' | 11-16 | Same split path, end-to-end bench (job 21074) | — | A6000 train step | time: bf16 262k 4.50 → 4.68 ms (1.33× vs compile), 32×40k 21.3 → 22.1; fp32 8.51 → 9.24. **Memory: bf16 262k 309 → 182 MiB, 32×40k 1416 → 795 MiB** (eager 2500, compile 2036), fp32 32×40k 2667 → 1422 | kept as opt-in **low-memory mode** (`FLASHABMIL_POOL_DW=split`): −44% activation memory for +4–8% time |
| 11b'' | 11-17 | Bounded split sweep (`pool_sweep.py --split`, 108 dw configs incl. OCC) | tuning closes the gap? | A6000 bf16 1×262144 (job 21125) | best split 0.424 + 0.623 = 1.048 ms vs gemm path 1.007 ms | **line closed**: split stays opt-in low-memory mode only |
| 12 | 11-17 | Hardware `tanh.approx.f32` for the gate in fp16/bf16 (sigmoid = 0.5·tanh(x/2)+0.5): 2 MUFU instead of 4 per gate element | SFU-bound part of the pool kernels | A6000 bf16 (job 21125) | GPU step 4.19 → **4.08 ms** (pool bwd 0.650 → 0.571, fwd 0.276 → 0.256); wall 262k 4.50 → 4.46 ms (**1.40×** vs compile, 2.09× vs eager); 32×40k 21.3 → **20.9 ms** (1.39×, ragged 1.43×; 2.09× vs eager) | **kept** (fp32 unchanged: exact formulas) |

## Checkpoint 11-17 (review)
Verdict: **stop kernel micro-optimisation** (E12 ≈ 1% wall; remaining ceiling ~1.5× vs compile is set by the
layer-1 cuBLAS GEMMs at bandwidth floor). Next, in order: (1) the common 16×1000 training shape (bf16/fp32,
ragged) re-measured after #8–#12, node logged; (2) torch.compile compatibility (custom op + tests);
(3) GELU support (common in real configs); (4) packaging pass with honest README numbers. Top-k and a real-data
TCGA demo come later. All jobs from 21074 on run on the same A6000 node.

## Small loads + flash inside torch.compile (job 21164, bf16 train step ms)
| shape | eager | best compile | flash | flash + compile(reduce-overhead) | notes |
|---|---|---|---|---|---|
| 16×1000 | 3.55 | 1.57 (reduce-overhead) | 3.54 | **1.55** | host-bound: flash alone = eager; with CUDA graphs ties best compile |
| 16×1000 ragged | 3.96 | 1.61 (reduce-overhead) | 3.86 | **1.61** | idem |
| 64×1000 | 3.83 | 2.23 (max-autotune) | 3.72 | **2.06** (1.08×) | |
| 64×1000 ragged | 3.32 | 1.80 (max-autotune) | 2.82 | 1.85 | |
| 1×262144 | 9.23 | 6.28 | **4.44** (1.41×) | 6.73 | reduce-overhead copies the 805 MB input into the graph's static buffer every step |
| 32×40000 | 43.7 | 29.1 | **20.9** (1.39×) | 32.2 | idem (3.9 GB copy); compile itself in that mode: 46.5 |
fp32: 1×262144 flash 8.56 vs 13.07 (1.53×), 32×40000 39.7 vs 61.8 (1.56×), 64×1000 ragged 2.72 vs 3.64 (1.34×).
flash + compile(default) ≈ flash everywhere (no gain, no loss). Advice: big bags → plain flash (or compile default);
many small bags → torch.compile(model, mode="reduce-overhead") with flash inside.
- 11-17: one-off `corrupted size vs. prev_size` at interpreter exit in a local probe (T1000/WSL, after a flash GELU run with varying N); not reproduced in 6 reruns (same script and variants). Watch for it on the cluster. Variable-N training: first-seen shape buckets autotune + compile once (seconds each); steady state is fine (amortised over epochs).
- 11-17: Turing (rtx2080ti) run submitted (job 21189); real-data TCGA throughput demo (scripts/tcga_throughput.py) submitted (job 21202).

## RTX 2080 Ti (Turing sm_75, job 21189, torch 2.15 / Triton 3.9), train step ms
| shape | dtype | eager | best compile | flash | flash vs eager |
|---|---|---|---|---|---|
| 1×262144 | fp16 | 12.2 | 10.2 | **123.1** | 0.10× |
| 16×1000 | fp16 | 6.3 | 3.1 (reduce-overhead) | 10.9 | 0.57× |
| 1×262144 | fp32 | 37.5 | 33.4 | 41.9 | 0.89× |
| 16×1000 | fp32 | 7.7 | 3.9 (reduce-overhead) | 7.6 | 1.02× |
32×40000 OOMs on 11 GB for every implementation. Cause: Triton ≥ 3.8 emits no tensor-core MMA on sm_75
(+ pool bwd register spills). **Decision: eager fallback on compute capability < 8 by default**
(`FLASHABMIL_ALLOW_PRE_AMPERE=1` opts in). TODO: try Triton 3.1 (last known Turing MMA) on the 2080 Ti.

## Real data, GPU-resident (job 21224): 128 TCGA-BRCA slides, a real-world config (GELU + dropout 0.1, head -> 25,786), epoch s
| regime | dtype | eager | best compile | flash | flash+compile(default) | peak MiB eager / compile / flash |
|---|---|---|---|---|---|---|
| whole slide (B=4, padded) | fp32 | 0.360 | 0.288 | 0.249 | **0.234** (1.23× vs compile, 1.54× vs eager) | 2116 / 1925 / 2899 |
| whole slide (B=4, padded) | bf16 | 0.244 | **0.150** | 0.238 | 0.206 (0.73× vs compile) | 1097 / 986 / 958 |
| 16×1000 | fp32 | 0.062 | 0.025 | 0.064 | 0.025 (reduce-overhead) | ~350–400 |
| 16×1000 | bf16 | 0.050 | 0.023 | 0.066 | 0.026 (reduce-overhead) | ~185 |
Host-resident (job 21202): every implementation ties (input-bound). Findings: with GELU + dropout the
Linear+ReLU fold does not apply, so flash runs GELU/dropout as separate eager kernels while Inductor fuses
them -> in bf16 compile beats flash on this real-world config; fp32 flash+compile still wins 1.23×.
fp32 flash peak memory above eager here: to investigate (GELU plain path saves h twice? fp32 DPUV buffer).

## Real-world config, encoder only (jobs 21228/21229, 4×49152 ragged, GPU ms per training step)
| config | dtype | eager | compile (max-autotune) | flash | flash vs compile | flash vs eager |
|---|---|---|---|---|---|---|
| GELU + dropout 0.1 | bf16 | 7.32 | 5.00 | **4.06** | 1.23× | 1.80× |
| GELU + dropout 0.1 | fp32 | 13.56 | 9.90 | **7.96** | 1.24× | 1.70× |
| ReLU, no dropout | bf16 | 6.92 | 4.74 | **3.11** | 1.52× | 2.23× |
| ReLU, no dropout | fp32 | 12.90 | 9.78 | **6.45** | 1.52× | 2.00× |
GELU + dropout costs flash ~0.95 ms (separate GELU fwd/bwd + dropout kernels; the ReLU fold does not apply).
**Open:** the GPU-resident TCGA epoch times (job 21224) don't match these GPU times (bf16 whole-slide:
compile 0.150 s vs flash 0.238 s / flash+compile 0.206 s, while flash's encoder GPU time is lower). Local
host-overhead check: flash forward ~0.2 ms more CPU than eager per call, not enough to explain it.
Suspects: only 3 timed epochs of 32 steps (noise), dynamic-shape compile of the whole model incl. the
25,786-wide head, flash's per-call autotune-key lookups under varying N. Not chased further here; next step would be breakdown.py on the full Model (encoder + head + AdamW + clip).
- Rerun with 10 timed epochs (job 21232, bf16 whole slide, GPU-resident): eager 0.235 s, **flash 0.186** (earlier 0.238 was noise), flash+compile 0.203, compile 0.147. Flash beats eager by 1.26× on real data; compile of the whole model still wins by ~1.2 ms/step, not explained by the encoder GPU times (flash encoder 1.23× faster than compile's). Next: breakdown of the full Model step (encoder + head + loss + AdamW + clip) to find it.

## Real data, bucketed whole slides (job 21236, GPU-resident, length padded to ×8192, 6 epochs), epoch s
| dtype | eager | compile (max-autotune) | compile (reduce-overhead) | flash | flash+compile(default) | peak MiB eager / compile / flash |
|---|---|---|---|---|---|---|
| bf16 | 0.221 | 0.163 | 0.205 | 0.174 | **0.159** (1.03× vs compile, 1.39× vs eager) | 1255 / 1137 / 1100 |
| fp32 | 0.397 | 0.317 | 0.395 | 0.272 | **0.256** (1.24× vs compile, 1.55× vs eager) | 2443 / 2220 / **4572** |
Full-model GPU breakdown (job 21234, 4×30000, real-world config): flash 2.74 / compile 3.32 / eager 4.73 ms bf16,
5.38 / 6.57 / 8.97 ms fp32 — ~100 launches per step make eager-mode steps CPU-bound on these nodes, hence
flash's wall-time gain is smaller than its GPU-time gain unless compiled.

**Open bugs (found here, not yet reproduced locally):**
1. flash inside `torch.compile(mode="reduce-overhead")` on bucketed variable-length batches crashes:
   `Triton Error [CUDA]: operation not permitted when stream is capturing` (a Triton kernel load / launch
   during CUDA-graph capture), then `cudaStreamCaptureStatusInvalidated`. Works at fixed shapes (tests,
   16×1000, 64×1000 benchmarks). Suspect: a kernel/config first used during capture rather than warmup.
2. fp32 + GELU + dropout (plain hybrid path), whole slides: flash peak memory 4.6 GB vs eager 2.4 GB
   (bf16 is lower than eager). Suspect: fp32 DPUV / dh buffers + saved h on the plain path, or autotune
   temporaries; needs a memory snapshot.
- Open bug 2 downgraded: local per-step peak (4×16384 fp32, after warmup, above baseline) is LOWER for flash: GELU+dropout 179 vs 296 MiB eager, GELU 172 vs 288, ReLU 140 vs 256. The demo's 4.6 GB fp32 peak is likely an artifact (autotune temporaries on first-seen shapes / fragmentation across varying batch shapes), not a per-step regression. Check with torch.cuda.memory snapshots if it matters.
- Repro plan for bug 1: run flash inside reduce-overhead on bucketed batches with `TORCH_LOGS=cudagraphs`, log `_CHOSEN` misses and new Triton compilations; likely causes are an autotune cache miss during capture (`run_with_fallback` → `_time_ms`) or a new Triton integer specialization (N / chunk / n_split / n_tiles divisibility, `BLOCK_S`) first used inside capture. Candidate fixes: refuse to autotune while capturing; `do_not_specialize` on those args (needs a perf check).

## Bug 1 fixed (11-17): flash inside reduce-overhead
- Reproduced locally (T1000, fp32, hidden 128, even at a fixed shape): "storage data ptrs are not
  allocated in pool" in the backward cudagraph warmup. Trigger: an autotune candidate raising
  OutOfResources (hidden 128 bwd 64x32 does not fit 64 KB smem). Cause: `run_with_fallback` kept
  `err = e`; the traceback references the frame holding `err`, so the cycle kept the failed launch's
  buffers alive until a later GC pass freed them inside a CUDA-graph warmup / capture. The A6000 log of
  job 21236 shows the same mechanism: `CompiledKernel.__del__` -> `unload_module` during capture
  ("operation not permitted when stream is capturing"), i.e. a GC pass during capture.
- Fix (339563a): keep the exception without its traceback; skip autotune timing while capturing.
  Regression test: failing candidates injected under reduce-overhead with variable bag lengths (fails
  before the fix, passes after). tcga_throughput.py also calls gc.collect() after dynamo.reset so a
  previous model's kernels are not collected during the next model's capture.
- A6000 check: job 21280 (library fix only) still crashed: `CompiledKernel.__del__` -> `unload_module`
  during capture, i.e. a dead Triton kernel (most likely a previous model's Inductor kernels after
  `dynamo.reset`) collected by a GC pass inside our op's recording. torch 2.15 no longer gc.collect()s
  before capture (`torch.compiler.config.force_cudagraph_gc`). Job 21308 (benchmark gc.collect() after
  reset): flash inside reduce-overhead now runs. Bucketed whole slides, epoch s:

  | dtype | eager | compile max-autotune | compile reduce-overhead | flash | flash+compile default | flash+compile reduce-overhead |
  |---|---|---|---|---|---|---|
  | bf16 | 0.221 | 0.162 | 0.204 | 0.185 | **0.141** | 0.166 |
  | fp32 | 0.396 | 0.317 | 0.394 | 0.273 | **0.256** | 0.332 |

  reduce-overhead is the wrong mode for whole slides (CUDA graphs copy the big input each step), as
  expected; flash+compile(default) stays best: 1.15x / 1.24x vs best compile, 1.57x / 1.55x vs eager.
- Library guard (cca0337): our ops pause cyclic GC while a stream is capturing; job 21315 runs the
  benchmark without its gc.collect() to check that the guard alone suffices.
- Job 21315 (TCGA_NO_GC=1, library guard only): flash inside reduce-overhead runs in bf16 and fp32 ->
  **bug 1 closed**. Numbers: bf16 eager 0.213 / compile 0.163 / flash 0.149 / flash+compile 0.160 /
  flash+compile(ro) 0.166; fp32 0.396 / 0.317 / 0.272 / 0.256 / 0.331. fp32 is stable across jobs
  21236/21280/21308/21315 (flash+compile 0.256 every time, 1.24x vs compile, 1.55x vs eager); bf16
  whole-slide epochs vary ~±10% between jobs (flash 0.149-0.185, flash+compile 0.141-0.160), so the
  bf16 gain vs compile is ~1.0-1.15x, vs eager ~1.35-1.5x.

## Report dataset (11-17, job 21402, commit bda633c = current kernels), training step ms, 1 bag
| tiles | bf16 eager / best compile / flash | bf16 vs compile | fp32 eager / best compile / flash | fp32 vs compile |
|---|---|---|---|---|
| 16k | 3.49 / 2.02 / 3.53 | 0.57× | 2.26 / 1.39 / 2.10 | 0.66× |
| 65k | 3.80 / 2.18 / 3.58 | 0.61× | 4.93 / 3.84 / 2.74 | 1.40× |
| 131k | 4.75 / 3.26 / 2.37 | 1.37× | 9.00 / 7.06 / 4.62 | 1.53× |
| 262k | 9.30 / 6.25 / 4.43 | 1.41× | 17.2 / 13.1 / 8.63 | 1.51× |
| 1M | 35.5 / 23.9 / 17.2 | 1.39× | 67.1 / 51.2 / 32.1 | 1.59× |
| 2M | 73.1 / 47.5 / 36.0 | 1.32× | 136 / 103 / 72.5 | 1.43× |
| 4M | 147 / 94.8 / 79.8 | 1.19× | 274 / 214 / 148 | 1.44× |
Best compile = max-autotune-no-cudagraphs almost everywhere. GPU breakdown 1x262144: bf16 eager 9.13 ms
(54 kernels) / compile 6.09 (41) / flash 4.11 (47); fp32 17.06 / 12.91 / 8.36.
- 4M dip (jobs 21446/21447, bf16 GPU breakdown): 2M -> 4M flash GEMMs 26.7 -> 55.3 ms (linear) but pool bwd
  6.8 -> 19.0 ms (2.8x); low-memory split backward is faster at 4M (72.7 vs 78.2 ms). Cause not pinned down
  (suspects: the 4 GB fp32 DPUV buffer, or the config autotuned for the 4M bucket). Outside realistic recipes.
- Real data with ReLU, no embed dropout (job 21485, 128 slides, bucket 8192, 10 timed epochs), epoch s:
  bf16 eager 0.236 / compile 0.158 (max-autotune) / flash 0.180 / flash+compile 0.157 (default), 0.154 (reduce-overhead)
  -> 1.03x vs compile, 1.53x vs eager; fp32 0.381 / 0.317 / 0.237 / 0.235 -> **1.35x vs compile, 1.62x vs eager**
  (GELU+dropout version: 1.24x). bf16 ties because the ~76k-tile step is CPU-bound (~3 ms GPU vs 4.9 ms step).
  flash inside reduce-overhead now runs on bucketed real data (bug 1 fix confirmed).

## ahcore classifier on real data, realistic input pipelines (jobs 24522, 24546, 24551; 16 CPUs / 120 GB)
Public ahcore 0.4 `ABMIL` (1 output, BCE, random labels, ReLU, no dropout) vs the same model with
`FlashABMILEncoder.from_ahcore`; full TCGA-BRCA UNI2 (1,106 slides, 134 GB on disk, 67 GB as fp16).
- Pipeline alone (scripts/loader_tune.py): disk DataLoader 31 bags/s (sub) / 12.5 slides/s (whole), disk-bound
  (~1.5 GB/s; 134 GB exceeds page cache) for every worker count / mmap setting; pinned RAM buffer 3,800 bags/s /
  427 slides/s. Model needs ~6,000 bags/s / ~250 slides/s -> disk loader: all impls identical (~88 s/epoch whole).
- Pinned-RAM pipeline (ahcore_cls_bench.py --data ram), ms/step eager -> best flash+compile:
  bf16: sub:16 7.84->4.38 (1.79x), sub:64 12.7->13.1 (0.97x), sub:128 26.6->26.6 (1.00x), whole:1 7.69->5.01 (1.53x),
        whole:4 16.0->13.2 (1.22x), whole:16 67.0->54.8 (1.22x)
  fp32: sub:16 6.74->4.57 (1.47x), sub:64 14.1->13.1 (1.08x), sub:128 29.5->26.2 (1.13x), whole:1 4.35->4.34 (1.00x),
        whole:4 21.6->16.4 (1.32x), whole:16 92.7->69.4 (1.34x)
  sub:64/128 bound by the single gather thread; whole slides pay a serialized H2D copy (same stream). fp32 whole:1
  eager (4.35) < bf16 eager (7.69) is unexplained (shared node; noise or CPU-bound autocast).
- GPU-resident upper bound (128 slides, job 24522): 1.2-2.5x, whole:16 1.69x fp32 / 1.74x bf16.
- Side-stream prefetch + 6 gather threads (`--data ram-prefetch`, job 24748, same job re-ran `ram`), ms/step eager -> best flash+compile:
  bf16: sub:16 7.41->5.32 (1.39x), sub:64 12.6->11.1 (1.13x), sub:128 23.1->21.5 (1.07x), whole:1 7.93->4.70 (1.69x),
        whole:4 11.1->11.0 (1.01x), whole:16 49.2->46.4 (1.06x)
  fp32: sub:16 6.19->4.50 (1.38x), sub:64 12.4->10.7 (1.16x), sub:128 22.8->21.0 (1.08x), whole:1 6.45->4.65 (1.39x),
        whole:4 14.0->12.3 (1.14x), whole:16 76.8->66.6 (1.15x)
  Prefetch mostly speeds up eager (whole:16 bf16 67.5->49.2). Batched steps are now PCIe-bound: an epoch streams
  67 GB fp16; flash whole:16 bf16 epoch 3.20 s = 21 GB/s vs ~26 GB/s measured H2D (loader_tune whole:1) -> floor ~2.6 s.
  `ram` re-run reproduces job 24551 within ~5% except fp32 whole:1 eager (4.35 -> 6.27): the earlier value was noise.
- Disk DataLoader with the model, full dataset (job 24787; 15 workers, full reads, 1 timed epoch), ms/step eager / flash+compile:
  bf16 sub:16 916/1220, sub:64 2780/2641, sub:128 7580/6363, whole:1 83.8/81.5, whole:4 286/310, whole:16 1262/1368
  fp32 sub:16 1304/1210, sub:64 3298/2382, sub:128 8107/8161, whole:1 89.6/86.3, whole:4 311/293, whole:16 1373/1296
  Disk-bound (~90 s/epoch whole, sub reads a full 121 MB file per 1000-tile bag); eager vs flash differences are noise.
  RAM pipeline vs this baseline: 11-26x (whole), 110-390x (sub).
