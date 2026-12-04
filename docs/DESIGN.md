# flashabmil — design notes

## 0. Design (`hybrid.py`, `kernels/pool.py`)

Why: ~85% of the FLOPs are the first GEMM (F=1536 → h). A Triton kernel has to match cuBLAS on it to
break even, and in training e1 must be stored for the backward anyway, so fusing that GEMM saves almost
no traffic. The win from fusion is in
the many small 128-wide ops (gate, softmax, pooling and their backward), which eager and Inductor run as
separate kernels with N×128 round trips through memory.

How: the last embed layer is linear, and attention weights sum to 1, so it commutes with pooling:
$U e_i + b_U = (U W_L) h_i + (U b_L + b_U)$ and $z = W_L \sum_i a_i h_i + b_L$, with $h = e^{(L-1)}$ the input
of the last layer (for a single-layer MLP, $h = e$ and nothing is folded).
- Everything before the last Linear runs as plain PyTorch modules: cuBLAS GEMMs, ReLU and torch dropout
  (same RNG stream as eager).
- The folded gate weights $U_c = U W_L$, $V_c = V W_L$ are tiny matmuls; autograd differentiates them.
- `GatedPoolFunction` (one Triton kernel each way) reads h once in the forward (online softmax over
  tiles, split-N + fixed-order merge) and once in the backward. The gate is computed in output-column
  slices (`BLOCK_D`), so only (hw × BLOCK_D) weight tiles are dot operands and h stays in registers for
  pooling: no scratch memory, no barriers, fits 64 KB smem GPUs at hw=256.
- Backward writes dh (in h's dtype) and [dpu | dpv] (N × 2d); one cuBLAS GEMM gives dU_c, dV_c; bias/w
  grads are per-tile partials summed in fixed order (deterministic, no atomics).

## 1. Goal and scope

Fast training for ahcore's `ABMILEncoder` (ahcore 0.4.0, `models/encoders/abmil_encoder.py`
plus `models/layers/attention.py` and `models/layers/mlp.py`). It keeps the same parameters and
`state_dict`, so ahcore checkpoints load as they are.

| In scope | Out of scope |
|---|---|
| Any `embed_mlp` that ends in a Linear (any activation and dropout before it) | An embedding that ends in an activation (falls back to eager) |
| Pooled width and gate width ≤ 256 | Wider layers (falls back to eager) |
| Padding mask (B, N) bool, including arbitrary masks and empty bags | `attention_top_k` (`from_ahcore` raises `UnsupportedConfig`) |
| Temperature, all biases (`embed_mlp_bias` on/off) | Classifier head (stays in PyTorch) |
| Attention weights / raw logits API | |

## 2. Math (ahcore conventions, including its naming)

$$e^{(l)}=\mathrm{Drop}_{p_l}(\mathrm{ReLU}(e^{(l-1)}W_l^\top+b_l)),\ l<L;\qquad e^{(L)}=e^{(L-1)}W_L^\top+b_L,\quad e^{(0)}=x$$
$$t=\tanh(Ue+b_U),\ \sigma=\mathrm{sigmoid}(Ve+b_V),\ s_i=\frac{w^\top(t\odot\sigma)+b_w}{T},\ s_i=-\infty \text{ if masked}$$
$$a=\mathrm{softmax}(s),\qquad z=\sum_i a_i e^{(L)}_i$$

## 3. Lessons from prior art

**cuDNN fused Compressor** (gated-softmax pooling; the closest analogue):
- One forward kernel and one backward kernel replace ~39 forward and ~51 backward eager kernels.
  We aim for the same shape.
- fp32 throughout with one final bf16 rounding. Keep the fp32 accumulators.
- Per-column (max, denom, acc) triples merged in a fixed order through shared memory. This is
  the same online-softmax plus fixed-order merge used here, and it is why the result is deterministic.
- Their numerics contract is `err_fused ≤ err_eager·(1+1e-6) + 1e-4` against an fp64 oracle.
  Our tests use the same form.
- Gradient buffers are written in full with disjoint, atomic-free stores, and exact zeros go to
  positions that are never used, so buffers can start uninitialised. We do the same: padded rows
  are written as zeros.
- The only atomics are in one small gradient, and those make it non-deterministic. Our design has
  no atomics at all.
- They check alignment and contiguity on every call (storage-offset views can break alignment) and
  respect int32 limits. We use int64 offsets and assert that the last dimension is contiguous.
- For CUDA graphs: avoid host reads (pass sizes explicitly) and do the JIT before capture. The
  module is tested under CUDA-graph capture.
- Their test suite covers ragged batches, padding, NaN canaries for uninitialised buffers,
  determinism, graph capture and support boundaries. We have the same categories.
- Keeping a whole window in registers stops scaling beyond a point; register-bound kernels needed
  dedicated variants. For us this is the reason for the 256 width cap and for autotuning
  `BLOCK_N`, `BLOCK_D` and `num_warps`.

**Fused SwiGLU (Bit-ML):**
- Gate in the GEMM epilogue, with only the narrow output written to memory. This is our layer→gate
  step: `pu` and `pv` never leave the chip.
- Their backward is not fused: storing intermediates is generally more efficient for the backward.
  Same choice for the big GEMM: cuBLAS for its weight gradient; the small gate is recomputed instead.
- The main win was memory, with throughput around 95–98% of cuBLAS. torch.compile gave no gain over
  eager. Expect the same kind of result: the memory win is certain, the speed win depends on shapes.
  Always benchmark against `torch.compile`.

**Triton fused-attention tutorial / FlashAttention-2:** the template for the online softmax and the
pointer and `tl.dot` patterns. **Flash-Decoding:** the split-N plus merge pattern, which fits a
single query.

**FLA (flash-linear-attention) contribution flow:** reference → kernels → forward/backward parity →
benchmarks. That is the order used in this repo.

## 4. Hardware

- Triton lowers `tl.dot` to tensor-core MMA instructions (`mma.sync` on Ampere/Ada). Nothing here
  needs Hopper or Blackwell features (TMA, wgmma), and nothing is written in CUDA.
- bf16 tensor cores need compute capability ≥ 8.0. Check yours with
  `nvidia-smi --query-gpu=compute_cap --format=csv`.

| GPU | What you can do |
|---|---|
| RTX 30/40/50 laptop (cc 8.6 / 8.9 / 12.0) | Everything except large-N benchmarks and the int64 test (VRAM). Good dev box. |
| RTX 20 laptop (cc 7.5) | fp32 and fp16 paths only (no bf16 tensor cores). Correctness yes, bf16 benchmarks no. |
| GTX 16xx / older | Correctness via fp32 at best; prefer the interpreter. |
| No GPU | `TRITON_INTERPRET=1`: correctness only, small shapes, slow. |
| RTX A6000 (Ampere cc 8.6, 48 GB) | Realistic benchmarks (N up to ~10⁵ with F = 1536), the ~9 GB int64 test, autotuning. Matches the class of GPU many pathology labs train on. |

Speedups depend on the ratio of memory bandwidth to compute, so report benchmarks on the GPU you
actually train on. The A6000 is a good reference point; laptop numbers are for development only.

## 5. Possible next steps

1. **Packed varlen input** (`cu_seqlens`) as an alternative to padding and a mask.
2. **Top-k attention** (`attention_top_k`).
3. **Wider layers** (> 256), e.g. CLAM's 512-wide embedding.
