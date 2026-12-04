# Test plan

Run: `pytest -q` (GPU), `pytest -q -m "not slow"`, or with no GPU `TRITON_INTERPRET=1 pytest -q`
(the interpreter is selected automatically when CUDA is absent; shapes shrink).
`pytest --full` adds the exhaustive cartesian parity grid (configs × dtypes × shapes × masks);
run it on a big GPU before a release. Dropout is plain `nn.Dropout` (same RNG stream as eager).

Error contract (from cuDNN): with errors measured against an fp64 oracle,
`err_fused ≤ 2·err_eager + tol(dtype)·max|oracle|`.

| # | Test | File | Why |
|---|---|---|---|
| 1 | Reference == ahcore (outputs, attention weights, raw logits; shared state_dict) | test_reference | The reference is the ground truth, so it must match ahcore exactly |
| 2 | Reference: padded batch == individual bags; gradcheck in fp64 | test_reference | Validates the mask semantics of the reference itself |
| 3 | Fused forward parity, two axes: every config × dtype × mask at N=200 (each is a compiled specialization); edge shapes N = 1, 15, 64, 5k, 60k for two configs | test_fused_parity | Core correctness, tile edges, N < BLOCK_N, F not a multiple of BLOCK_K, split merge |
| 4 | Fused backward parity: all parameter grads + dX (same two axes; shapes up to 5k) | test_fused_parity | Core correctness of the hand-written backward |
| 4b | Every test config really takes the fused path | test_fused_parity | Parity tests can't pass via silent fallback |
| 5 | Padded batch == single bags (fused) | test_masking | Masking is invisible |
| 6 | Padding garbage doesn't leak | test_masking | Masked rows are never read and never contribute |
| 7 | Padded rows: attention = 0, sum(a) = 1, dX = 0 | test_masking | Forward and backward masking |
| 8 | Scattered mask + fully masked splits/tiles | test_masking | `safe` guard and merge with −∞ partials |
| 9 | Empty bag → zeros, no NaN | test_masking | Edge case |
| 10 | Dropout (incl. p = 1) matches eager exactly | test_api_and_robustness | Same RNG stream as `nn.Dropout` |
| 11 | state_dict keys identical; `from_ahcore` | test_api_and_robustness | Checkpoint compatibility |
| 12 | `get_attention_weights` / `get_raw_attention_logits` shapes and consistency | test_api_and_robustness | Heatmap/explainability code keeps working |
| 13 | Width > 256 / forward hooks → warning + eager fallback; any activation (GELU, SiLU) runs on flash; pre-Ampere → eager | test_api_and_robustness | Support boundaries |
| 14 | Bitwise run-to-run determinism (fwd + bwd) | test_api_and_robustness | No atomics; reproducible papers |
| 15 | Split-count invariance (n_split = 1 vs many) | test_api_and_robustness | Merge correctness |
| 16 | int64 indexing, B·N·F > 2³¹ (~9 GB, `slow`) | test_api_and_robustness | Overflow |
| 17 | Every gated-pool kernel config that fits is correct; autotune picks a fitting one | test_fused_parity | Autotune may pick any candidate |
| 18 | Low-memory backward (`FLASHABMIL_POOL_DW=split`) == default backward; falls back when no config fits | test_fused_parity | Opt-in path stays correct |
| 19 | Linear+ReLU fold: routing, eval dropout, empty bags, autocast | test_relu_fold | The fold changes which ops run |
| 20 | `torch.compile`: no graph breaks, parity in default / max-autotune / reduce-overhead, no recompile | test_compile | Custom-op integration |
| 21 | reduce-overhead with variable bag lengths and failing autotune candidates; GC paused during capture | test_compile | Regression for the CUDA-graph capture crash |

Later (not essential now):
- NaN-canary test: fill output and gradient buffers with NaN before launch, so any position the
  kernel fails to write shows up.
