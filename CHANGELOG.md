# Changelog

## Unreleased (0.1.0 candidate)
- cuBLAS embed MLP, last Linear folded into the gate, one fused Triton
  gated-pool op (forward + backward). Linear+ReLU before the last Linear folded too.
- Any embed-MLP activation (GELU, SiLU, ...) runs on flash; `from_ahcore` keeps it.
- `torch.compile` support (custom ops; no graph breaks; works with mode="reduce-overhead",
  including variable bag lengths: fixed a crash when an autotune candidate failed to fit).
- Knobs: `FLASHABMIL_AUTOTUNE`, `FLASHABMIL_POOL_DW=split` (low-memory backward),
  `FLASHABMIL_FAST_ACT`.
- Autocast-safe; fp32 / fp16 / bf16; padding masks; dropout; temperature.
- Tested: torch 2.5.1 / Triton 3.1, torch 2.14 / Triton 3.8, torch 2.15 / Triton 3.9;
  GPUs: RTX A6000 (sm_86), RTX 2080 Ti (sm_75), Quadro T1000 (sm_75).
- Benchmarks and every experiment (kept or not): docs/PERF_LOG.md.
