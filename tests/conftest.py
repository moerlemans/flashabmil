import os

import pytest
import torch

# Without a GPU, run kernels through Triton's CPU interpreter (slow: keep shapes small).
# Must be set before triton is imported.
if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
# Autotuning times every candidate config per specialization (~10x the compiles); the parity tests
# use the first-fit default and test_every_candidate_config covers the other configs explicitly.
os.environ.setdefault("FLASHABMIL_AUTOTUNE", "0")
# The module falls back to eager on pre-Ampere GPUs by default (slow Triton codegen there); the
# tests must exercise the kernels on every GPU, so opt in (test_pre_ampere_fallback checks the default).
os.environ.setdefault("FLASHABMIL_ALLOW_PRE_AMPERE", "1")

from flashabmil import ABMILEncoder, FlashABMILEncoder  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ON_GPU = DEVICE == "cuda"
BF16_OK = ON_GPU and torch.cuda.get_device_capability()[0] >= 8   # Triton bf16 dot needs sm_80+

gpu_only = pytest.mark.skipif(not ON_GPU, reason="needs CUDA")
slow = pytest.mark.slow
full = pytest.mark.full     # exhaustive grids: only with `pytest --full`


def pytest_addoption(parser):
    parser.addoption("--full", action="store_true", help="also run the exhaustive parity grid")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--full"):
        return
    dropped = [i for i in items if "full" in i.keywords]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = [i for i in items if "full" not in i.keywords]

# (feature_dim, hidden, dropout, attention_dim, bias, temperature)
CONFIGS = [
    (64, None, None, 32, True, 1.0),            # single linear, no ReLU
    (100, [64], [0.0], 64, True, 0.5),          # F not a multiple of BLOCK_K, T != 1
    (128, [128, 64], None, 128, False, 1.0),    # no bias, no dropout modules
    (96, [256], [0.0], 256, True, 2.0),         # max width
    (64, [48], None, 40, True, 1.0),            # non-power-of-two widths (padding path)
]
if ON_GPU:
    CONFIGS += [(1536, [256], [0.0], 128, True, 1.0), (1024, [256, 128], [0.0, 0.0], 128, True, 1.0)]


def make_pair(cfg, dtype=torch.float32, seed=0):
    F_, hidden, dropout, d, bias, T = cfg
    torch.manual_seed(seed)
    ref = ABMILEncoder(F_, d, T, hidden, dropout, embed_mlp_bias=bias).to(DEVICE)
    fused = FlashABMILEncoder(F_, d, T, hidden, dropout, embed_mlp_bias=bias).to(DEVICE)
    fused.load_state_dict(ref.state_dict())
    oracle = ABMILEncoder(F_, d, T, hidden, dropout, embed_mlp_bias=bias).double()
    oracle.load_state_dict(ref.state_dict())
    return ref.to(dtype), fused.to(dtype), oracle


def make_bags(B, N, F_, dtype=torch.float32, ragged=False, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, F_, generator=g)
    mask = None
    if ragged:
        lens = torch.randint(1, N + 1, (B,), generator=g)
        lens[0] = N
        mask = torch.arange(N)[None, :] < lens[:, None]
    return x.to(DEVICE, dtype), (mask.to(DEVICE) if mask is not None else None)


def tol(dtype):
    # fp32: tl.dot follows torch's TF32 switch (IEEE by default); the tolerance also covers TF32 runs
    return {torch.float32: 2e-3, torch.bfloat16: 3e-2, torch.float16: 1e-2}[dtype]


def assert_close_vs_oracle(fused_out, eager_out, oracle_out, dtype, factor=2.0):
    """cuDNN-style contract: fused error vs fp64 oracle <= factor * eager error + atol."""
    o = oracle_out.detach().cpu().double()
    ef = (fused_out.detach().cpu().double() - o).abs().max().item()
    ee = (eager_out.detach().cpu().double() - o).abs().max().item()
    atol = tol(dtype) * max(1.0, o.abs().max().item())
    assert ef <= factor * ee + atol, f"fused err {ef:.3e} vs eager err {ee:.3e} (atol {atol:.1e})"
