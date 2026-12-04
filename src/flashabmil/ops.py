"""torch.library custom ops around the gated-pool kernels, so torch.compile treats them as opaque.

Without this, Dynamo traces into the Python dispatcher (autotune timing, config cache, Triton
launch with data-dependent grids) and fails. As custom ops with fake (shape-only) implementations,
Dynamo/Inductor see one node per call; the autograd.Functions in hybrid.py call these ops, so
tracing the module under torch.compile works and the rest of the model is still compiled.

Outputs never alias inputs or each other (custom_op requirement): views are made contiguous.
"""
from __future__ import annotations

from typing import List, Optional

import torch

from .kernels import pool as _pool


@torch.library.custom_op("flashabmil::gated_pool_fwd", mutates_args=())
def gated_pool_fwd(h: torch.Tensor, mask: Optional[torch.Tensor], UcT: torch.Tensor, bU: torch.Tensor,
                   VcT: torch.Tensor, bV: torch.Tensor, w: torch.Tensor, bw: torch.Tensor,
                   inv_T: float) -> List[torch.Tensor]:
    pooled, pooled32, logits, lse = _pool.gated_pool_forward(h, mask, UcT, bU, VcT, bV, w, bw, inv_T)
    return [pooled, pooled32, logits, lse]


@gated_pool_fwd.register_fake
def _(h, mask, UcT, bU, VcT, bV, w, bw, inv_T):
    B, N, hw = h.shape
    f32 = dict(dtype=torch.float32, device=h.device)
    return [h.new_empty(B, hw), torch.empty(B, _pool.pad_pow2(hw), **f32),
            torch.empty(B, N, **f32), torch.empty(B, **f32)]


@torch.library.custom_op("flashabmil::gated_pool_bwd", mutates_args=())
def gated_pool_bwd(h: torch.Tensor, logits: torch.Tensor, lse: torch.Tensor, pooled32: torch.Tensor,
                   gpool: torch.Tensor, UcT: torch.Tensor, bU: torch.Tensor, VcT: torch.Tensor,
                   bV: torch.Tensor, w: torch.Tensor, inv_T: float, ds_extra: Optional[torch.Tensor],
                   relu: bool) -> List[torch.Tensor]:
    """Returns [dh, dUcT, dVcT, sums (4, DP), db1 ((hw,) if relu else (0,))], all fp32 except dh."""
    dh, dUcT, dVcT, sums, db1 = _pool.gated_pool_backward(h, logits, lse, pooled32, gpool, UcT, bU, VcT,
                                                         bV, w, inv_T, ds_extra=ds_extra, relu=relu)
    if db1 is None:
        db1 = torch.empty(0, dtype=torch.float32, device=h.device)
    return [dh, dUcT.contiguous(), dVcT.contiguous(), sums, db1.contiguous()]


@gated_pool_bwd.register_fake
def _(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, inv_T, ds_extra, relu):
    hw, d = UcT.shape
    f32 = dict(dtype=torch.float32, device=h.device)
    return [torch.empty_like(h), torch.empty(hw, d, **f32), torch.empty(hw, d, **f32),
            torch.empty(4, _pool.pad_pow2(d), **f32), torch.empty(hw if relu else 0, **f32)]
