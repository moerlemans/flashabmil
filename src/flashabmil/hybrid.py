"""Hybrid ABMIL: PyTorch (cuBLAS) for the embed MLP, one fused Triton op for gated attention pooling.

The last embed layer is purely linear and commutes with attention pooling (weights sum to 1):
    U e_i + bU = (U W_L) h_i + (U b_L + bU)          with h = input of the last layer
    z = sum_i a_i e_i = W_L (sum_i a_i h_i) + b_L
So everything up to the last Linear runs as plain PyTorch (cuBLAS GEMMs, ReLU, torch's own
dropout: same RNG stream as eager), the last Linear is folded into the gate weights (tiny matmuls,
differentiated by autograd), and the Triton op reads h exactly once (forward) and once (backward).
With a single embed layer there is nothing to fold: the op runs on e directly.

Host overhead matters (each op ~10-50 us of CPU): the fold is 4 ops (2 mm straight into the
transposed layout the kernel reads, 2 addmv), no padding/copies, and the op's forward is 2 launches.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import ops as _ops
from .kernels.pool import gated_pool_backward, gated_pool_forward


def _pool_fwd(h, mask, UcT, bU, VcT, bV, w, bw, inv_T):
    """Eager: the Python entry point (tests patch it). Under torch.compile: the opaque custom op."""
    if torch.compiler.is_compiling():
        return tuple(_ops.gated_pool_fwd(h, mask, UcT, bU, VcT, bV, w, bw, inv_T))
    return gated_pool_forward(h, mask, UcT, bU, VcT, bV, w, bw, inv_T)


def _pool_bwd(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, inv_T, ds_extra, relu):
    if torch.compiler.is_compiling():
        dh, dUcT, dVcT, sums, db1 = _ops.gated_pool_bwd(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV,
                                                        w, inv_T, ds_extra, relu)
        return dh, dUcT, dVcT, sums, (db1 if relu else None)
    return gated_pool_backward(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, inv_T,
                               ds_extra=ds_extra, relu=relu)


class GatedPoolFunction(torch.autograd.Function):
    """(h, mask, UcT, bU, VcT, bV, w, bw) -> pooled (B, hw), logits (B, N), lse (B,).
    UcT/VcT: (hw, d) contiguous; bU/bV/w: (d,); bw: (1,)."""

    @staticmethod
    def forward(ctx, h, mask, inv_T: float, UcT, bU, VcT, bV, w, bw):
        pooled, pooled32, logits, lse = _pool_fwd(h, mask, UcT, bU, VcT, bV, w, bw, inv_T)
        ctx.inv_T = inv_T
        ctx.save_for_backward(h, logits, lse, pooled32, UcT, bU, VcT, bV, w, bw)
        ctx.set_materialize_grads(False)
        return pooled, logits, lse

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gpool, glogits, glse):
        h, logits, lse, pooled32, UcT, bU, VcT, bV, w, bw = ctx.saved_tensors
        dh, gate_grads, _ = _pool_backward(ctx, h, logits, lse, pooled32, UcT, bU, VcT, bV, w, bw,
                                           gpool, glogits, glse, relu=False)
        return (dh if ctx.needs_input_grad[0] else None, None, None, *gate_grads)


def _pool_backward(ctx, h, logits, lse, pooled32, UcT, bU, VcT, bV, w, bw, gpool, glogits, glse, relu):
    """Shared backward of the gated pool. Returns dh, (dUc, dbU, dVc, dbV, dw, dbw), db1 (relu only)."""
    B, N, hw = h.shape
    d = UcT.shape[1]
    if gpool is None:
        gpool = torch.zeros(B, hw, dtype=h.dtype, device=h.device)
    ds_extra = None
    if glogits is not None or glse is not None:     # losses on logits / attention weights
        valid = torch.isfinite(logits)
        ds_extra = torch.zeros_like(logits)
        if glogits is not None:
            ds_extra = ds_extra + glogits.float()
        if glse is not None:
            lse_s = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
            a = torch.where(valid, torch.exp(logits - lse_s[:, None]), torch.zeros_like(logits))
            ds_extra = ds_extra + glse.float()[:, None] * a
        ds_extra = torch.where(valid, ds_extra, torch.zeros_like(ds_extra)).contiguous()
    dh, dUcT, dVcT, sums, db1 = _pool_bwd(h, logits, lse, pooled32, gpool, UcT, bU, VcT, bV, w, ctx.inv_T,
                                          ds_extra, relu)
    sums = sums.to(bU.dtype)                            # one cast for all bias/w grads
    return dh, (dUcT.to(UcT.dtype), sums[0, :d], dVcT.to(VcT.dtype), sums[1, :d], sums[2, :d],
                sums[3, :1].to(bw.dtype)), db1


class LinearReluGatedPoolFunction(torch.autograd.Function):
    """(x, W1, b1, mask, UcT, ...) -> h = relu(x W1^T + b1) -> gated pool, with h never seen by autograd.

    Forward: ReLU in the cuBLASLt GEMM epilogue (torch._addmm_activation), no separate ReLU kernel.
    Backward: the pool kernel applies the ReLU mask and reduces the bias gradient itself, so the
    only PyTorch work left is dW1 = dh1^T x (one GEMM) and dx = dh1 W1 (only if x needs a grad)."""

    @staticmethod
    def forward(ctx, x, W1, b1, mask, inv_T: float, UcT, bU, VcT, bV, w, bw):
        B, N, F_ = x.shape
        x2 = x.reshape(B * N, F_)
        if b1 is not None:
            h = torch._addmm_activation(b1, x2, W1.t())
        else:
            h = torch.mm(x2, W1.t()).clamp_min_(0)
        h = h.view(B, N, -1)
        pooled, pooled32, logits, lse = _pool_fwd(h, mask, UcT, bU, VcT, bV, w, bw, inv_T)
        ctx.inv_T = inv_T
        ctx.has_b1 = b1 is not None
        ctx.save_for_backward(x, W1, h, logits, lse, pooled32, UcT, bU, VcT, bV, w, bw)
        ctx.set_materialize_grads(False)
        return pooled, logits, lse

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gpool, glogits, glse):
        x, W1, h, logits, lse, pooled32, UcT, bU, VcT, bV, w, bw = ctx.saved_tensors
        dh1, gate_grads, db1 = _pool_backward(ctx, h, logits, lse, pooled32, UcT, bU, VcT, bV, w, bw,
                                              gpool, glogits, glse, relu=True)
        B, N, F_ = x.shape
        dh1 = dh1.reshape(B * N, -1)
        dW1 = dh1.t() @ x.reshape(B * N, F_) if ctx.needs_input_grad[1] else None
        dx = (dh1 @ W1).view(B, N, F_) if ctx.needs_input_grad[0] else None
        db1 = db1.to(W1.dtype) if ctx.has_b1 and ctx.needs_input_grad[2] else None
        return (dx, dW1, db1, None, None, *gate_grads)


def _fusable_tail(mlp):
    """Index i such that mlp[i] is a Linear followed by ReLU (and only identity dropouts) right
    before the last Linear, or None (then the plain path runs: e.g. dropout > 0 after that ReLU)."""
    mods = list(mlp)[:-1]
    while mods and isinstance(mods[-1], torch.nn.Dropout) and (mods[-1].p == 0.0 or not mods[-1].training):
        mods.pop()
    if (len(mods) >= 2 and type(mods[-1]) is torch.nn.ReLU and type(mods[-2]) is torch.nn.Linear
            and not any(m._forward_pre_hooks or m._forward_hooks for m in mods[-2:])):  # hooks run forward()
        return len(mods) - 2
    return None


def hybrid_forward(enc, features, mask):
    """enc: FlashABMILEncoder (ahcore layout). Returns z (B, d), logits (B, N), lse (B,)."""
    mlp, att = enc.embed_mlp, enc.attention
    U, V = att.U, att.V
    last = mlp[-1]
    if len(mlp) == 1:                               # single Linear: gate on e directly, nothing folded
        h = mlp(features)
        dt = h.dtype                                # under autocast h is fp16/bf16 while U, V stay fp32
        UcT, VcT = U.weight.t().to(dt).contiguous(), V.weight.t().to(dt).contiguous()
        bU = U.bias.to(dt) if U.bias is not None else None
        bV = V.bias.to(dt) if V.bias is not None else None
        last, i = None, None
    else:
        i = _fusable_tail(mlp)
        Wl = last.weight                            # (d, hw)
        UcT = torch.mm(Wl.t(), U.weight.t())        # (hw, d) = (U W_L)^T, the layout the kernel reads
        VcT = torch.mm(Wl.t(), V.weight.t())
        if last.bias is not None:
            bU = torch.addmv(U.bias, U.weight, last.bias)
            bV = torch.addmv(V.bias, V.weight, last.bias)
        else:
            bU, bV = U.bias, V.bias
    gate = (1.0 / float(att.temperature), UcT, bU, VcT, bV, att.w.weight.reshape(-1), att.w.bias)
    if i is not None:          # Linear+ReLU folded into the op (no h in autograd)
        x = mlp[:i](features) if i > 0 else features
        W1, b1 = mlp[i].weight, mlp[i].bias
        dev_t = x.device.type
        if torch.is_autocast_enabled(dev_t):        # _addmm_activation is not on autocast's cast list:
            dt = torch.get_autocast_dtype(dev_t)    # cast like nn.Linear would (grads flow back in fp32)
            x, W1 = x.to(dt), W1.to(dt)
            b1 = b1.to(dt) if b1 is not None else None
        pooled, logits, lse = LinearReluGatedPoolFunction.apply(x, W1, b1, mask, *gate)
    else:
        if last is not None:
            h = mlp[:-1](features)                  # every module before the last Linear
        if h.stride(-1) != 1:
            h = h.contiguous()
        pooled, logits, lse = GatedPoolFunction.apply(h, mask, *gate)
    if last is None:
        return pooled, logits, lse
    z = F.linear(pooled, last.weight, last.bias)
    if last.bias is not None and mask is not None:  # empty bag: eager gives z = sum(0 * e) = 0
        z = torch.where(torch.isfinite(lse)[:, None], z, torch.zeros_like(z))
    return z, logits, lse
