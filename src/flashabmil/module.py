"""FlashABMILEncoder: same parameters/state_dict as ahcore's ABMILEncoder; cuBLAS embedding plus fused
Triton gated-attention pooling (forward and backward). Falls back to the plain-PyTorch path for anything unsupported."""
from __future__ import annotations

import os
import warnings

import torch
from torch import nn

from .params import MAX_WIDTH, UnsupportedConfig
from .reference import ABMILEncoder


def _triton_usable(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


_WARNED = set()


def _warn_once(msg: str):
    if msg not in _WARNED:
        _WARNED.add(msg)
        warnings.warn(msg)


class FlashABMILEncoder(ABMILEncoder):
    @classmethod
    def from_ahcore(cls, enc) -> "FlashABMILEncoder":
        """Build from an ahcore ABMILEncoder (attention_top_k must be None) and copy its weights.
        Any embed_mlp activation is kept (the hybrid runs it in PyTorch; ReLU gets the fold)."""
        import copy
        if getattr(enc.attention, "top_k", None) is not None:
            raise UnsupportedConfig("attention_top_k is not supported")
        linears = [m for m in enc.embed_mlp if isinstance(m, nn.Linear)]
        acts = [m for m in enc.embed_mlp if not isinstance(m, (nn.Linear, nn.Dropout))]
        drops = [float(m.p) for m in enc.embed_mlp if isinstance(m, nn.Dropout)]
        hidden = [l.out_features for l in linears[:-1]] or None
        new = cls(linears[0].in_features, linears[-1].out_features, float(enc.attention.temperature),
                  hidden, drops or None, embed_mlp_activation=copy.deepcopy(acts[0]) if acts else None,
                  embed_mlp_bias=linears[0].bias is not None)
        new.load_state_dict(enc.state_dict())
        return new.to(next(enc.parameters()).device)

    def _run(self, features, mask):
        """(z, logits, lse) via the hybrid path (hybrid.py)."""
        from .hybrid import hybrid_forward
        return hybrid_forward(self, features, mask)

    def _check_hybrid(self):
        """The hybrid runs everything before the last Linear as plain PyTorch, so any activation /
        dropout / norm there is fine (ReLU right before it gets the folded fast path). Needs: the MLP
        ends in a Linear, and the pooled width hw and gate width d fit the kernels (<= MAX_WIDTH = 256, tested)."""
        mlp = self.embed_mlp
        if not isinstance(mlp[-1], nn.Linear):
            raise UnsupportedConfig(f"embed_mlp must end in nn.Linear, got {type(mlp[-1]).__name__}")
        hw = mlp[-1].in_features if len(mlp) > 1 else mlp[-1].out_features
        d = self.attention.U.out_features
        if hw > MAX_WIDTH or d > MAX_WIDTH:
            raise UnsupportedConfig(f"widths > {MAX_WIDTH} not supported (pooled width {hw}, gate width {d})")
        att = self.attention                        # these modules are never called on the fast path
        if any(m._forward_hooks or m._forward_pre_hooks for m in (att, att.U, att.V, att.w, mlp[-1])):
            raise UnsupportedConfig("forward hooks on the attention modules or the last embed Linear "
                                    "(use return_attention_weights=True for attention maps)")

    def _can_fuse(self, features) -> bool:
        if not _triton_usable(features):
            return False
        if (features.is_cuda and torch.cuda.get_device_capability(features.device)[0] < 8
                and os.environ.get("FLASHABMIL_ALLOW_PRE_AMPERE") != "1"):
            # Triton >= 3.8 emits no tensor-core MMA on Turing (sm_75): measured on an RTX 2080 Ti the
            # flash training step is 10x slower than eager in fp16 and 0.89x in fp32 (PERF_LOG).
            _warn_once("FlashABMILEncoder falling back to PyTorch on pre-Ampere GPUs (compute capability "
                       "< 8.0): the Triton kernels are slower than eager there with current Triton. Set "
                       "FLASHABMIL_ALLOW_PRE_AMPERE=1 to use them anyway.")
            return False
        if (features.dtype == torch.bfloat16 and features.is_cuda
                and torch.cuda.get_device_capability(features.device)[0] < 8):
            _warn_once("FlashABMILEncoder falling back to PyTorch: bf16 needs compute capability "
                       ">= 8.0 (Ampere+); use fp16 on this GPU")
            return False
        try:
            self._check_hybrid()
            return True
        except UnsupportedConfig as err:
            warnings.warn(f"FlashABMILEncoder falling back to PyTorch: {err}")
            return False

    def forward(self, features, mask=None, return_attention_weights: bool = False):
        if not self._can_fuse(features):
            return super().forward(features, mask, return_attention_weights)
        z, logits, lse = self._run(features, mask)
        if return_attention_weights:
            # written so gradients are finite: padded rows (logit -inf) and empty bags (lse -inf) -> 0
            lse_s = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
            a = torch.where(torch.isfinite(logits), torch.exp(logits - lse_s[:, None]), torch.zeros_like(logits))
            return z, a.to(z.dtype)[..., None]
        return z

    def get_attention_weights(self, features, mask=None):
        if not self._can_fuse(features):
            return super().get_attention_weights(features, mask)
        with torch.no_grad():
            _, a = self.forward(features, mask, return_attention_weights=True)
        return a

    def get_raw_attention_logits(self, features, mask=None):
        if not self._can_fuse(features):
            return super().get_raw_attention_logits(features, mask)
        with torch.no_grad():
            _, logits, _ = self._run(features, mask)
        return logits[..., None]
