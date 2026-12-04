"""E10: the Linear+ReLU before the last Linear is folded into the gated-pool op
(LinearReluGatedPoolFunction). Routing, autocast, eval-mode dropout and empty bags, vs eager."""
import pytest
import torch

import flashabmil.hybrid as hy
from conftest import BF16_OK, DEVICE, gpu_only, make_bags
from flashabmil import ABMILEncoder, FlashABMILEncoder


def pair(hidden, dropout, bias=True, F_=64, d=32, seed=0):
    torch.manual_seed(seed)
    ref = ABMILEncoder(F_, d, 1.0, hidden, dropout, embed_mlp_bias=bias).to(DEVICE)
    fl = FlashABMILEncoder(F_, d, 1.0, hidden, dropout, embed_mlp_bias=bias).to(DEVICE)
    fl.load_state_dict(ref.state_dict())
    return ref, fl


def grads(m, x, mask, g, ctx=None):
    for p in m.parameters():
        p.grad = None
    x = x.clone().requires_grad_(True)
    with ctx if ctx is not None else torch.enable_grad():
        z = m(x, mask)
    (z.float() * g).sum().backward()
    return [z.float()] + [x.grad.float()] + [p.grad.float() for p in m.parameters()]


def assert_all_close(a, b, tol):
    for u, v in zip(a, b):
        assert torch.allclose(u, v, rtol=tol, atol=tol), (u - v).abs().max().item()


@pytest.mark.parametrize("hidden,dropout,train,bias,expect", [
    ([48], [0.0], True, True, "fold"), ([48, 40], None, True, False, "fold"),
    ([48], [0.25], False, True, "fold"),      # eval: dropout is identity
    ([48], [0.25], True, True, "plain"),      # train with dropout after the ReLU
    (None, None, True, True, "plain"),        # single Linear: nothing to fold
])
def test_routing(monkeypatch, hidden, dropout, train, bias, expect):
    seen = []
    for name in ("LinearReluGatedPoolFunction", "GatedPoolFunction"):
        cls = getattr(hy, name)
        monkeypatch.setattr(cls, "apply", (lambda f, n: lambda *a: (seen.append(n), f(*a))[1])(cls.apply, name))
    _, fl = pair(hidden, dropout, bias)
    fl.train(train)
    x, mask = make_bags(2, 50, 64, ragged=True)
    fl(x.to(DEVICE), mask.to(DEVICE))
    assert seen == ["LinearReluGatedPoolFunction" if expect == "fold" else "GatedPoolFunction"]


@pytest.mark.parametrize("hidden,bias", [([48], True), ([48, 40], False)])
def test_eval_dropout_and_empty_bag_backward(hidden, bias):
    ref, fl = pair(hidden, [0.25] * len(hidden), bias)
    ref.eval(); fl.eval()
    x, mask = make_bags(3, 70, 64, ragged=True)
    mask[1] = False                                     # one empty bag
    x, mask = x.to(DEVICE), mask.to(DEVICE)
    g = torch.randn(3, 32, device=DEVICE)
    assert_all_close(grads(fl, x, mask, g), grads(ref, x, mask, g), 1e-4)


@gpu_only
@pytest.mark.parametrize("dtype", [torch.float16] + ([torch.bfloat16] if BF16_OK else []))
@pytest.mark.parametrize("hidden,bias", [([48], True), ([48, 40], False), (None, True)])
def test_autocast(hidden, bias, dtype):
    """fp32 params + features under torch.autocast (the usual way to train in bf16/fp16).
    hidden=None: single-Linear embed (the constructor default), gate weights cast to h's dtype."""
    ref, fl = pair(hidden, [0.0] * len(hidden) if hidden else None, bias)
    x, mask = make_bags(2, 300, 64, ragged=True)
    x, mask = x.to(DEVICE), mask.to(DEVICE)
    g = torch.randn(2, 32, device=DEVICE)
    ac = lambda: torch.autocast("cuda", dtype=dtype)
    with torch.no_grad(), ac():
        assert fl(x, mask).dtype == ref(x, mask).dtype
    a, b = grads(fl, x, mask, g, ac()), grads(ref, x, mask, g, ac())
    assert all(p.grad.dtype == torch.float32 for p in fl.parameters())
    assert_all_close(a, b, 3e-2)
