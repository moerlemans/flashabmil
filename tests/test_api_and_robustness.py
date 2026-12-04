"""API compatibility, fallbacks, determinism, large-index and CUDA-graph checks."""
import warnings

import pytest
import torch
from torch import nn

from conftest import CONFIGS, DEVICE, gpu_only, make_bags, make_pair, slow
from flashabmil import ABMILEncoder, FlashABMILEncoder
from flashabmil.kernels import _dispatch


def test_state_dict_keys_identical():
    ref, fused, _ = make_pair(CONFIGS[2])
    assert list(ref.state_dict()) == list(fused.state_dict())


def test_from_ahcore():
    ah = pytest.importorskip("ahcore.models.encoders.abmil_encoder")
    enc = ah.ABMILEncoder(64, 32, 1.0, [48], [0.1]).to(DEVICE).eval()
    fused = FlashABMILEncoder.from_ahcore(enc).eval()
    x, _ = make_bags(2, 80, 64)
    torch.testing.assert_close(fused(x), enc(x), rtol=2e-3, atol=2e-4)


def test_attention_api_shapes_and_consistency():
    _, fused, _ = make_pair(CONFIGS[1]); fused.eval()
    x, mask = make_bags(2, 70, CONFIGS[1][0], ragged=True)
    a = fused.get_attention_weights(x, mask)
    lg = fused.get_raw_attention_logits(x, mask)
    assert a.shape == (2, 70, 1) and lg.shape == (2, 70, 1)
    torch.testing.assert_close(a, torch.softmax(lg, 1).nan_to_num(0.0), rtol=1e-4, atol=1e-6)


def test_too_wide_falls_back():
    enc = FlashABMILEncoder(32, 512)
    ref = ABMILEncoder(32, enc.output_dim)
    ref.load_state_dict(enc.state_dict())
    enc, ref = enc.to(DEVICE).eval(), ref.to(DEVICE).eval()
    x = torch.randn(1, 20, 32, device=DEVICE)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        torch.testing.assert_close(enc(x), ref(x))
    assert any("falling back" in str(m.message) for m in w)


def test_bitwise_deterministic():
    _, fused, _ = make_pair(CONFIGS[1]); fused.train()
    x, mask = make_bags(2, 300, CONFIGS[1][0], ragged=True)
    outs = []
    for _ in range(2):
        fused.zero_grad()
        fused(x, mask).sum().backward()
        outs.append([p.grad.clone() for p in fused.parameters()])
    for a, b in zip(*outs):
        assert torch.equal(a, b)


def test_split_count_invariance(monkeypatch):
    """Result must not depend on how N is split across programs (exercises the merge)."""
    _, fused, _ = make_pair(CONFIGS[1]); fused.eval()
    x, mask = make_bags(2, 1000, CONFIGS[1][0], ragged=True)
    z1 = fused(x, mask)
    monkeypatch.setattr(_dispatch, "_num_sms", lambda d: 1)     # forces n_split = 1
    z2 = fused(x, mask)
    torch.testing.assert_close(z1, z2, rtol=1e-5, atol=1e-6)


@gpu_only
@slow
def test_int64_indexing_large_tensor():
    """B*N*F > 2^31 elements (needs ~9 GB in bf16)."""
    _, fused, _ = make_pair((1536, [128], None, 128, True, 1.0), torch.bfloat16); fused.eval()
    x = torch.randn(1, 1_400_000, 1536, device="cuda", dtype=torch.bfloat16)
    z = fused(x)
    ref = ABMILEncoder.forward(fused, x)   # eager path, same weights
    torch.testing.assert_close(z.float(), ref.float(), rtol=5e-2, atol=5e-2)


@gpu_only
def test_bf16_falls_back_before_ampere():
    """Triton has no bf16 dot below sm_80: warn and use the eager path instead of crashing."""
    if torch.cuda.get_device_capability()[0] >= 8:
        pytest.skip("bf16 is fused on sm_80+")
    ref, fused, _ = make_pair(CONFIGS[1], torch.bfloat16); ref.eval(); fused.eval()
    x, mask = make_bags(2, 50, CONFIGS[1][0], torch.bfloat16, ragged=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        z = fused(x, mask)
    assert any("bf16" in str(m.message) for m in w)
    torch.testing.assert_close(z, ref(x, mask))


@pytest.mark.parametrize("loss_kind", ["attn_only", "attn_and_z", "entropy"])
def test_gradients_through_attention_weights(loss_kind):
    """Losses on the returned attention weights must backpropagate like in eager."""
    ref, fused, _ = make_pair(CONFIGS[1]); ref.train(); fused.train()
    x, mask = make_bags(3, 120, CONFIGS[1][0], ragged=True)
    r = torch.randn(3, 120, 1, generator=torch.Generator().manual_seed(5)).to(DEVICE)
    grads = []
    for m in (ref, fused):
        m.zero_grad()
        z, a = m(x, mask, return_attention_weights=True)
        if loss_kind == "attn_only":
            loss = (a * r).sum()
        elif loss_kind == "attn_and_z":
            loss = (a * r).sum() + z.square().sum()
        else:
            loss = -(a * torch.log(a.clamp_min(1e-12))).sum()
        loss.backward()
        grads.append([p.grad.clone() for p in m.parameters()])
    for ge, gf in zip(*grads):
        torch.testing.assert_close(gf, ge, rtol=2e-3, atol=1e-5)


def test_dropout_p_one_matches_eager():
    torch.manual_seed(0)
    ref = ABMILEncoder(64, 32, 1.0, [48], [1.0]).to(DEVICE).train()
    fused = FlashABMILEncoder(64, 32, 1.0, [48], [1.0]).to(DEVICE).train()
    fused.load_state_dict(ref.state_dict())
    x, mask = make_bags(2, 70, 64, ragged=True)
    outs = []
    for m in (ref, fused):
        z = m(x, mask)
        z.square().sum().backward()
        outs.append((z.detach(), [p.grad.clone() for p in m.parameters()]))
    torch.testing.assert_close(outs[1][0], outs[0][0], rtol=1e-4, atol=1e-5)
    for ge, gf in zip(outs[0][1], outs[1][1]):
        torch.testing.assert_close(gf, ge, rtol=1e-4, atol=1e-5)


def test_dot_precision_follows_torch_tf32_setting():
    from flashabmil.kernels._dispatch import dot_precision
    dev = torch.device(DEVICE)
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        assert dot_precision(torch.float32, dev) == "ieee"
        torch.backends.cuda.matmul.allow_tf32 = True
        sm80 = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        assert dot_precision(torch.float32, dev) == ("tf32" if sm80 else "ieee")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_runs_on_second_gpu():
    ref, fused, _ = make_pair(CONFIGS[1]); ref.eval(); fused.eval()
    ref, fused = ref.to("cuda:1"), fused.to("cuda:1")
    x, mask = make_bags(2, 100, CONFIGS[1][0], ragged=True)
    x, mask = x.to("cuda:1"), mask.to("cuda:1")
    torch.testing.assert_close(fused(x, mask), ref(x, mask), rtol=2e-3, atol=2e-4)



def test_hybrid_dropout_matches_eager_exactly():
    """The hybrid runs the embed MLP (incl. dropout) as plain PyTorch: same RNG stream as eager."""
    torch.manual_seed(0)
    ref = ABMILEncoder(64, 32, 1.0, [128, 64], [0.3, 0.5]).to(DEVICE).train()
    fused = FlashABMILEncoder(64, 32, 1.0, [128, 64], [0.3, 0.5]).to(DEVICE).train()
    fused.load_state_dict(ref.state_dict())
    x, mask = make_bags(3, 90, 64, ragged=True)
    outs = []
    for m in (ref, fused):
        torch.manual_seed(123)
        z = m(x, mask)
        z.square().sum().backward()
        outs.append((z.detach(), [p.grad.clone() for p in m.parameters()]))
    torch.testing.assert_close(outs[1][0], outs[0][0], rtol=2e-3, atol=2e-5)
    for ge, gf in zip(outs[0][1], outs[1][1]):
        torch.testing.assert_close(gf, ge, rtol=2e-3, atol=2e-5)


@pytest.mark.parametrize("act", [nn.GELU(), nn.GELU(approximate="tanh"), nn.SiLU()])
@pytest.mark.parametrize("hidden,drop", [([48], [0.0]), ([48, 40], [0.0, 0.0])])
def test_hybrid_any_activation_matches_eager(act, hidden, drop):
    """Hybrid: activations other than ReLU run on flash (plain path), fwd + bwd parity, no fallback."""
    torch.manual_seed(0)
    ref = ABMILEncoder(64, 32, 1.0, hidden, drop, embed_mlp_activation=act).to(DEVICE).train()
    fl = FlashABMILEncoder(64, 32, 1.0, hidden, drop, embed_mlp_activation=act).to(DEVICE).train()
    fl.load_state_dict(ref.state_dict())
    x, mask = make_bags(3, 90, 64, ragged=True)
    x, mask = x.to(DEVICE), mask.to(DEVICE)
    g = torch.randn(3, 32, device=DEVICE)
    out = []
    for m in (fl, ref):
        xi = x.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)   # a silent eager fallback must fail the test
            z = m(xi, mask)
        (z * g).sum().backward()
        out.append([z.detach(), xi.grad] + [p.grad for p in m.parameters()])
    for a, b in zip(*out):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_from_ahcore_gelu():
    ah = pytest.importorskip("ahcore.models.encoders.abmil_encoder")
    try:
        enc = ah.ABMILEncoder(64, 32, 1.0, [48], [0.1], embed_mlp_activation=nn.GELU()).to(DEVICE).eval()
    except TypeError:
        pytest.skip("this ahcore version has no embed_mlp_activation argument")
    fused = FlashABMILEncoder.from_ahcore(enc).eval()
    assert isinstance(fused.embed_mlp[1], nn.GELU)
    x, _ = make_bags(2, 80, 64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        torch.testing.assert_close(fused(x.to(DEVICE)), enc(x.to(DEVICE)), rtol=2e-3, atol=2e-4)


@gpu_only
def test_pre_ampere_fallback(monkeypatch):
    """Default: eager fallback (with one warning) on compute capability < 8; opt-in env restores flash."""
    import flashabmil.module as fm
    monkeypatch.delenv("FLASHABMIL_ALLOW_PRE_AMPERE", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    monkeypatch.setattr(fm, "_WARNED", set())
    enc = FlashABMILEncoder(32, 16).to(DEVICE)
    x = torch.randn(1, 20, 32, device=DEVICE)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert not enc._can_fuse(x)
        assert not enc._can_fuse(x)
    assert sum("pre-Ampere" in str(m.message) for m in w) == 1
    monkeypatch.setenv("FLASHABMIL_ALLOW_PRE_AMPERE", "1")
    assert enc._can_fuse(x.float())


def test_attention_hook_falls_back_and_fires():
    """A forward hook on the attention module must still fire: the fast path never calls it, so it falls back."""
    torch.manual_seed(0)
    fl = FlashABMILEncoder(64, 32, 1.0, [48], [0.0]).to(DEVICE)
    seen = []
    fl.attention.register_forward_hook(lambda mod, inp, out: seen.append(1))
    x, mask = make_bags(2, 50, 64, ragged=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fl(x.to(DEVICE), mask.to(DEVICE))
    assert seen, "attention forward hook did not fire"
