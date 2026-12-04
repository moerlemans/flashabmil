"""The plain-PyTorch reference must equal ahcore (no mask) and handle masks correctly."""
import pytest
import torch

from conftest import CONFIGS, make_bags
from flashabmil import ABMILEncoder


@pytest.mark.parametrize("cfg", CONFIGS[:5])
def test_reference_matches_ahcore(cfg):
    ahcore_enc = pytest.importorskip("ahcore.models.encoders.abmil_encoder")
    F_, hidden, dropout, d, bias, T = cfg
    theirs = ahcore_enc.ABMILEncoder(F_, d, T, hidden, dropout, embed_mlp_bias=bias).eval()
    ours = ABMILEncoder(F_, d, T, hidden, dropout, embed_mlp_bias=bias).eval()
    ours.load_state_dict(theirs.state_dict())          # identical keys = checkpoint compatible
    x = torch.randn(2, 37, F_)
    torch.testing.assert_close(ours(x), theirs(x))
    torch.testing.assert_close(ours.get_attention_weights(x), theirs.get_attention_weights(x))
    torch.testing.assert_close(ours.get_raw_attention_logits(x), theirs.get_raw_attention_logits(x))


@pytest.mark.parametrize("cfg", CONFIGS[:5])
def test_reference_padded_batch_equals_single_bags(cfg):
    F_, hidden, dropout, d, bias, T = cfg
    enc = ABMILEncoder(F_, d, T, hidden, dropout, embed_mlp_bias=bias).double().eval()
    x, mask = make_bags(4, 50, F_, torch.float64, ragged=True)
    x, mask = x.cpu(), mask.cpu()
    z = enc(x, mask)
    for b in range(4):
        n = int(mask[b].sum())
        torch.testing.assert_close(z[b], enc(x[b : b + 1, :n])[0])


def test_reference_gradcheck():
    enc = ABMILEncoder(8, 6, 0.7, [5], [0.0], embed_mlp_bias=True).double().eval()
    x = torch.randn(2, 7, 8, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3], dtype=torch.bool)
    assert torch.autograd.gradcheck(lambda t: enc(t, mask), (x,))
