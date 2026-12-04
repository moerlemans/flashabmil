"""Masking / variable-length semantics."""
import torch

from conftest import CONFIGS, DEVICE, make_bags, make_pair

CFG = CONFIGS[1]


def test_padded_batch_equals_single_bags():
    _, fused, _ = make_pair(CFG); fused.eval()
    x, mask = make_bags(4, 150, CFG[0], ragged=True)
    z = fused(x, mask)
    for b in range(4):
        n = int(mask[b].sum())
        torch.testing.assert_close(z[b], fused(x[b : b + 1, :n])[0], rtol=1e-4, atol=1e-5)


def test_padding_values_do_not_leak():
    _, fused, _ = make_pair(CFG); fused.eval()
    x, mask = make_bags(3, 100, CFG[0], ragged=True)
    x2 = x.clone()
    x2[~mask] = 1e4 * torch.randn_like(x2[~mask])          # garbage (finite) in padding
    torch.testing.assert_close(fused(x, mask), fused(x2, mask))


def test_padded_rows_get_zero_attention_and_zero_grad():
    _, fused, _ = make_pair(CFG); fused.train()
    x, mask = make_bags(3, 100, CFG[0], ragged=True)
    x.requires_grad_(True)
    z, a = fused(x, mask, return_attention_weights=True)
    assert (a[~mask] == 0).all()
    torch.testing.assert_close(a.sum(1).squeeze(-1), torch.ones(3, device=DEVICE))
    z.sum().backward()
    assert (x.grad[~mask] == 0).all()


def test_non_prefix_mask_and_fully_masked_splits():
    _, fused, oracle = make_pair(CFG); fused.eval()
    x, _ = make_bags(2, 300, CFG[0])
    mask = torch.zeros(2, 300, dtype=torch.bool, device=DEVICE)
    mask[0, ::7] = True                 # scattered
    mask[1, 250:260] = True             # most splits/tiles of bag 1 fully masked
    zf = fused(x, mask)
    zo = oracle(x.cpu().double(), mask.cpu())
    torch.testing.assert_close(zf.cpu().double(), zo, rtol=2e-3, atol=2e-4)
    assert torch.isfinite(zf).all()


def test_empty_bag_returns_zeros_not_nan():
    _, fused, _ = make_pair(CFG); fused.eval()
    x, _ = make_bags(2, 64, CFG[0])
    mask = torch.ones(2, 64, dtype=torch.bool, device=DEVICE)
    mask[1] = False
    z = fused(x, mask)
    assert torch.isfinite(z).all() and (z[1] == 0).all()
