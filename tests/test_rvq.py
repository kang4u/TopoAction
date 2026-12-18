import torch

from topoaction.models.rvq import RVQConfig, RVQTokenizer


def _model(levels=3, K=16):
    torch.manual_seed(0)
    cfg = RVQConfig(hidden=64, latent=8, levels=levels, codebook_size=K, quantizer_dropout=0.0)
    m = RVQTokenizer(cfg, torch.zeros(24), torch.ones(24))
    x = torch.randn(512, 8, 3)
    m.train()
    for _ in range(3):  # initialise and update codebooks
        m(x)
    m.eval()
    return m, x


def test_greedy_codes_reconstruct_same_as_forward():
    m, x = _model()
    with torch.no_grad():
        rec_fwd, _, idx = m(x)
        codes = m.greedy_encode(x, 3)
        rec = m.decode_latent(m.codes_to_latent(codes))
    assert torch.equal(codes, torch.stack(idx, -1))
    assert torch.allclose(rec, rec_fwd, atol=1e-5)


def test_depth_mask_ignores_deeper_levels():
    m, x = _model()
    codes = m.greedy_encode(x, 3)
    z2 = m.codes_to_latent(codes, torch.full((len(x),), 2))
    z2_ref = m.codebooks[0].embed[codes[:, 0]] + m.codebooks[1].embed[codes[:, 1]]
    assert torch.allclose(z2, z2_ref)


def test_prefix_property():
    """Greedy codes at depth d are the prefix of greedy codes at depth d+1 (complete path = prefix + more)."""
    m, x = _model()
    assert torch.equal(m.greedy_encode(x, 2), m.greedy_encode(x, 3)[:, :2])


def test_straight_through_gradient_reaches_encoder():
    m, x = _model()
    m.train()
    rec, commit, _ = m(x)
    ((rec - x) ** 2).mean().backward()
    g = sum(p.grad.abs().sum() for p in m.encoder.parameters() if p.grad is not None)
    assert g > 0


def test_bits_accounting():
    from topoaction.eval.rate import path_bits

    assert path_bits(depth=2, codebook_sizes=[256] * 4, variable_depth=False) == 16
    assert path_bits(depth=2, codebook_sizes=[256] * 4, variable_depth=True) == 16 + 2  # ceil(log2 4)
    assert path_bits(depth=1, codebook_sizes=[16, 64], variable_depth=True) == 4 + 1
