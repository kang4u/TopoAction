"""K-Disks vocabulary baseline (spec §10.1): farthest-point (k-centre) trajectory disks.

The vocabulary must be a drop-in for the K-Means baseline so that greedy / sem_beam / sbrq_bnb run unchanged:
same normalised pose space, same decode, same 1-level code, rate = ceil(log2 K)."""
import torch

from topoaction.models.kdisk_vocab import KDisksVocab, fit_kdisks
from topoaction.search.torch_geometry import corners_t


def _toy(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.linspace(0, 8, 8)
    x = torch.stack([torch.stack([base, base * s + torch.randn(8, generator=g) * 0.05,
                                  torch.zeros(8)], -1) for s in torch.linspace(-0.3, 0.3, n)])
    return x  # (n, 8, 3)


def test_centers_are_data_points_and_cover():
    x = _toy()
    flat = x.reshape(len(x), -1)
    C = fit_kdisks(flat, K=8, seed=0)
    assert C.shape == (8, 24)
    # farthest-point centres are observed trajectories (exact row membership; cdist's mm expansion is not exact here)
    assert all(((flat == C[k]).all(-1)).any() for k in range(8))
    # every point lies inside the disk of the nearest centre
    r = torch.cdist(flat, C).min(-1).values
    assert r.max() > 0 and r.max() <= torch.cdist(flat, flat).max()


def test_decode_and_greedy_match_kmeans_interface():
    x = _toy()
    mean, std = x.reshape(-1, 24).mean(0), x.reshape(-1, 24).std(0).clamp_min(1e-3)
    C = fit_kdisks((x.reshape(-1, 24) - mean) / std, K=8, seed=1)
    v = KDisksVocab(C, mean, std)
    codes = v.greedy_encode(x)
    assert codes.shape == (len(x), 1) and int(codes.max()) < 8
    rec = v.decode_latent(v.codes_to_latent(codes))
    assert rec.shape == x.shape
    # greedy is the corner-MSE nearest centre
    d = torch.cdist(corners_t(x).reshape(len(x), -1),
                    corners_t(v.decode_latent(v.codebooks[0].embed)).reshape(8, -1))
    assert torch.equal(d.argmin(-1), codes[:, 0])
    assert v.cfg.codebook_size == 8 and v.cfg.levels == 1
