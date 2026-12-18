"""K-Disks trajectory vocabulary (spec §10.1 baseline; trajectory clustering vocabularies).

A disk vocabulary covers the trajectory space with K disks {tau : ||tau - c_k|| <= r_k} in the normalised 24-dim pose
space; encoding a trajectory that falls inside a disk emits its index and the decoder returns the centre. Unlike
K-Means (which minimises the mean squared radius), the disks are fitted by farthest-point (k-centre) clustering, i.e.
they minimise the largest covering radius, which is the criterion that makes "inside the disk" a hard guarantee.

The class reuses the RVQTokenizer interface of `KMeansVocab` (one level, identity-on-normalised-pose decoder), so
greedy (nearest centre by corner MSE = D_geo) and the semantic search methods run unchanged. Rate = ceil(log2 K) bits.
"""
from __future__ import annotations

import torch

from topoaction.models.kmeans_vocab import KMeansVocab


def fit_kdisks(x: torch.Tensor, K: int, seed: int = 0) -> torch.Tensor:
    """Farthest-point clustering on x (N, D): centres are data points, greedily maximising coverage radius."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    N = len(x)
    assert 1 <= K <= N
    first = torch.randint(0, N, (1,), generator=g, device=x.device)
    centers = [x[first[0]]]
    d2 = ((x - centers[0]) ** 2).sum(-1)
    for _ in range(1, K):
        i = int(d2.argmax())
        centers.append(x[i])
        d2 = torch.minimum(d2, ((x - x[i]) ** 2).sum(-1))
    return torch.stack(centers)


@torch.no_grad()
def disk_radii(x: torch.Tensor, C: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """Per-disk covering radius on x (max distance of an assigned point), and the global max radius."""
    r = torch.zeros(len(C), device=x.device)
    for s in range(0, len(x), chunk):
        d = torch.cdist(x[s:s + chunk], C, compute_mode="donot_use_mm_for_euclid_dist")
        v, a = d.min(-1)
        r.scatter_reduce_(0, a, v, reduce="amax", include_self=True)
    return r


class KDisksVocab(KMeansVocab):
    def __init__(self, centers_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
                 radii: torch.Tensor | None = None):
        super().__init__(centers_norm, mean, std)
        if radii is not None:
            self.register_buffer("radii", radii.float())
