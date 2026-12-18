"""K-Means trajectory vocabulary (spec §10.1 baseline; VADv2 / Hydra-MDP-style planning vocabularies).

Centers are fitted with k-means++ + Lloyd iterations on normalised poses (x, y, heading per step) of the train split.
The vocabulary is exposed with the RVQTokenizer interface as a one-level quantizer whose "latent" is the normalised
trajectory and whose decoder is the de-normalisation, so that greedy (nearest center by corner MSE = D_geo) and all
semantic search methods (sem_beam, sbrq_bnb, em_full at depth 1) run unchanged on it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from topoaction.search.torch_geometry import corners_t


@dataclass
class VocabConfig:
    horizon: int = 8
    pose_dim: int = 3
    latent: int = 24
    levels: int = 1
    codebook_size: int = 256


class _Book(nn.Module):
    def __init__(self, embed: torch.Tensor):
        super().__init__()
        self.register_buffer("embed", embed)


class KMeansVocab(nn.Module):
    def __init__(self, centers_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        K, D = centers_norm.shape
        self.cfg = VocabConfig(latent=D, codebook_size=K)
        self.register_buffer("mean", mean.reshape(D).float())
        self.register_buffer("std", std.reshape(D).float())
        self.codebooks = nn.ModuleList([_Book(centers_norm.float())])

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z * self.std + self.mean).reshape(*z.shape[:-1], self.cfg.horizon, self.cfg.pose_dim)

    def codes_to_latent(self, codes: torch.Tensor, depth=None) -> torch.Tensor:
        return self.codebooks[0].embed[codes[:, 0].clamp_min(0)]

    @torch.no_grad()
    def greedy_encode(self, traj: torch.Tensor, depth: int = 1, chunk: int = 1024) -> torch.Tensor:
        """Nearest center by corner MSE (the geometric distortion D_geo). Returns (N, 1)."""
        cc = corners_t(self.decode_latent(self.codebooks[0].embed)).reshape(1, -1, 64)  # (1, K, 64)
        out = []
        for s in range(0, len(traj), chunk):
            r = corners_t(traj[s:s + chunk]).reshape(-1, 1, 64)
            out.append(torch.cdist(r[:, 0][None], cc, compute_mode="donot_use_mm_for_euclid_dist")[0].argmin(-1))
        return torch.cat(out)[:, None]


def fit_kmeans(x: torch.Tensor, K: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
    """k-means++ initialisation + Lloyd iterations on x (N, D). Empty clusters re-seeded with far points."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    N = len(x)
    c = x[torch.randint(0, N, (1,), generator=g, device=x.device)]
    d2 = ((x - c) ** 2).sum(-1)
    centers = [c[0]]
    for _ in range(1, K):
        i = torch.multinomial(d2 / d2.sum(), 1, generator=g)
        centers.append(x[i[0]])
        d2 = torch.minimum(d2, ((x - x[i]) ** 2).sum(-1))
    C = torch.stack(centers)
    for _ in range(iters):
        a = torch.cat([torch.cdist(x[s:s + 65536], C).argmin(-1) for s in range(0, N, 65536)])
        cnt = torch.bincount(a, minlength=K).float()
        S = torch.zeros_like(C).index_add_(0, a, x)
        empty = cnt == 0
        C = torch.where(empty[:, None], C, S / cnt.clamp_min(1)[:, None])
        if empty.any():
            far = torch.cat([torch.cdist(x[s:s + 65536], C).min(-1).values for s in range(0, N, 65536)])
            C[empty] = x[far.topk(int(empty.sum())).indices]
    return C
