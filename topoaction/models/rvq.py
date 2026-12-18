"""Baseline residual vector-quantized trajectory tokenizer (geometry only).

Trajectory (T=8 poses x,y,heading) -> MLP encoder -> latent (D) -> L residual codebooks (EMA updates, commitment
loss, straight-through estimator, dead-code re-seeding, quantizer dropout) -> scene-independent MLP decoder.
References for the components: VQ-VAE (van den Oord et al., 2017) for commitment/straight-through/EMA,
SoundStream (Zeghidour et al., 2021) for residual VQ with quantizer dropout and dead-code re-seeding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RVQConfig:
    horizon: int = 8
    pose_dim: int = 3
    hidden: int = 512
    latent: int = 64
    levels: int = 4
    codebook_size: int = 256
    beta: float = 0.25  # commitment weight
    ema_decay: float = 0.99
    dead_threshold: float = 1e-3  # EMA usage below this -> re-seed
    quantizer_dropout: float = 0.5  # probability of training with a random prefix depth


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                         nn.Linear(h, o))


class EMACodebook(nn.Module):
    def __init__(self, size: int, dim: int, decay: float, dead_threshold: float):
        super().__init__()
        self.decay, self.dead_threshold = decay, dead_threshold
        self.register_buffer("embed", torch.randn(size, dim) * 0.01)
        self.register_buffer("cluster_size", torch.ones(size))
        self.register_buffer("embed_sum", self.embed.clone())
        self.register_buffer("initialized", torch.tensor(False))

    def nearest(self, x: torch.Tensor) -> torch.Tensor:
        d = (x.pow(2).sum(-1, keepdim=True) - 2 * x @ self.embed.t() + self.embed.pow(2).sum(-1)[None])
        return d.argmin(-1)

    @torch.no_grad()
    def update(self, x: torch.Tensor, idx: torch.Tensor) -> None:
        if not bool(self.initialized):  # data-dependent init from the first batch
            perm = torch.randperm(len(x), device=x.device)[: self.embed.shape[0]]
            self.embed.copy_(x[perm])
            self.embed_sum.copy_(x[perm])
            self.cluster_size.fill_(1.0)
            self.initialized.fill_(True)
            return
        onehot = F.one_hot(idx, self.embed.shape[0]).type(x.dtype)
        self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        self.embed_sum.mul_(self.decay).add_(onehot.t() @ x, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        size = (self.cluster_size + 1e-5) / (n + self.embed.shape[0] * 1e-5) * n
        self.embed.copy_(self.embed_sum / size[:, None])
        dead = self.cluster_size < self.dead_threshold
        if dead.any():  # re-seed dead codes with random current inputs
            pick = x[torch.randint(0, len(x), (int(dead.sum()),), device=x.device)]
            self.embed[dead] = pick
            self.embed_sum[dead] = pick
            self.cluster_size[dead] = 1.0


class RVQTokenizer(nn.Module):
    def __init__(self, cfg: RVQConfig, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        d_in = cfg.horizon * cfg.pose_dim
        self.register_buffer("mean", mean.reshape(d_in).float())
        self.register_buffer("std", std.reshape(d_in).float())
        self.encoder = _mlp(d_in, cfg.hidden, cfg.latent)
        self.decoder = _mlp(cfg.latent, cfg.hidden, d_in)
        self.codebooks = nn.ModuleList(
            EMACodebook(cfg.codebook_size, cfg.latent, cfg.ema_decay, cfg.dead_threshold) for _ in range(cfg.levels)
        )

    # --- interfaces used by search algorithms -------------------------------------------------------------------
    def encode_latent(self, traj: torch.Tensor) -> torch.Tensor:
        x = (traj.reshape(len(traj), -1) - self.mean) / self.std
        return self.encoder(x)

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        out = self.decoder(z) * self.std + self.mean
        return out.reshape(*z.shape[:-1], self.cfg.horizon, self.cfg.pose_dim)

    def codes_to_latent(self, codes: torch.Tensor, depth: Optional[torch.Tensor] = None) -> torch.Tensor:
        """codes (N, L) long -> quantized latent (N, D); levels >= depth are ignored."""
        z = torch.zeros(len(codes), self.cfg.latent, device=codes.device)
        for level, cb in enumerate(self.codebooks):
            add = cb.embed[codes[:, level].clamp_min(0)]
            if depth is not None:
                add = add * (level < depth).float()[:, None]
            z = z + add
        return z

    @torch.no_grad()
    def greedy_encode(self, traj: torch.Tensor, depth: int) -> torch.Tensor:
        """Standard RVQ: latent nearest neighbour per level. Returns codes (N, depth)."""
        r = self.encode_latent(traj)
        codes = []
        for cb in self.codebooks[:depth]:
            idx = cb.nearest(r)
            codes.append(idx)
            r = r - cb.embed[idx]
        return torch.stack(codes, -1)

    # --- training ------------------------------------------------------------------------------------------------
    def forward(self, traj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        z_e = self.encode_latent(traj)
        n = len(z_e)
        depth = torch.full((n,), self.cfg.levels, device=z_e.device)
        if self.training and self.cfg.quantizer_dropout > 0:
            drop = torch.rand(n, device=z_e.device) < self.cfg.quantizer_dropout
            depth = torch.where(drop, torch.randint(1, self.cfg.levels + 1, (n,), device=z_e.device), depth)
        r = z_e
        z_q = torch.zeros_like(z_e)
        commit = z_e.new_zeros(())
        idx_all = []
        for level, cb in enumerate(self.codebooks):
            active = level < depth
            idx = cb.nearest(r.detach())
            q = cb.embed[idx]
            if self.training and active.any():
                cb.update(r.detach()[active], idx[active])
                q = cb.embed[idx]
            m = active.float()[:, None]
            commit = commit + (((r - q.detach()) ** 2).sum(-1) * m.squeeze(-1)).sum() / n
            z_q = z_q + q * m
            r = r - q.detach() * m
            idx_all.append(torch.where(active, idx, torch.full_like(idx, -1)))
        z_st = z_e + (z_q - z_e).detach()  # straight-through
        recon = self.decode_latent(z_st)
        return recon, self.cfg.beta * commit, idx_all
