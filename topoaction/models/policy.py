"""Lightweight scene-conditioned action-token policy (Phase 7, D31). Not a VLA.

Input: packed BEV bitmask (64 x 128 uint8, bits = 6 semantic classes of the official TransFuser BEV) + official
status feature (driving command 4, velocity 2, acceleration 2). Output: residual action tokens z_1..z_d predicted
autoregressively over levels: p(z_l | o, z_<l) with level-l logits computed from the scene embedding plus the
embeddings of the previous codes. The frozen tokenizer decoder maps predicted tokens to the trajectory.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

STATUS_SCALE = torch.tensor([1, 1, 1, 1, 10, 10, 3, 3], dtype=torch.float32)


def unpack_bev(bits: torch.Tensor) -> torch.Tensor:
    """(B, 64, 128) uint8 -> (B, 6, 64, 128) float."""
    shifts = torch.arange(6, device=bits.device, dtype=torch.uint8)
    return ((bits[:, None] >> shifts[None, :, None, None]) & 1).float()


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, 2, 1, bias=False)
        self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(o)

    def forward(self, x):
        y = F.gelu(self.b1(self.c1(x)))
        return F.gelu(y + self.b2(self.c2(y)))


class TokenPolicy(nn.Module):
    def __init__(self, codebook_size: int = 256, depth: int = 2, hidden: int = 512):
        super().__init__()
        self.depth, self.K = depth, codebook_size
        self.cnn = nn.Sequential(Block(6, 32), Block(32, 64), Block(64, 128), Block(128, 256))  # -> 256 x 4 x 8
        self.flat = nn.Linear(256 * 4 * 8, hidden)
        self.status = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 64))
        self.trunk = nn.Sequential(nn.Linear(hidden + 64, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.code_emb = nn.ModuleList(nn.Embedding(codebook_size, hidden) for _ in range(max(depth - 1, 0)))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, codebook_size)) for _ in range(depth))

    def scene(self, bev_bits: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        x = self.cnn(unpack_bev(bev_bits)).flatten(1)
        s = status / STATUS_SCALE.to(status.device)
        return self.trunk(torch.cat([F.gelu(self.flat(x)), self.status(s)], -1))

    def level_logits(self, h: torch.Tensor, prev: torch.Tensor, level: int) -> torch.Tensor:
        """h (..., H); prev (..., level) codes of the previous levels."""
        for k in range(level):
            h = h + self.code_emb[k](prev[..., k])
        return self.heads[level](h)

    def forward(self, bev_bits, status, codes):
        """Teacher forcing; returns list of logits per level (B, K)."""
        h = self.scene(bev_bits, status)
        return [self.level_logits(h, codes[:, :lv], lv) for lv in range(self.depth)]

    @torch.no_grad()
    def beam(self, bev_bits, status, beam: int = 8):
        """Beam search over token sequences by total log-probability. Returns codes (B, depth), logp (B,)."""
        h = self.scene(bev_bits, status)
        B = len(h)
        seqs = torch.zeros(B, 1, 0, dtype=torch.long, device=h.device)
        lp = torch.zeros(B, 1, device=h.device)
        for lv in range(self.depth):
            nb = seqs.shape[1]
            logits = self.level_logits(h[:, None].expand(-1, nb, -1), seqs, lv)  # (B, nb, K)
            cand = (lp[..., None] + F.log_softmax(logits, -1)).reshape(B, -1)
            lp, idx = cand.topk(min(beam, cand.shape[1]), dim=1)
            parent, code = idx // self.K, idx % self.K
            seqs = torch.cat([seqs.gather(1, parent[..., None].expand(-1, -1, lv)), code[..., None]], -1)
        return seqs[:, 0], lp[:, 0]
