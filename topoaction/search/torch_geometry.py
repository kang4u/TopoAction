"""GPU exact signed margins and certificate features over padded per-sample edge sets.

Shared by Exact-Margin and SBRQ so that cost comparisons use the same, fastest exact implementation (D08).
Edges of all rings (exterior + holes) of a non-overlapping union; inside test by crossing-number parity.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from topoaction.semantics.geometry import CORNER_NORMS, CORNER_OFFSETS, boundary_segments

EDGE_TOL = 1e-9


def corners_t(poses: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 4, 2)."""
    off = torch.as_tensor(CORNER_OFFSETS, dtype=poses.dtype, device=poses.device)
    c, s = torch.cos(poses[..., 2:3]), torch.sin(poses[..., 2:3])
    x = poses[..., 0:1] + c * off[:, 0] - s * off[:, 1]
    y = poses[..., 1:2] + s * off[:, 0] + c * off[:, 1]
    return torch.stack([x, y], -1)


class EdgeBatch:
    """Padded edges for N samples of one predicate type. Samples without the predicate have no edges (not applicable)."""

    def __init__(self, geoms: List[Optional[object]], inside_positive: bool, device, dtype=torch.float32,
                 segments: Optional[List[np.ndarray]] = None):
        """geoms: shapely (multi)polygons or None; alternatively pass pre-extracted `segments` (E_i, 2, 2) arrays."""
        if segments is None:
            segments = [boundary_segments(g) if g is not None else None for g in geoms]
        segs = [s if s is not None else np.zeros((0, 2, 2)) for s in segments]
        E = max(1, max(len(s) for s in segs))
        a = np.zeros((len(segs), E, 2)); b = np.zeros((len(segs), E, 2)); m = np.zeros((len(segs), E), bool)
        for i, s in enumerate(segs):
            a[i, : len(s)], b[i, : len(s)], m[i, : len(s)] = s[:, 0], s[:, 1], True
        self.a = torch.as_tensor(a, dtype=dtype, device=device)
        self.b = torch.as_tensor(b, dtype=dtype, device=device)
        self.mask = torch.as_tensor(m, device=device)
        self.applicable = self.mask.any(-1)  # (N,)
        self.inside_positive = inside_positive
        self.n_edges = self.mask.sum(-1)

    def _dist_t(self, P: torch.Tensor):
        """P (N, M, 2) -> distances (N, M, E), foot parameter (N, M, E)."""
        a, v = self.a[:, None], (self.b - self.a)[:, None]
        w = P[:, :, None, :] - a
        vv = (v * v).sum(-1).clamp_min(1e-18)
        t = ((w * v).sum(-1) / vv).clamp(0.0, 1.0)
        d = (w - t[..., None] * v).norm(dim=-1)
        d = torch.where(self.mask[:, None, :], d, torch.full_like(d, float("inf")))
        return d, t

    def _inside(self, P: torch.Tensor) -> torch.Tensor:
        ax, ay = self.a[:, None, :, 0], self.a[:, None, :, 1]
        bx, by = self.b[:, None, :, 0], self.b[:, None, :, 1]
        px, py = P[:, :, None, 0], P[:, :, None, 1]
        cond = (ay > py) != (by > py)
        xint = ax + (py - ay) * (bx - ax) / torch.where(by == ay, torch.ones_like(by), by - ay)
        cross = cond & (px < xint) & self.mask[:, None, :]
        return (cross.sum(-1) % 2) == 1

    def exact_margin(self, P: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        """Signed margin (positive = compliant) for points P (N, M, 2); counts as M exact point evaluations."""
        outs = []
        for i in range(0, P.shape[1], chunk):
            p = P[:, i : i + chunk]
            d = self._dist_t(p)[0].min(-1).values
            inside = self._inside(p)
            sign = torch.where(inside == self.inside_positive, 1.0, -1.0).to(d.dtype)
            outs.append(sign * d)
        return torch.cat(outs, 1)

    def rows(self, idx: torch.Tensor) -> "EdgeBatch":
        """View restricted to sample rows idx (rows may repeat); used to evaluate only selected candidates."""
        sub = object.__new__(EdgeBatch)
        sub.a, sub.b, sub.mask = self.a[idx], self.b[idx], self.mask[idx]
        sub.applicable, sub.inside_positive, sub.n_edges = self.applicable[idx], self.inside_positive, self.n_edges[idx]
        return sub

    def features(self, P: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Certificate features at reference points P (N, M, 2): m, q, u (N, M, 2), r, on_edge."""
        d, t = self._dist_t(P)
        dmin, idx = d.min(-1)
        tt = t.gather(-1, idx[..., None])[..., 0]
        a = self.a.gather(1, idx[..., None].expand(-1, -1, 2))
        b = self.b.gather(1, idx[..., None].expand(-1, -1, 2))
        foot = a + tt[..., None] * (b - a)
        u = (P - foot) / dmin.clamp_min(1e-12)[..., None]
        d2 = d.scatter(-1, idx[..., None], float("inf"))
        r = d2.min(-1).values
        on_edge = (tt > EDGE_TOL) & (tt < 1 - EDGE_TOL) & (dmin > 1e-6)
        inside = self._inside(P)
        q = torch.where(inside == self.inside_positive, 1.0, -1.0).to(P.dtype)
        app = self.applicable[:, None]
        # non-applicable rows (no edges): finite placeholders so that no inf/NaN reaches scores
        dmin = torch.where(app, dmin, torch.zeros_like(dmin))
        u = torch.where(app[..., None], u, torch.zeros_like(u))
        on_edge = on_edge & app
        q = torch.where(app, q, torch.ones_like(q))
        r = torch.where(on_edge, r, torch.zeros_like(r))
        return {"m": dmin, "q": q, "u": u, "r": r, "on_edge": on_edge}


def signed_bound(ref_c: torch.Tensor, cand_c: torch.Tensor, feat: Dict[str, torch.Tensor], mode: str = "lifted"):
    """Corner-space bounds for candidates.

    ref_c (N, 32, 2) reference corners; cand_c (N, C, 32, 2) candidate corners; feat tensors (N, 32[, 2]).
    Returns b (N, C, 32) and certified-valid mask (N, C, 32). Modes: lifted (sign-exact in domain), symmetric.
    """
    dp = cand_c - ref_c[:, None]
    lin = (feat["u"][:, None] * dp).sum(-1)
    m = feat["m"][:, None]
    if mode == "lifted":
        b = m + lin
    elif mode == "symmetric":
        b = m - lin.abs()
    else:
        raise ValueError(mode)
    valid = (dp.norm(dim=-1) < feat["r"][:, None]) & feat["on_edge"][:, None]
    return b, valid


CERT_TOL = 1e-3  # m; numerical guard band of every certificate (D33)


def certify_elements(ref_c: torch.Tensor, cand_c: torch.Tensor, feat: Dict[str, torch.Tensor], cert: str = "lifted",
                     tol: float = CERT_TOL):
    """Element certificates with a floating-point guard band (D33).

    In exact arithmetic the lifted bound is sign-exact in its affine domain and |dp| < m keeps the side; in float32
    the bound and the exact margin of a corner within ~1e-5 m of the boundary can round to opposite signs. An element is
    therefore certified only if the reference corner is farther than tol from the boundary (m > tol) and
      lifted:    |dp| < r, nearest feature on an edge interior, and |b| > tol
      lipschitz: |dp| < m - tol
    Elements inside the guard band are left to exact evaluation. cert: lifted | lipschitz | union | none.
    Returns b (N, C, 32) and the certified mask (N, C, 32)."""
    b, valid = signed_bound(ref_c, cand_c, feat, "lifted")
    m = feat["m"][:, None]
    far = m > tol
    lifted = valid & (b.abs() > tol) & far
    if cert == "lifted":
        return b, lifted
    if cert == "none":
        return b, torch.zeros_like(valid)
    lip = ((cand_c - ref_c[:, None]).norm(dim=-1) < m - tol) & far
    if cert == "lipschitz":
        return b, lip
    if cert == "union":
        return b, lifted | lip
    raise ValueError(cert)


def pose_bound(ref_poses: torch.Tensor, cand_poses: torch.Tensor, feat: Dict[str, torch.Tensor], mode: str):
    """Pose-space bounds (ablation of the lifted corner-space bound), mirroring geometry.lower_bounds.

    ref_poses (N, 8, 3), cand_poses (N, C, 8, 3) -> b (N, C, 32). Modes:
      taylor1    m + u.(dxy + dp/dtheta * dtheta)             (first order in pose; heading curvature ignored)
      taylor2    taylor1 - 0.5 ||o_c|| dtheta^2               (verified heading Hessian bound)
      isotropic  m - (|dxy| + ||o_c|| |dtheta|)               (global Lipschitz bound, sign-blind)
    """
    N, C = cand_poses.shape[:2]
    off = torch.as_tensor(CORNER_OFFSETS, dtype=ref_poses.dtype, device=ref_poses.device)  # (4, 2)
    norms = off.norm(dim=-1)  # (4,)
    dxy = cand_poses[..., :2] - ref_poses[:, None, :, :2]  # (N, C, 8, 2)
    d = cand_poses[..., 2] - ref_poses[:, None, :, 2]
    dth = torch.atan2(torch.sin(d), torch.cos(d))  # wrapped (N, C, 8)
    m = feat["m"].reshape(N, 1, 8, 4)
    if mode in ("taylor1", "taylor2"):
        th = ref_poses[..., 2]
        c, s = torch.cos(th)[..., None], torch.sin(th)[..., None]  # (N, 8, 1)
        dpdth = torch.stack([-s * off[:, 0] - c * off[:, 1], c * off[:, 0] - s * off[:, 1]], -1)  # (N, 8, 4, 2)
        u = feat["u"].reshape(N, 8, 4, 2)[:, None]
        lin = (u * dxy[:, :, :, None, :]).sum(-1) + (u * dpdth[:, None]).sum(-1) * dth[..., None]
        b = m + lin
        if mode == "taylor2":
            b = b - 0.5 * norms * dth[..., None] ** 2
    elif mode == "isotropic":
        b = m - (dxy.norm(dim=-1)[..., None] + norms * dth.abs()[..., None])
    else:
        raise ValueError(mode)
    return b.reshape(N, C, 32)


CORNER_NORMS_T = torch.as_tensor(CORNER_NORMS)
