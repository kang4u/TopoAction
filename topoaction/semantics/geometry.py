"""Signed-margin semantics and boundary certificates for corner-based driving predicates.

Elementary predicate (t, c): corner c of the ego box at pose t relative to a region A.
  * drivable area (DAC): compliant iff the corner is inside A   (inside-positive margin)
  * red light:           compliant iff the corner is outside A  (outside-positive margin)
g_{t,c} is the signed distance of the corner to the boundary of A (positive = compliant).

For a reference corner p with nearest boundary point f on edge e:
  m = |g|, q = sign(g), u = (p - f)/|p - f|  (unit vector from the boundary towards p; q * grad_p g = u
  for both conventions), r = distance from p to every other boundary segment ("affine domain radius").
Inside the ball B(p, r) the boundary is the supporting line of e, so for |p' - p| < r the compliant/violating state
of p' is exactly sign(m + u . (p' - p)). See reports/01_research_feasibility.md, Section 3.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

# Pacifica (nuplan get_pacifica_parameters): length 5.176, width 2.297, rear_axle_to_center 1.461.
_FRONT = 1.461 + 5.176 / 2.0
_REAR = 1.461 - 5.176 / 2.0
_HW = 2.297 / 2.0
CORNER_OFFSETS = np.array([[_FRONT, _HW], [_FRONT, -_HW], [_REAR, -_HW], [_REAR, _HW]])  # FL, FR, RR, RL
CORNER_NORMS = np.linalg.norm(CORNER_OFFSETS, axis=1)  # Hessian bound H_c of g w.r.t. heading
EDGE_TOL = 1e-9


def corners(poses: np.ndarray) -> np.ndarray:
    """poses (..., 3) rear-axle (x, y, heading) -> corners (..., 4, 2)."""
    c, s = np.cos(poses[..., 2])[..., None], np.sin(poses[..., 2])[..., None]
    ox, oy = CORNER_OFFSETS[:, 0], CORNER_OFFSETS[:, 1]
    x = poses[..., 0:1] + c * ox - s * oy
    y = poses[..., 1:2] + s * ox + c * oy
    return np.stack([x, y], axis=-1)


def boundary_segments(geom: BaseGeometry) -> np.ndarray:
    """All ring segments of a (multi)polygon as (E, 2, 2)."""
    segs = []
    for ring in shapely.get_rings(shapely.get_parts(geom)):
        xy = shapely.get_coordinates(ring)
        if len(xy) >= 2:
            segs.append(np.stack([xy[:-1], xy[1:]], axis=1))
    return np.concatenate(segs, axis=0) if segs else np.zeros((0, 2, 2))


def _point_segment(P: np.ndarray, S: np.ndarray):
    """P (N, 2), S (E, 2, 2) -> distances (N, E), clamped foot parameter (N, E)."""
    a, b = S[None, :, 0, :], S[None, :, 1, :]
    v = b - a
    w = P[:, None, :] - a
    vv = np.maximum((v * v).sum(-1), 1e-18)
    t = np.clip((w * v).sum(-1) / vv, 0.0, 1.0)
    foot = a + t[..., None] * v
    return np.linalg.norm(P[:, None, :] - foot, axis=-1), t


@dataclass
class Region:
    """A predicate region in the t0 rear-axle frame."""

    geom: BaseGeometry
    inside_positive: bool  # True: compliant inside (DAC); False: compliant outside (red light)

    def __post_init__(self):
        self.segs = boundary_segments(self.geom)
        shapely.prepare(self.geom)

    def exact_margin(self, P: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """Signed margin (positive = compliant) for points P (..., 2)."""
        flat = P.reshape(-1, 2)
        d = np.empty(len(flat))
        for i in range(0, len(flat), chunk):
            d[i : i + chunk] = _point_segment(flat[i : i + chunk], self.segs)[0].min(axis=1)
        inside = shapely.contains_xy(self.geom, flat[:, 0], flat[:, 1])
        sign = np.where(inside == self.inside_positive, 1.0, -1.0)
        return (sign * d).reshape(P.shape[:-1])

    def features(self, P: np.ndarray) -> Dict[str, np.ndarray]:
        """Certificate features at reference points P (..., 2): m, q, u, r, on_edge."""
        flat = P.reshape(-1, 2)
        D, T = _point_segment(flat, self.segs)
        idx = np.argmin(D, axis=1)
        rows = np.arange(len(flat))
        m = D[rows, idx]
        t = T[rows, idx]
        seg = self.segs[idx]
        foot = seg[:, 0] + t[:, None] * (seg[:, 1] - seg[:, 0])
        u = (flat - foot) / np.maximum(m[:, None], 1e-12)
        D2 = D.copy()
        D2[rows, idx] = np.inf
        r = D2.min(axis=1) if D.shape[1] > 1 else np.full(len(flat), np.inf)
        on_edge = (t > EDGE_TOL) & (t < 1 - EDGE_TOL) & (m > 1e-6)
        inside = shapely.contains_xy(self.geom, flat[:, 0], flat[:, 1])
        q = np.where(inside == self.inside_positive, 1.0, -1.0)
        shp = P.shape[:-1]
        return {
            "m": m.reshape(shp), "q": q.reshape(shp), "u": u.reshape(shp + (2,)),
            "r": np.where(on_edge, r, 0.0).reshape(shp), "on_edge": on_edge.reshape(shp),
        }


def lower_bounds(ref_poses: np.ndarray, cand_poses: np.ndarray, feat: Dict[str, np.ndarray], mode: str):
    """Boundary lower bounds b (K, T, 4) and validity masks for candidates (K, T, 3) w.r.t. reference (T, 3).

    modes:
      lifted     corner-space affine bound m + u.(p'-p); exact inside the affine domain
      taylor1    pose-space first order m + (J^T u).delta (H = 0; not a certificate because heading curves the corner)
      taylor2    taylor1 - 0.5 * ||o_c|| * dtheta^2 (verified Hessian bound; certificate inside the domain)
      isotropic  m - (|dxy| + ||o_c|| |dtheta|) (global 1-Lipschitz certificate, no domain needed)
      symmetric  m - |u.(p'-p)| (sign-blind directional metric; baseline, not a certificate)
    Returns (b, valid) where valid marks elements for which b is a rigorous statement about the true sign.
    """
    p0 = corners(ref_poses)  # (T, 4, 2)
    p1 = corners(cand_poses)  # (K, T, 4, 2)
    dp = p1 - p0[None]
    m, u, r = feat["m"][None], feat["u"][None], feat["r"][None]
    dxy = cand_poses[..., :2] - ref_poses[None, :, :2]  # (K, T, 2)
    dth = np.angle(np.exp(1j * (cand_poses[..., 2] - ref_poses[None, :, 2])))  # wrapped (K, T)
    move = np.linalg.norm(dxy, axis=-1)[..., None] + CORNER_NORMS * np.abs(dth)[..., None]  # bound on |dp| path
    in_domain = (move < r) & feat["on_edge"][None]

    if mode == "lifted":
        b = m + (u * dp).sum(-1)
        valid = (np.linalg.norm(dp, axis=-1) < r) & feat["on_edge"][None]
    elif mode in ("taylor1", "taylor2"):
        th = ref_poses[:, 2][:, None]
        ox, oy = CORNER_OFFSETS[:, 0][None], CORNER_OFFSETS[:, 1][None]
        dpdth = np.stack([-np.sin(th) * ox - np.cos(th) * oy, np.cos(th) * ox - np.sin(th) * oy], -1)  # (T, 4, 2)
        lin = (u * dxy[:, :, None, :]).sum(-1) + (u * dpdth[None]).sum(-1) * dth[..., None]
        b = m + lin
        if mode == "taylor2":
            b = b - 0.5 * CORNER_NORMS * dth[..., None] ** 2
            valid = in_domain
        else:
            valid = np.zeros_like(in_domain)
    elif mode == "isotropic":
        b = m - move
        valid = np.ones_like(in_domain)
    elif mode == "symmetric":
        b = m - np.abs((u * dp).sum(-1))
        valid = np.zeros_like(in_domain)
    else:
        raise ValueError(mode)
    return b, valid


def red_applicable(red_turn: list, red_d0: np.ndarray, v0: float, city: str, rtor: bool = True,
                   dilemma: bool = True, t_pr: float = 1.0, decel: float = 3.05) -> np.ndarray:
    """Applicability mask for red connectors (D06). red_d0 = front-box distance to the connector at t0."""
    keep = np.ones(len(red_turn), dtype=bool)
    if rtor and city.startswith("us-"):
        keep &= np.asarray(red_turn) != 2  # LaneConnectorType.RIGHT
    if dilemma:
        keep &= red_d0 >= v0 * t_pr + v0 ** 2 / (2.0 * decel)
    return keep


def sample_regions(rec: Dict, k: int, rules: Optional[dict] = None) -> Dict[str, Optional[Region]]:
    """Build the applicable predicate regions for sample k of an exported log record."""
    from shapely import wkb
    from shapely.geometry import Polygon

    rules = rules or {}
    regions: Dict[str, Optional[Region]] = {"dac": Region(wkb.loads(rec["drivable_wkb"][k]), inside_positive=True)}
    polys = [wkb.loads(b) for b in rec["red_wkb"][k]]
    if polys:
        box0 = Polygon(corners(np.zeros((1, 3)))[0])
        d0 = np.array([box0.distance(p) for p in polys])
        keep = red_applicable(rec["red_turn"][k], d0, float(np.hypot(*rec["v0"][k])), rec["city"], **rules)
        polys = [p for p, kp in zip(polys, keep) if kp]
    regions["red"] = Region(shapely.union_all(polys), inside_positive=False) if polys else None
    return regions
