import numpy as np
import pytest
from shapely.geometry import Polygon, box

from topoaction.semantics.geometry import (
    CORNER_NORMS, Region, corners, lower_bounds, red_applicable,
)

RNG = np.random.default_rng(42)
# L-shaped drivable region: has convex and reflex vertices, so on-edge and vertex cases both occur.
L_SHAPE = Polygon([(-20, -4), (40, -4), (40, 4), (6, 4), (6, 30), (-2, 30), (-2, 4), (-20, 4)])


def test_corners_match_nuplan_footprint():
    pytest.importorskip("nuplan")  # nuplan-devkit is optional for the core library
    from nuplan.common.actor_state.car_footprint import CarFootprint
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

    for _ in range(20):
        pose = RNG.uniform([-50, -50, -np.pi], [50, 50, np.pi])
        fp = CarFootprint.build_from_rear_axle(StateSE2(*pose), get_pacifica_parameters())
        ref = np.array(fp.oriented_box.geometry.exterior.coords)[:4]
        ours = corners(pose[None])[0]
        # same set of 4 points (order may differ)
        d = np.linalg.norm(ref[:, None] - ours[None], axis=-1).min(axis=1)
        assert d.max() < 1e-6


def test_sign_conventions():
    sq = box(-10, -10, 10, 10)
    dac, red = Region(sq, True), Region(sq, False)
    P = np.array([[0.0, 0.0], [15.0, 0.0]])
    assert np.allclose(dac.exact_margin(P), [10.0, -5.0])
    assert np.allclose(red.exact_margin(P), [-10.0, 5.0])


@pytest.mark.parametrize("inside_positive", [True, False])
def test_gradient_matches_finite_difference(inside_positive):
    reg = Region(L_SHAPE, inside_positive)
    P = RNG.uniform([-19, -3.9], [39, 3.9], size=(200, 2))
    f = reg.features(P)
    sel = f["on_edge"] & (f["r"] > 0.05)
    h = 1e-5
    for i in np.where(sel)[0][:100]:
        g = np.array([(reg.exact_margin(P[i] + h * e) - reg.exact_margin(P[i] - h * e)) / (2 * h)
                      for e in np.eye(2)])
        assert np.allclose(f["q"][i] * g, f["u"][i], atol=1e-4)


@pytest.mark.parametrize("inside_positive", [True, False])
def test_lifted_bound_is_sign_exact_inside_domain(inside_positive):
    reg = Region(L_SHAPE, inside_positive)
    ref = np.column_stack([RNG.uniform(-15, 35, 8), RNG.uniform(-2.5, 2.5, 8), RNG.uniform(-0.3, 0.3, 8)])
    f = reg.features(corners(ref))
    cand = ref[None] + RNG.normal(0, [1.0, 1.0, 0.05], size=(400, 8, 3))
    b, valid = lower_bounds(ref, cand, f, "lifted")
    exact = reg.exact_margin(corners(cand))
    preserved = np.broadcast_to(f["q"][None], exact.shape) * exact  # > 0 iff original state kept
    assert valid.sum() > 100
    assert np.all(np.sign(b[valid]) == np.sign(preserved[valid]))


@pytest.mark.parametrize("mode", ["taylor2", "isotropic"])
def test_certificates_are_sound(mode):
    """Whenever a certificate is valid and positive, the true elementary state is compliant-preserving."""
    for inside_positive in (True, False):
        reg = Region(L_SHAPE, inside_positive)
        ref = np.column_stack([RNG.uniform(-15, 35, 8), RNG.uniform(-2.5, 2.5, 8), RNG.uniform(-0.3, 0.3, 8)])
        f = reg.features(corners(ref))
        cand = ref[None] + RNG.normal(0, [0.8, 0.8, 0.08], size=(500, 8, 3))
        b, valid = lower_bounds(ref, cand, f, mode)
        exact = reg.exact_margin(corners(cand))
        q = f["q"][None]
        cert = valid & (b > 0)
        assert cert.sum() > 50
        assert np.all(np.broadcast_to(q, cert.shape)[cert] * exact[cert] > 0)


def test_taylor2_not_above_lifted_inside_domain():
    reg = Region(L_SHAPE, True)
    ref = np.column_stack([RNG.uniform(-15, 35, 8), RNG.uniform(-2.5, 2.5, 8), RNG.uniform(-0.3, 0.3, 8)])
    f = reg.features(corners(ref))
    cand = ref[None] + RNG.normal(0, [0.5, 0.5, 0.1], size=(300, 8, 3))
    b2, valid = lower_bounds(ref, cand, f, "taylor2")
    bl, _ = lower_bounds(ref, cand, f, "lifted")
    assert np.all(b2[valid] <= bl[valid] + 1e-9)


def test_asymmetry_identity():
    reg = Region(L_SHAPE, True)
    ref = np.column_stack([np.linspace(0, 30, 8), np.zeros(8), np.zeros(8)])
    f = reg.features(corners(ref))
    delta = RNG.normal(0, [0.3, 0.3, 0.02], size=(1, 8, 3))
    bp, _ = lower_bounds(ref, ref[None] + delta, f, "taylor1")
    bm, _ = lower_bounds(ref, ref[None] - delta, f, "taylor1")
    lin = bp - f["m"][None]
    assert np.allclose(bp - bm, 2 * lin)
    # symmetric metric cannot distinguish the two directions
    sp, _ = lower_bounds(ref, ref[None] + delta * 1e-3, f, "symmetric")
    sm, _ = lower_bounds(ref, ref[None] - delta * 1e-3, f, "symmetric")
    assert np.allclose(sp, sm, atol=1e-9)


def test_corner_norms():
    assert np.allclose(CORNER_NORMS[:2], np.hypot(1.461 + 2.588, 1.1485))
    assert np.allclose(CORNER_NORMS[2:], np.hypot(1.461 - 2.588, 1.1485))


def test_red_applicability_rules():
    turns = [0, 2, 1]
    d0 = np.array([30.0, 30.0, 2.0])
    # v0 = 10 m/s -> stopping distance 10*1.0 + 100/6.1 = 26.4 m
    keep = red_applicable(turns, d0, v0=10.0, city="us-ma-boston")
    assert keep.tolist() == [True, False, False]
    keep_sg = red_applicable(turns, d0, v0=10.0, city="sg-one-north")
    assert keep_sg.tolist() == [True, True, False]
    assert red_applicable(turns, d0, 10.0, "us-ma-boston", rtor=False, dilemma=False).all()
