import numpy as np
import torch
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from topoaction.search.torch_geometry import EdgeBatch, signed_bound
from topoaction.semantics.geometry import Region

RNG = np.random.default_rng(7)
L_SHAPE = Polygon([(-20, -4), (40, -4), (40, 4), (6, 4), (6, 30), (-2, 30), (-2, 4), (-20, 4)])
WITH_HOLE = box(-30, -30, 30, 30).difference(box(-5, -5, 5, 5))
MULTI = unary_union([box(0, 0, 10, 10), box(20, 0, 30, 10)])


def test_exact_margin_matches_shapely_numpy():
    geoms = [L_SHAPE, WITH_HOLE, MULTI]
    for inside_positive in (True, False):
        eb = EdgeBatch(geoms, inside_positive, device="cpu", dtype=torch.float64)
        P = RNG.uniform(-35, 45, size=(3, 2000, 2))
        got = eb.exact_margin(torch.as_tensor(P)).numpy()
        for i, g in enumerate(geoms):
            ref = Region(g, inside_positive).exact_margin(P[i])
            assert np.allclose(got[i], ref, atol=1e-9)


def test_features_match_numpy():
    eb = EdgeBatch([L_SHAPE], True, device="cpu", dtype=torch.float64)
    P = RNG.uniform(-19, 39, size=(1, 300, 2))
    ft = eb.features(torch.as_tensor(P))
    fn = Region(L_SHAPE, True).features(P[0])
    for k in ("m", "q", "r"):
        assert np.allclose(ft[k][0].numpy(), fn[k], atol=1e-9), k
    assert np.array_equal(ft["on_edge"][0].numpy(), fn["on_edge"])
    sel = fn["on_edge"]
    assert np.allclose(ft["u"][0].numpy()[sel], fn["u"][sel], atol=1e-9)


def test_lifted_sign_exact_torch():
    eb = EdgeBatch([L_SHAPE], False, device="cpu", dtype=torch.float64)
    ref = torch.as_tensor(RNG.uniform([-15, -3], [35, 3], size=(1, 32, 2)))
    f = eb.features(ref)
    cand = ref[:, None] + torch.as_tensor(RNG.normal(0, 0.8, size=(1, 200, 32, 2)))
    b, valid = signed_bound(ref, cand, f, "lifted")
    exact = eb.exact_margin(cand.reshape(1, -1, 2)).reshape(1, 200, 32)
    preserved = f["q"][:, None] * exact
    assert valid.sum() > 100
    assert torch.all(torch.sign(b[valid]) == torch.sign(preserved[valid]))


def test_not_applicable_rows():
    eb = EdgeBatch([None, L_SHAPE], True, device="cpu")
    assert eb.applicable.tolist() == [False, True]


def test_guard_band_float32_near_boundary():
    """D33: in float32, corners within ~1e-5 m of the boundary can round to opposite signs in the lifted bound and the
    exact margin; with the 1 mm guard band every certified element agrees with the float32 exact label."""
    from topoaction.search.torch_geometry import certify_elements
    g = box(40, -30, 95, 30)  # coordinates of ~1e2 m, as in the 100 m map query
    eb = EdgeBatch([g], True, device="cpu", dtype=torch.float32)
    rng = np.random.default_rng(3)
    ref = np.stack([rng.uniform(41, 94, 32), rng.uniform(-29, 29, 32)], -1)
    ref[:16, 0] = 95.0 - rng.uniform(1e-3, 3e-2, 16)  # half of the reference corners just inside the right edge
    ref = torch.as_tensor(ref[None], dtype=torch.float32)
    f = eb.features(ref)
    dp = rng.normal(0, 0.3, size=(1, 4000, 32, 2))
    # push many candidates to within +-2e-5 m of the edge x = 95 (the rounding regime)
    tgt = 95.0 + rng.uniform(-2e-5, 2e-5, size=(1, 4000, 16))
    dp[..., :16, 0] = tgt - ref[0, :16, 0].double().numpy()
    cand = ref[:, None] + torch.as_tensor(dp, dtype=torch.float32)
    exact = eb.exact_margin(cand.reshape(1, -1, 2)).reshape(1, 4000, 32) > 0
    for cert in ("lifted", "lipschitz", "union"):
        b, valid = certify_elements(ref, cand, f, cert)
        lab = (f["q"][:, None] * torch.sign(b)) > 0 if cert != "lipschitz" else (f["q"][:, None] > 0).expand_as(b)
        assert valid.sum() > 1000, cert
        assert torch.equal(lab[valid], exact[valid]), cert
        assert not valid[..., :16][(cand[..., :16, 0] - 95.0).abs() < 1e-3].any(), cert
