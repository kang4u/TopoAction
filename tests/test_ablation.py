"""Ablation options: pose-space proxies match the numpy reference; all SBRQ certificates are sound."""
import numpy as np
import torch
from shapely.geometry import Polygon

from tests.test_beam import _run, _setup
from topoaction.search.torch_geometry import EdgeBatch, corners_t, pose_bound
from topoaction.semantics.geometry import Region, corners, lower_bounds

RNG = np.random.default_rng(11)
L_SHAPE = Polygon([(-20, -4), (40, -4), (40, 4), (6, 4), (6, 30), (-2, 30), (-2, 4), (-20, 4)])


def test_pose_bound_matches_numpy():
    t = np.linspace(0.5, 4.0, 8)
    ref = np.stack([3 * t - 10, 0.1 * t ** 2 - 1.5, 0.05 * t], -1)  # (8, 3)
    cand = ref[None] + RNG.normal(0, [0.3, 0.3, 0.05], size=(64, 8, 3))
    reg = Region(L_SHAPE, True)
    fn = reg.features(corners(ref))  # (8, 4)
    eb = EdgeBatch([L_SHAPE], True, device="cpu", dtype=torch.float64)
    ft = eb.features(corners_t(torch.as_tensor(ref)).reshape(1, 32, 2))
    for mode in ("taylor1", "taylor2", "isotropic"):
        bn, _ = lower_bounds(ref, cand, fn, mode)  # (64, 8, 4)
        bt = pose_bound(torch.as_tensor(ref)[None], torch.as_tensor(cand)[None], ft, mode)[0]
        assert np.allclose(bt.numpy(), bn.reshape(64, 32), atol=1e-9), mode


def test_all_certificates_are_sound_and_union_dominates():
    m, traj, regions = _setup()
    for depth in (1, 2, 3):
        ref = _run(m, traj, regions, method="sbrq_nocert", beam=4, k_eval=8, depth=depth)
        out = {c: _run(m, traj, regions, method="sbrq", beam=4, k_eval=8, depth=depth, cert=c)
               for c in ("lifted", "lipschitz", "union")}
        for c, o in out.items():
            assert torch.equal(o["codes"], ref["codes"]), c
        cu, cl, cp = (out[c]["counters"] for c in ("union", "lifted", "lipschitz"))
        assert cu.certified_candidates >= max(cl.certified_candidates, cp.certified_candidates)
        assert cu.exact_candidates <= min(cl.exact_candidates, cp.exact_candidates)


def test_default_proxy_is_method_default():
    m, traj, regions = _setup()
    a = _run(m, traj, regions, method="sbrq", beam=4, k_eval=8, depth=2)
    b = _run(m, traj, regions, method="sbrq", beam=4, k_eval=8, depth=2, proxy="lifted")
    assert torch.equal(a["codes"], b["codes"])
    a = _run(m, traj, regions, method="sym_brq", beam=4, k_eval=8, depth=2)
    b = _run(m, traj, regions, method="sbrq_nocert", beam=4, k_eval=8, depth=2, proxy="symmetric")
    assert torch.equal(a["codes"], b["codes"])
    for p in ("taylor1", "taylor2", "isotropic"):
        o = _run(m, traj, regions, method="sbrq", beam=4, k_eval=8, depth=2, proxy=p)
        assert o["recon"].isfinite().all()
