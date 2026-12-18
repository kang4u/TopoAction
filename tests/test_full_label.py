"""em_full (exact semantic beam search) and sbrq_cps (certified pre-screening): optimality and equivalence."""
import torch

from tests.test_beam import _run, _setup
from topoaction.search.torch_geometry import corners_t


def test_em_full_depth1_is_exhaustive_optimum():
    m, traj, regions = _setup()
    out = _run(m, traj, regions, method="em_full", beam=4, k_eval=8, depth=1)
    K = m.cfg.codebook_size
    z = m.codebooks[0].embed[None].expand(len(traj), -1, -1)
    with torch.no_grad():
        poses = m.decode_latent(z)  # (N, K, 8, 3)
    cc = corners_t(poses).reshape(len(traj), K, 32, 2)
    ref = corners_t(traj).reshape(len(traj), 32, 2)
    j = (cc - ref[:, None]).pow(2).sum(-1).mean(-1)
    for name, eb in regions.items():
        y0 = (eb.exact_margin(ref) > 0).all(-1)
        lab = (eb.exact_margin(cc.reshape(len(traj), K * 32, 2)).reshape(len(traj), K, 32) > 0).all(-1)
        j = j + ((lab != y0[:, None]) & eb.applicable[:, None]).float()
    assert torch.equal(out["codes"][:, 0], j.argmin(1))


def test_cps_with_full_budget_equals_em_full():
    m, traj, regions = _setup()
    for depth in (1, 2, 3):
        a = _run(m, traj, regions, method="em_full", beam=4, depth=depth)
        b = _run(m, traj, regions, method="sbrq_cps", beam=4, k_eval=10 ** 6, depth=depth)
        assert torch.equal(a["codes"], b["codes"]) and b["equiv"].all()
        assert b["counters"].exact_candidates < a["counters"].exact_candidates


def test_cps_equivalence_flag_and_budget():
    m, traj, regions = _setup()
    partial = 0
    for cert in ("lifted", "union"):
        for k in (1, 4, 12, 16):
            for depth in (2, 3):
                a = _run(m, traj, regions, method="em_full", beam=4, depth=depth)
                b = _run(m, traj, regions, method="sbrq_cps", beam=4, k_eval=k, depth=depth, cert=cert)
                eq = b["equiv"]
                assert torch.equal(a["codes"][eq], b["codes"][eq])
                assert b["counters"].exact_candidates <= len(traj) * depth * k * len(regions)
                partial += int(0 < eq.float().mean() < 1)
    assert partial > 0  # the equivalence statement is exercised on a mix of flagged and unflagged samples


def test_full_label_recon_matches_codes():
    m, traj, regions = _setup()
    for meth in ("em_full", "sbrq_cps", "sbrq_bnb"):
        out = _run(m, traj, regions, method=meth, beam=4, k_eval=4, depth=3)
        z = m.codes_to_latent(out["codes"].clamp_min(0), out["depth"])
        with torch.no_grad():
            assert torch.allclose(m.decode_latent(z), out["recon"], atol=1e-5)


def test_bnb_equals_em_full():
    m, traj, regions = _setup()
    for depth in (1, 2, 3):
        for beam in (1, 4):
            a = _run(m, traj, regions, method="em_full", beam=beam, depth=depth)
            for cert in ("lifted", "union", "lipschitz", "none"):
                for chunk in (1, 16):
                    b = _run(m, traj, regions, method="sbrq_bnb", beam=beam, depth=depth, cert=cert, bnb_chunk=chunk)
                    assert torch.equal(a["codes"], b["codes"]), (depth, beam, cert, chunk)
                    if cert == "none":  # lazy exact search can need every candidate when near candidates all flip
                        assert b["counters"].exact_candidates <= a["counters"].exact_candidates
                    else:
                        assert b["counters"].exact_candidates < a["counters"].exact_candidates
                    assert int(b["n_exact"].sum()) == b["counters"].exact_candidates


def test_bnb_variable_depth_equals_em_full():
    m, traj, regions = _setup()
    for lam_r in (0.0, 0.002):
        a = _run(m, traj, regions, method="em_full", beam=4, depth=3, variable_depth=True, lam_r=lam_r)
        b = _run(m, traj, regions, method="sbrq_bnb", beam=4, depth=3, variable_depth=True, lam_r=lam_r, cert="union")
        assert torch.equal(a["codes"], b["codes"]) and torch.equal(a["depth"], b["depth"])


def test_variable_depth_max_depth_cap():
    """max_depth caps the variable-depth search: no path deeper than the cap, R_len = ceil(log2 cap), and
    sbrq_bnb still equals em_full under the cap; max_depth = L reproduces the uncapped search."""
    m, traj, regions = _setup()
    L = m.cfg.levels
    full = _run(m, traj, regions, method="em_full", beam=4, depth=L, variable_depth=True, lam_r=1e-3)
    same = _run(m, traj, regions, method="em_full", beam=4, depth=L, variable_depth=True, lam_r=1e-3, max_depth=L)
    assert torch.equal(full["codes"], same["codes"])
    for cap in range(1, L):
        a = _run(m, traj, regions, method="em_full", beam=4, depth=L, variable_depth=True, lam_r=1e-3, max_depth=cap)
        b = _run(m, traj, regions, method="sbrq_bnb", beam=4, depth=L, variable_depth=True, lam_r=1e-3,
                 max_depth=cap, cert="union")
        assert int(a["depth"].max()) <= cap
        assert (a["codes"][:, cap:] == -1).all()
        assert torch.equal(a["codes"], b["codes"]) and torch.equal(a["depth"], b["depth"])
