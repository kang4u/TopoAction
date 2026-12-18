import numpy as np
import pytest
import torch
from shapely.geometry import Polygon, box

from topoaction.models.rvq import RVQConfig, RVQTokenizer
from topoaction.search.beam import BeamSearcher, SearchConfig
from topoaction.search.torch_geometry import EdgeBatch, corners_t

RNG = np.random.default_rng(3)


def _setup(n=12, K=16, L=3):
    torch.manual_seed(0)
    t = np.linspace(0.5, 4.0, 8)
    v = RNG.uniform(2, 10, size=(n, 1))
    lat = RNG.uniform(-0.4, 0.4, size=(n, 1))
    traj = np.stack([v * t, lat * t ** 2, np.arctan(2 * lat * t / v)], -1)  # (n, 8, 3) smooth curves
    traj = torch.as_tensor(traj, dtype=torch.float32)
    cfg = RVQConfig(hidden=64, latent=8, levels=L, codebook_size=K, quantizer_dropout=0.0)
    flat = traj.reshape(n, -1)
    m = RVQTokenizer(cfg, flat.mean(0), flat.std(0).clamp_min(1e-2))
    m.train()
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    big = traj.repeat(40, 1, 1) + 0.05 * torch.randn(40 * n, 8, 3)
    for _ in range(150):
        rec, commit, _ = m(big)
        loss = (corners_t(rec) - corners_t(big)).pow(2).sum(-1).mean() + commit
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    # road: corridor whose right edge passes close to each trajectory; red region ahead for half the samples
    dac = [box(-10, -1.3 - 0.3 * i / n, 60, 6) for i in range(n)]
    red = [box(10 + 2 * i, -6, 14 + 2 * i, 6) if i % 2 == 0 else None for i in range(n)]
    regions = {"dac": EdgeBatch(dac, True, "cpu"), "red": EdgeBatch(red, False, "cpu")}
    return m, traj, regions


def _run(m, traj, regions, **kw):
    cfg = SearchConfig(**kw)
    return BeamSearcher(m, cfg, [int(np.log2(m.cfg.codebook_size))] * m.cfg.levels).search(traj, regions)


def test_certified_labels_equal_exact_labels():
    m, traj, regions = _setup()
    for depth in (1, 2, 3):
        a = _run(m, traj, regions, method="sbrq", beam=4, k_eval=8, depth=depth)
        b = _run(m, traj, regions, method="sbrq_nocert", beam=4, k_eval=8, depth=depth)
        assert torch.equal(a["codes"], b["codes"])
        assert a["counters"].exact_candidates <= b["counters"].exact_candidates
        assert a["counters"].certified_candidates > 0


def test_em_without_proxy_equals_semantic_beam():
    m, traj, regions = _setup()
    a = _run(m, traj, regions, method="em_beam", lam_b=0.0, beam=4, k_eval=8, depth=2)
    b = _run(m, traj, regions, method="sem_beam", lam_b=0.0, beam=4, k_eval=8, depth=2)
    assert torch.equal(a["codes"], b["codes"])


def test_recon_matches_codes_and_depth():
    m, traj, regions = _setup()
    for vd in (False, True):
        out = _run(m, traj, regions, method="sbrq", beam=4, k_eval=8, depth=2, variable_depth=vd, lam_r=0.001)
        d = out["depth"]
        if not vd:
            assert torch.all(d == 2)
        assert torch.all((d >= 1) & (d <= m.cfg.levels))
        z = m.codes_to_latent(out["codes"].clamp_min(0), d)
        assert torch.allclose(m.decode_latent(z), out["recon"], atol=1e-5)
        assert torch.all((out["codes"] >= 0).sum(1) == d)


def test_exhaustive_depth1_is_optimal():
    m, traj, regions = _setup()
    K = m.cfg.codebook_size
    out = _run(m, traj, regions, method="sem_beam", beam=K, k_eval=K, depth=1, lam_s=1.0)
    # brute force J_SRD over all K codewords
    poses = m.decode_latent(m.codebooks[0].embed)[None].expand(len(traj), -1, -1, -1)
    cc = corners_t(poses).reshape(len(traj), K, 32, 2)
    ref = corners_t(traj).reshape(len(traj), 32, 2)
    dgeo = (cc - ref[:, None]).pow(2).sum(-1).mean(-1)
    dsem = torch.zeros_like(dgeo)
    for eb in regions.values():
        g0 = eb.exact_margin(ref)
        g = eb.exact_margin(cc.reshape(len(traj), K * 32, 2)).reshape(len(traj), K, 32)
        dsem += (((g > 0).all(-1) != (g0 > 0).all(-1)[:, None]) & eb.applicable[:, None]).float()
    best = (dgeo + dsem).argmin(1)
    assert torch.equal(out["codes"][:, 0], best)


def test_semantic_search_reduces_flips_vs_geometry_search():
    m, traj, regions = _setup()

    def flips(out):
        tot = 0
        ref = corners_t(traj).reshape(len(traj), 32, 2)
        rc = corners_t(out["recon"]).reshape(len(traj), 32, 2)
        for eb in regions.values():
            tot += int((((eb.exact_margin(rc) > 0).all(-1) != (eb.exact_margin(ref) > 0).all(-1))
                        & eb.applicable).sum())
        return tot

    g = _run(m, traj, regions, method="geo_beam", beam=8, k_eval=16, depth=2)
    s = _run(m, traj, regions, method="sem_beam", beam=8, k_eval=16, depth=2, lam_s=10.0)
    assert flips(s) <= flips(g)
