"""P-CSQ: gradients reach encoder, decoder and codebooks; alias probability is a valid, symmetric probability."""
import torch

from tests.test_beam import _setup
from topoaction.models.pcsq import GradCodebooks, pcsq_losses, rvq_forward, shared_candidates
from topoaction.search.torch_geometry import corners_t


def _feat(regions, traj):
    f = regions["dac"].features(corners_t(traj).reshape(len(traj), 32, 2))
    return {"m": f["m"], "u": f["u"]}


def test_gradients_flow_to_all_parts():
    m, traj, regions = _setup()
    m.train()
    cbs = GradCodebooks(m)
    tj = traj.clone(); tj[:, :, 1] -= 0.4  # counterfactual: lateral shift
    out = pcsq_losses(m, cbs, traj, tj, _feat(regions, traj), _feat(regions, tj), depth=2, beam=4, temp=0.05,
                      lam_sb=0.01, lam_lat=0.1, sigma=0.1)
    recon, vq, _ = rvq_forward(m, cbs, traj, torch.full((len(traj),), 2), 0.25)
    loss = out["pcsq"] + out["sb"] + (corners_t(recon) - corners_t(traj)).pow(2).mean() + vq
    loss.backward()
    for name, params in (("encoder", m.encoder.parameters()), ("decoder", m.decoder.parameters()),
                         ("codebooks", cbs.parameters())):
        g = sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)
        assert g > 0 and torch.isfinite(torch.tensor(g)), name
    assert ((out["p_alias"] >= 0) & (out["p_alias"] <= 1 + 1e-6)).all()


def test_alias_probability_symmetric_and_identical_pair_is_high():
    m, traj, regions = _setup()
    cbs = GradCodebooks(m)
    f = _feat(regions, traj)
    kw = dict(depth=2, beam=4, temp=0.05, lam_sb=0.0, lam_lat=0.0, sigma=0.1)
    tj = traj.clone(); tj[:, :, 1] -= 0.4
    fj = _feat(regions, tj)
    a = pcsq_losses(m, cbs, traj, tj, f, fj, **kw)["p_alias"]
    b = pcsq_losses(m, cbs, tj, traj, fj, f, **kw)["p_alias"]
    assert torch.allclose(a, b, atol=1e-5)
    same = pcsq_losses(m, cbs, traj, traj, f, f, **kw)["p_alias"]
    assert (same >= 1.0 / 4 - 1e-6).all()  # identical pair: collision probability >= 1 / |Pi| (|Pi| = beam = 4)


def test_shared_candidates_remove_duplicates():
    ci = torch.tensor([[[1, 2], [3, 4]]])
    cj = torch.tensor([[[3, 4], [5, 6]]])
    allc, valid = shared_candidates(ci, cj)
    assert allc.shape == (1, 4, 2) and valid.tolist() == [[True, True, False, True]]


def test_write_back_roundtrip():
    m, traj, _ = _setup()
    cbs = GradCodebooks(m)
    with torch.no_grad():
        cbs.embed[0].add_(1.0)
    cbs.write_back(m)
    assert torch.equal(m.codebooks[0].embed, cbs.embed[0].detach())
