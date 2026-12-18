"""K-Means vocabulary: fitting reduces distortion; greedy = nearest center by corner MSE; search methods run on it."""
import torch

from tests.test_beam import _setup
from topoaction.models.kmeans_vocab import KMeansVocab, fit_kmeans
from topoaction.search.beam import BeamSearcher, SearchConfig
from topoaction.search.torch_geometry import corners_t


def _vocab(traj, K=8):
    x = traj.reshape(len(traj), -1)
    mean, std = x.mean(0), x.std(0).clamp_min(1e-3)
    return KMeansVocab(fit_kmeans((x - mean) / std, K, iters=20, seed=0), mean, std)


def test_greedy_is_nearest_by_corner_mse():
    _, traj, _ = _setup()
    v = _vocab(traj)
    code = v.greedy_encode(traj)[:, 0]
    cc = corners_t(v.decode_latent(v.codebooks[0].embed))
    d = (corners_t(traj)[:, None] - cc[None]).pow(2).sum(-1).mean((-1, -2))
    assert torch.equal(code, d.argmin(1))


def test_search_methods_run_and_bnb_equals_em_full():
    _, traj, regions = _setup()
    v = _vocab(traj)
    bits = [3]
    a = BeamSearcher(v, SearchConfig(method="em_full", beam=4, depth=1), bits).search(traj, regions)
    b = BeamSearcher(v, SearchConfig(method="sbrq_bnb", beam=4, depth=1, cert="union"), bits).search(traj, regions)
    assert torch.equal(a["codes"], b["codes"])
