"""Oracle tokenization on the official navtest tokens (spec §11.4, D30).

Encodes every expert trajectory of the official navtest tokens with a tokenizer + encoder, decodes it with the
scene-independent decoder and writes the reconstructions for official PDM scoring (scripts/score_official.py).
Encoders: greedy (Standard RVQ), geo_beam, sem_beam (k 16), sbrq_bnb (SBRQ; identical to exact semantic search).
Usage: python experiments/oracle_tokenization.py --ckpt checkpoints/rvq_K256_L4_s42/best.pt --name rvq_s42
       [--methods greedy,sbrq_bnb] [--depths 1,2,3,4] [--device cuda]
Writes outputs/downstream/oracle_<name>_<method>_d<depth>.npz (token, traj) and the expert file oracle_expert.npz.
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.search.beam import BeamSearcher, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import EdgeBatch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--methods", default="greedy,sbrq_bnb")
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    dev = torch.device(args.device)
    model = load_model(ROOT / args.ckpt, dev)
    L = model.cfg.levels
    bits = [int(np.log2(model.cfg.codebook_size))] * L
    bd = pickle.load(open(ROOT / "data/processed/bundle_test_official.pkl", "rb"))
    out_dir = ROOT / "outputs/downstream"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = np.array(bd["token"])
    if not (out_dir / "oracle_expert.npz").exists():
        np.savez(out_dir / "oracle_expert.npz", token=tok, traj=bd["future"].astype(np.float32))
    for method in args.methods.split(","):
        for depth in [int(x) for x in args.depths.split(",")]:
            path = out_dir / f"oracle_{args.name}_{method}_d{depth}.npz"
            if path.exists():
                continue
            recs, codes_all = [], []
            for s in range(0, len(tok), args.batch):
                e = min(len(tok), s + args.batch)
                traj = torch.as_tensor(bd["future"][s:e], device=dev)
                with torch.no_grad():
                    if method == "greedy":
                        c = model.greedy_encode(traj, depth)
                        z = model.codes_to_latent(torch.nn.functional.pad(c, (0, L - depth), value=0),
                                                  torch.full((e - s,), depth, device=dev))
                        rec, codes = model.decode_latent(z), torch.nn.functional.pad(c, (0, L - depth), value=-1)
                    else:
                        regions = {"dac": EdgeBatch(None, True, dev, segments=bd["dac_segs"][s:e]),
                                   "red": EdgeBatch(None, False, dev, segments=bd["red_segs"][s:e])}
                        cfg = SearchConfig(method=method, beam=8, k_eval=16, depth=depth, lam_b=0.0, sigma=0.1,
                                           cert="union")
                        out = BeamSearcher(model, cfg, bits).search(traj, regions)
                        rec, codes = out["recon"], out["codes"]
                recs.append(rec.cpu().numpy()); codes_all.append(codes.cpu().numpy())
            np.savez(path, token=tok, traj=np.concatenate(recs).astype(np.float32), codes=np.concatenate(codes_all))
            print(path, flush=True)


if __name__ == "__main__":
    main()
