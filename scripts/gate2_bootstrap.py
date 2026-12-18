"""Gate 2 test (D17): log-clustered paired bootstrap of flip-rate differences at the pre-registered alpha."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def cluster_bootstrap(df: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0):
    """df: one row per (log, k) with columns a, b (0/1 flips). CI of mean(a) - mean(b), resampling logs."""
    g = df.groupby("log").agg(sa=(a, "sum"), sb=(b, "sum"), n=(a, "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    sa, sb, n = g.sa.values[idx].sum(1), g.sb.values[idx].sum(1), g.n.values[idx].sum(1)
    diff = (sa - sb) / n
    point = (g.sa.sum() - g.sb.sum()) / g.n.sum()
    return float(point), [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]


def main(split="test"):
    pre = json.loads((ROOT / "outputs/metrics/preregistered_alpha_rho.json").read_text())
    df = pd.read_csv(ROOT / f"outputs/metrics/rq2_directional_{split}.csv")
    out = {}
    for pred in ("dac", "red"):
        alpha = round(pre[pred]["alpha_median_corner_err_m"], 4)
        x = df[(df.pred == pred) & (np.isclose(df.alpha, alpha))]
        w = x.pivot_table(index=["log", "k"], columns="dir", values="flip", aggfunc="first").reset_index()
        w[["toward", "away", "tangent"]] = w[["toward", "away", "tangent"]].astype(int)
        res = {"alpha": alpha, "n_samples": int(len(w)), "n_logs": int(w.log.nunique()),
               "flip_rate": {d: float(w[d].mean()) for d in ("toward", "away", "tangent")}}
        for other in ("away", "tangent"):
            p, ci = cluster_bootstrap(w, "toward", other)
            res[f"toward_minus_{other}"] = {"point": p, "ci95": ci, "ci_above_zero": ci[0] > 0}
        out[pred] = res
    out["G2_pass_dac"] = bool(out["dac"]["toward_minus_away"]["ci_above_zero"]
                              and out["dac"]["toward_minus_tangent"]["ci_above_zero"])
    path = ROOT / f"outputs/metrics/gate2_{split}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
