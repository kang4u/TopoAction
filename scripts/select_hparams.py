"""D20 selection rule for the D23 ablation variants: lowest val J_SRD, ties -> fewer exact evaluations.

Writes outputs/metrics/locked_ablation_hparams.json {variant: {lam_b, sigma, val_j_srd, extra}}.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = {"iso": "--proxy isotropic", "t1": "--proxy taylor1", "t2": "--proxy taylor2", "k25": "--kappa 0.25",
         "k50": "--kappa 0.5"}


def main():
    best = {}
    for p in (ROOT / "outputs/metrics").glob("g3_tune_abl_*_summary.json"):
        v = re.match(r"g3_tune_abl_(\w+?)_lb", p.name)[1]
        s = json.loads(p.read_text())
        r = s["methods"]["sbrq"]
        key = (round(r["j_srd"], 10), r["exact_per_sample"])
        if v not in best or key < best[v][0]:
            best[v] = (key, {"lam_b": s["args"]["lam_b"], "sigma": s["args"]["sigma"], "val_j_srd": r["j_srd"],
                             "val_dac_sfr": r["dac_sfr"], "extra": EXTRA[v]})
    out = {v: b[1] for v, b in sorted(best.items())}
    (ROOT / "outputs/metrics/locked_ablation_hparams.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
