"""Certificate latency ablation (added 2026-12-17): wall-clock cost of the certified search per certificate set.

Question: of the speed-up of SBRQ over fully labelled semantic search, how much comes from the distortion lower bound
(lazy exact labelling in increasing D_geo with pruning at tau_B) and how much from the certificates?

Configurations (all labelling configurations return the same codes; only the cost differs):
  geo      geometry beam (B = 8), no labels: decoding + ranking floor
  lb       sbrq_bnb, cert none        lower-bound pruning only
  lb_lip   sbrq_bnb, cert lipschitz   lower bound + Lipschitz certificate C
  lb_sgn   sbrq_bnb, cert lifted      lower bound + signed (lifted) certificate L
  sbrq     sbrq_bnb, cert union       full SBRQ (L or C)
  full     em_full                    fully labelled semantic search
  lb_lib / lb_lip_lib                 library implementation of lb / lb_lip (computes the unused lifted bound)
  b1, sl_sgn, sl_sgnU, sl_sym, sl_iso remaining Table II rows at 32 bits (protocol A): width one; 16-candidate shortlists
                                      with the signed proxy (lifted / union certificate), symmetric proxy, isotropic bound

Lean implementation. The library computes all reference features (m, q, u, r, on_edge) and the lifted bound of every
candidate for every certificate mode, which is dead work for 'none' and 'lipschitz'. LeanSearcher computes only what a
mode needs (geo: nothing; lb / full: reference side q; lb_lip: q and margin m; lb_sgn / sbrq: library code), so the
baselines are not charged for the signed machinery. Decisions are unchanged: --verify (protocol A) compares the
per-trajectory exact-test counts and corner MSE with the stored test outputs g3_test_s{seed}_d{d}_bnb{cert}.csv.

Protocols (batches of 64, warm-up on one batch per configuration, repeats interleaved across configurations):
  A        full navtest (36,872 trajectories, bundle order = batching of the Table II exact counts), depths 1-4
  B        latency subset of the paper (2,048 trajectories, rng 0, sorted), depths 1-4; full at 16 and 32 bits
  Bx       subset B, 32 bits: the remaining Table II rows (b1, sl_*), with sbrq and geo re-timed as anchors
  C        boundary-critical navtest trajectories (|m| < 0.42 m, dac_crit), depths 2 and 4
  chunk    subset B, 32 bits: bnb_chunk in {1, 2, 4, 8, 32, 64} for lb, lb_lip, lb_sgn, sbrq (16 is in B)
  profile  subset B, 32 bits, seed 42 only: stage times with synchronised timers (decode, reference features,
           certificates, exact tests, rest)

Usage: python scripts/bench_cert_latency.py [--seeds 42,123,2026] [--repeats 3] [--protocols A,B,C,chunk,profile]
Outputs (outputs/metrics/): cert_latency_{A,B,C,chunk}.csv, cert_latency_profile.csv, cert_latency_verify.csv,
cert_latency_env.json. Refuses to start while another topoaction unit or another GPU compute process is active.
"""
import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.search.beam import BeamSearcher, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import CERT_TOL, EdgeBatch, corners_t  # noqa: E402

OUT = ROOT / "outputs/metrics"
DEF = dict(beam=8, k_eval=16, lam_b=0.0, sigma=0.1, proxy="", lean=True)
CONFIGS = {  # name -> search configuration, reference features it needs ('need'), lean or library implementation
    "geo": dict(method="geo_beam", cert="lifted", need="none"),
    "lb": dict(method="sbrq_bnb", cert="none", need="q"),
    "lb_lip": dict(method="sbrq_bnb", cert="lipschitz", need="qm"),
    "lb_sgn": dict(method="sbrq_bnb", cert="lifted", need="all"),
    "sbrq": dict(method="sbrq_bnb", cert="union", need="all"),
    "full": dict(method="em_full", cert="lifted", need="q"),
    "lb_lib": dict(method="sbrq_bnb", cert="none", need="all", lean=False),
    "lb_lip_lib": dict(method="sbrq_bnb", cert="lipschitz", need="all", lean=False),
    # remaining Table II rows, exactly as stored (locked hyper-parameters, library code)
    "b1": dict(method="sbrq_bnb", cert="union", need="all", beam=1, lam_b=0.01),
    "sl_sgn": dict(method="sbrq", cert="lifted", need="all", lam_b=0.01, sigma=0.1),
    "sl_sgnU": dict(method="sbrq", cert="union", need="all", lam_b=0.01, sigma=0.1),
    "sl_sym": dict(method="sym_brq", cert="lifted", need="all", lam_b=0.05, sigma=0.3),
    "sl_iso": dict(method="sbrq", cert="union", need="all", lam_b=0.01, sigma=0.1, proxy="isotropic"),
}
CONFIGS = {k: {**DEF, **v} for k, v in CONFIGS.items()}
STORED = {  # name -> stored per-trajectory test output (format: seed, depth)
    "lb": "g3_test_s{s}_d{d}_bnbnone", "lb_lip": "g3_test_s{s}_d{d}_bnblipschitz",
    "lb_sgn": "g3_test_s{s}_d{d}_bnblifted", "sbrq": "g3_test_s{s}_d{d}_bnb", "b1": "g3_test_s{s}_d{d}_bnbB1",
    "sl_sgn": "g3_test_s{s}_d{d}_k16_sbrq", "sl_sgnU": "g3_test_s{s}_d{d}_k16_sbrqU", "sl_sym": "g3_test_s{s}_d{d}_k16_sym",
    "sl_iso": "g3_abl_s{s}_d{d}_k16_iso"}
EXTRA = ["b1", "sl_sgn", "sl_sgnU", "sl_sym", "sl_iso"]


class LeanSearcher(BeamSearcher):
    """BeamSearcher whose 'none' and 'lipschitz' certificates skip the (unused) lifted bound. Same decisions."""

    def _certify(self, name, eb, f, ref_c, cc, ctr):
        if self.cfg.cert in ("lifted", "union"):
            return super()._certify(name, eb, f, ref_c, cc, ctr)
        app = eb.applicable[:, None]
        N, C = cc.shape[:2]
        if self.cfg.cert == "none":
            dec = (~app).expand(N, C)
            lab = torch.zeros(N, C, dtype=torch.bool, device=cc.device)
        else:  # lipschitz: |dp| < m - tol keeps the side of the element, so it never certifies a flip
            m = f["m"][:, None]
            lip = ((cc - ref_c[:, None]).norm(dim=-1) < m - CERT_TOL) & (m > CERT_TOL)
            all_cert = lip.all(-1)
            lab = all_cert & (f["q"] > 0).all(-1)[:, None]
            dec = all_cert | ~app
        ctr.certified_candidates += int((dec & app).sum())
        return dec, lab, None


def lean_features(eb: EdgeBatch, P: torch.Tensor, need: str):
    """Reference features restricted to what a configuration reads (library features for need == 'all')."""
    if need == "all":
        return EdgeBatch.features(eb, P)
    if need == "none":  # geometry beam reads no label
        return {"q": torch.ones(P.shape[:2], dtype=P.dtype, device=P.device)}
    app = eb.applicable[:, None]
    q = torch.where(eb._inside(P) == eb.inside_positive, 1.0, -1.0).to(P.dtype)
    q = torch.where(app, q, torch.ones_like(q))
    if need == "q":
        return {"q": q}
    dmin = eb._dist_t(P)[0].min(-1).values
    return {"q": q, "m": torch.where(app, dmin, torch.zeros_like(dmin))}


def set_need(batches, need):
    for _, regions in batches:
        for eb in regions.values():
            eb.features = (lambda P, eb=eb: lean_features(eb, P, need))


def make_batches(bd, idx, dev, batch=64):
    out = []
    for s in range(0, len(idx), batch):
        sel = idx[s:s + batch]
        out.append((torch.as_tensor(bd["future"][sel], device=dev),
                    {"dac": EdgeBatch(None, True, dev, segments=[bd["dac_segs"][i] for i in sel]),
                     "red": EdgeBatch(None, False, dev, segments=[bd["red_segs"][i] for i in sel])}))
    return out


def searcher(model, bits, name, depth, chunk=16):
    c = CONFIGS[name]
    cfg = SearchConfig(method=c["method"], beam=c["beam"], k_eval=c["k_eval"], depth=depth, lam_b=c["lam_b"],
                       sigma=c["sigma"], proxy=c["proxy"], cert=c["cert"], bnb_chunk=chunk)
    return (LeanSearcher if c["lean"] else BeamSearcher)(model, cfg, bits)


def timed_pass(bs, batches, keep=False):
    outs = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ex = 0
    for traj, regions in batches:
        r = bs.search(traj, regions)
        ex += r["counters"].exact_candidates
        if keep:
            outs.append((r["n_exact"], r["recon"]))
    if keep:
        outs.append(ex)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, ex, outs


def run_protocol(tag, model, bits, batches, n, jobs, repeats, seed, rows, verify=None):
    """jobs: list of (config name, depth, chunk). Warm-up each, then interleave repeats across jobs."""
    bss = {}
    for name, d, ch in jobs:
        set_need(batches, CONFIGS[name]["need"])
        bss[(name, d, ch)] = bs = searcher(model, bits, name, d, ch)
        bs.search(*batches[0])
    for rep in range(repeats):
        for name, d, ch in jobs:
            set_need(batches, CONFIGS[name]["need"])
            keep = verify is not None and rep == 0 and name in STORED
            dt, ex, outs = timed_pass(bss[(name, d, ch)], batches, keep)
            rows.append({"protocol": tag, "seed": seed, "config": name, "depth": d, "bits": 8 * d, "chunk": ch,
                         "repeat": rep, "n": n, "ms_per_sample": 1000 * dt / n, "exact_per_sample": ex / n})
            print(rows[-1], flush=True)
            if keep:
                verify(name, d, outs)


def gpu_others(min_mib=200):
    """Other GPU compute processes using at least min_mib (desktop portals hold a few MiB and are ignored)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    me = str(__import__("os").getpid())
    rows = [l for l in out.splitlines() if l.strip() and not l.startswith(me + ",")]
    return [l for l in rows if int(l.rsplit(",", 1)[1].split()[0]) >= min_mib]


def busy_units():
    try:  # other jobs of this project, started as systemd user units named ta-*
        out = subprocess.run(["systemctl", "--user", "list-units", "--state=active", "--no-legend", "ta-*"],
                             capture_output=True, text=True).stdout
    except OSError:  # no systemd on this machine
        return []
    return [l.split()[0] for l in out.splitlines() if l.strip() and "certlat" not in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,123,2026")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--protocols", default="A,B,C,chunk,profile")
    ap.add_argument("--n-sub", type=int, default=2048)
    ap.add_argument("--tag", default="", help="suffix of the output files (smoke tests)")
    ap.add_argument("--n-a", type=int, default=0, help="protocol A on the first n trajectories only (smoke test)")
    args = ap.parse_args()
    if busy_units() or gpu_others():
        sys.exit(f"busy: units {busy_units()} gpu {gpu_others()}")
    prots = args.protocols.split(",")
    dev = torch.device("cuda")
    bd = pickle.load(open(ROOT / "data/processed/bundle_test_all.pkl", "rb"))
    N = len(bd["idx"])
    NA = args.n_a or N
    sub = np.sort(np.random.default_rng(0).choice(N, args.n_sub, replace=False))
    crit = pd.read_csv(OUT / "g3_test_s42_d4_bnb.csv", usecols=["i", "dac_crit"]).sort_values("i")
    assert (crit.i.to_numpy() == np.arange(N)).all()
    cidx = np.flatnonzero(crit.dac_crit.to_numpy())
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "n_test": N, "n_a": NA, "n_sub": len(sub), "n_crit": len(cidx), "repeats": args.repeats, "batch": 64,
           "started": time.strftime("%F %T"), "gpu_others_start": gpu_others(0),
           "loadavg_start": open("/proc/loadavg").read().split()[:3]}
    BA = make_batches(bd, np.arange(NA), dev) if "A" in prots else None
    BB = make_batches(bd, sub, dev)
    BC = make_batches(bd, cidx, dev) if "C" in prots else None
    rows = {p: [] for p in ("A", "B", "Bx", "C", "chunk")}
    prof_rows, ver_rows = [], []
    labelled = ["lb", "lb_lip", "lb_sgn", "sbrq"]
    for seed in [int(s) for s in args.seeds.split(",")]:
        model = load_model(ROOT / f"checkpoints/rvq_K256_L4_s{seed}/best.pt", dev)
        bits = [int(np.log2(model.cfg.codebook_size))] * model.cfg.levels

        def verify(name, d, outs, seed=seed):
            stem = STORED[name].format(s=seed, d=d)
            ref = pd.read_csv(OUT / f"{stem}.csv").sort_values("i").iloc[:NA]
            summ = json.loads((OUT / f"{stem}_summary.json").read_text())
            ex_tot = outs.pop()
            nex = torch.cat([o[0] for o in outs]).cpu().numpy()
            rec = torch.cat([o[1] for o in outs])
            ref_c = corners_t(torch.as_tensor(bd["future"][:NA], device=dev)).reshape(NA, 32, 2)
            cm = (corners_t(rec).reshape(NA, 32, 2) - ref_c).pow(2).sum(-1).mean(-1).cpu().numpy()
            ver_rows.append({"seed": seed, "config": name, "depth": d, "n": NA,
                             "exact_mismatch": int((nex != ref.n_exact.to_numpy()).sum()) if "n_exact" in ref else -1,
                             "max_abs_cmse_diff": float(np.abs(cm - ref.cmse.to_numpy()).max()),
                             "exact_mean": ex_tot / NA,
                             "exact_mean_stored_summary": next(iter(summ["methods"].values()))["exact_per_sample"]})
            print("verify", ver_rows[-1], flush=True)

        if "A" in prots:
            jobs = [(c, d, 16) for d in (1, 2, 3, 4) for c in ["geo"] + labelled] + [(c, 4, 16) for c in EXTRA]
            run_protocol("A", model, bits, BA, NA, jobs, args.repeats, seed, rows["A"], verify)
        if "B" in prots:
            jobs = [(c, d, 16) for d in (1, 2, 3, 4) for c in ["geo"] + labelled]
            jobs += [("full", d, 16) for d in (2, 4)] + [(c, 4, 16) for c in ("lb_lib", "lb_lip_lib")]
            run_protocol("B", model, bits, BB, len(sub), jobs, args.repeats, seed, rows["B"])
        if "Bx" in prots:  # remaining Table II rows on the latency subset; sbrq and geo re-timed as session anchors
            jobs = [(c, 4, 16) for c in EXTRA + ["sbrq", "geo"]]
            run_protocol("Bx", model, bits, BB, len(sub), jobs, args.repeats, seed, rows["Bx"])
        if "C" in prots:
            jobs = [(c, d, 16) for d in (2, 4) for c in ["geo"] + labelled]
            run_protocol("C", model, bits, BC, len(cidx), jobs, args.repeats, seed, rows["C"])
        if "chunk" in prots:
            jobs = [(c, 4, ch) for ch in (1, 2, 4, 8, 32, 64) for c in labelled]
            run_protocol("chunk", model, bits, BB, len(sub), jobs, args.repeats, seed, rows["chunk"])
        if "profile" in prots and seed == 42:
            prof_rows += profile(model, bits, BB, len(sub))
        for p, r in rows.items():
            if r:
                pd.DataFrame(r).to_csv(OUT / f"cert_latency{args.tag}_{p}.csv", index=False)
        if ver_rows:
            pd.DataFrame(ver_rows).to_csv(OUT / f"cert_latency{args.tag}_verify.csv", index=False)
        if prof_rows:
            pd.DataFrame(prof_rows).to_csv(OUT / f"cert_latency{args.tag}_profile.csv", index=False)
        env[f"gpu_others_after_seed{seed}"] = gpu_others(0)
        env[f"loadavg_after_seed{seed}"] = open("/proc/loadavg").read().split()[:3]
        (OUT / f"cert_latency{args.tag}_env.json").write_text(json.dumps(env, indent=1))
        del model
        torch.cuda.empty_cache()
    env["finished"] = time.strftime("%F %T")
    (OUT / f"cert_latency{args.tag}_env.json").write_text(json.dumps(env, indent=1))


def profile(model, bits, batches, n):
    """Stage times at 32 bits with synchronised timers (adds sync overhead; read the shares, not the totals)."""
    acc = {}

    def timed(key, fn):
        def w(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = fn(*a, **k)
            torch.cuda.synchronize()
            acc[key] = acc.get(key, 0.0) + time.perf_counter() - t
            return r
        return w

    orig_dec, orig_em, orig_cert = model.decode_latent, EdgeBatch.exact_margin, LeanSearcher._certify
    out = []
    try:
        model.decode_latent = timed("decode", orig_dec)
        EdgeBatch.exact_margin = timed("exact_tests", orig_em)
        LeanSearcher._certify = timed("certificates", orig_cert)
        for name in ("geo", "lb", "lb_lip", "lb_sgn", "sbrq", "full"):
            need = CONFIGS[name]["need"]
            for _, regions in batches:
                for eb in regions.values():
                    eb.features = timed("ref_features", lambda P, eb=eb, need=need: lean_features(eb, P, need))
            bs = searcher(model, bits, name, 4)
            bs.search(*batches[0])
            acc.clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for traj, regions in batches:
                bs.search(traj, regions)
            torch.cuda.synchronize()
            tot = time.perf_counter() - t0
            row = {"config": name, "depth": 4, "n": n, "total_ms": 1000 * tot / n}
            for k in ("decode", "ref_features", "certificates", "exact_tests"):
                row[f"{k}_ms"] = 1000 * acc.get(k, 0.0) / n
            row["rest_ms"] = row["total_ms"] - sum(row[f"{k}_ms"] for k in
                                                   ("decode", "ref_features", "certificates", "exact_tests"))
            out.append(row)
            print("profile", row, flush=True)
    finally:
        model.decode_latent = orig_dec
        EdgeBatch.exact_margin = orig_em
        LeanSearcher._certify = orig_cert
    return out


if __name__ == "__main__":
    main()
