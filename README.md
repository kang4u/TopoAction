# 🚗 TopoAction: Boundary-Aware Rate–Distortion Coding of Driving Action Tokens

Small trajectory quantization errors can change map-defined driving labels: a decoded trajectory that is only a few
centimetres off can leave the drivable area that the original trajectory respected. **TopoAction** encodes driving
trajectories into the tokens of a frozen residual vector-quantized (RVQ) action vocabulary with **signed
boundary-aware residual quantization (SBRQ)**. SBRQ minimises a scene-conditioned rate–distortion objective
`J = D_geo + λ_s·D_sem + λ_r·R` that prices label flips next to geometric error and rate:

- **Signed polygonal certificates.** A lifted, sign-aware corner certificate and a Lipschitz distance certificate
  decide the drivable-area label of most candidate codes from the reference geometry alone.
- **Lower-bound pruning.** Undecided candidates are labelled exactly in increasing geometric distortion only while
  they can still enter the beam.
- **Exactness.** The combination returns the same code as fully labelled semantic beam search of the same width, at
  a fraction of the cost.
- **Frozen tokenizer.** The codebooks and the decoder stay unchanged; adaptive depth spends rate where the objective
  needs it.

```mermaid
flowchart LR
    A["Reference trajectory<br/>+ map polygons"] --> B["Expand beam<br/>B paths x K codes"]
    B --> C["Decode candidates<br/>frozen RVQ decoder"]
    C --> D{"Certificates<br/>signed L ∪ Lipschitz C"}
    D -- "certified keep / flip" --> F["Rank by J,<br/>keep best B"]
    D -- "undecided" --> E{"D_geo ≤ τ_B ?"}
    E -- "yes" --> G["Exact polygon test"] --> F
    E -- "no" --> H["Pruned:<br/>J ≥ D_geo > τ_B"]
    F -- "next level" --> B
    F --> I["Code of minimal J<br/>over all depths"]
```

---

## News

* **`Dec. 18th, 2026`:** Code, experiment pipeline, pre-registered decisions and aggregated results released.

## Updates

- [X] Release code (tokenizer, certified search, baselines, NAVSIM export and scoring, downstream predictor)
- [X] Release aggregated results and the certificate latency ablation
- [ ] Release the paper
- [ ] Release tokenizer checkpoints and per-trajectory outputs

## 📊 1. Results

NAVSIM navtest (36,872 trajectories, 147 logs), RVQ tokenizer with K = 256 and up to 4 levels (8 bits per level).
Beam width B = 8 for all searches. Mean of three tokenizer seeds (42, 123, 2026); † seed 42 only.

### Drivable-area flips and geometry

| Encoder | Labels | SFR 8 b | SFR 16 b | SFR 24 b | SFR 32 b | crit. 32 b | cMSE 32 b | Exact | ms |
| :-- | :--: | --: | --: | --: | --: | --: | --: | --: | --: |
| Greedy RVQ | none | 5.27 | 2.14 | 1.78 | 1.74 | 9.81 | 0.0253 | 0 | 0.01 |
| Geometry beam | none | 5.38 | 2.06 | 1.69 | 1.60 | 9.10 | **0.0228** | 0 | 0.35 |
| Semantic beam | top-16 | **2.52** | 0.34 | 0.99 | 1.21 | 6.95 | **0.0228** | 80.7 | 1.1 |
| Symmetric bound | top-16 | 2.58 | 0.32 | 0.81 | 1.04 | 6.15 | 0.0232 | 80.7 | 1.1 |
| Signed shortlist | top-16 | 2.53 | 0.17 | 0.56 | 0.80 | 4.83 | 0.0233 | 37.9 | 0.47 |
| Exact-margin beam | all | 2.56 | 0.22 | 0.59† | 0.73† | 4.51† | 0.0231† | 8,070† | 73.8 |
| Fully labelled semantic search | all | **2.52** | **0.04** | **0.03**† | **0.03**† | 0.19† | 0.0233† | 8,070† | 73.8 |
| **SBRQ (ours)** | certified | **2.52** | **0.04** | **0.03** | **0.03** | **0.17** | 0.0237 | 10.4 | 0.57 |

> **Legend**
> • SFR: drivable-area semantic flip rate (%), label of the decoded trajectory ≠ label of the reference
> • crit.: SFR on boundary-critical trajectories (|margin| < 0.42 m, 14.6 % of navtest)
> • cMSE: corner mean squared error of the vehicle footprint (m²)
> • Exact: exact polygon tests per trajectory at 32 bits • ms: encoding time per trajectory at 32 bits (batch 64,
>   one RTX 4090 D, seed 42)

SBRQ returns the same code as fully labelled semantic search on every navtest trajectory (identical per-trajectory
cMSE and labels, seed 42, 8–32 bits), at 332–776× fewer exact tests.

### Where the speed-up comes from (32 bits, certificate latency ablation)

All rows return identical codes. Measured on the 2,048-trajectory latency subset (random batches of 64, three seeds),
and on the 5,389 boundary-critical trajectories.

| Search | Exact | ms | Speed-up | Exact (critical) | ms (critical) |
| :-- | --: | --: | --: | --: | --: |
| Fully labelled semantic search | 8,062 | 73.11 | 1× | – | – |
| Lower-bound pruning only | 90.4 | 1.18 | 62× | 105.1 | 1.28 |
| + Lipschitz certificate C | 22.6 | 0.73 | 100× | 64.0 | 1.09 |
| + signed certificate L | 42.4 | 0.78 | 94× | 54.6 | 0.90 |
| **SBRQ (L ∪ C)** | 11.0 | **0.55** | **134×** | 27.0 | **0.74** |

The distortion lower bound contributes 62× and the certificates a further 2.2×. The signed certificate adds 1.34× over
the Lipschitz certificate (1.48× on boundary-critical inputs): it resolves the near-boundary inputs that bound the
slowest trajectory of a batch. Details: [`results/cert_latency/`](results/cert_latency) and
[`scripts/bench_cert_latency.py`](scripts/bench_cert_latency.py).

### Official NAVSIM PDMS (× 100, 12,110 navtest tokens)

| Setting | Bits | Greedy RVQ | SBRQ | Δ (paired) |
| :-- | --: | --: | --: | --: |
| Oracle re-encoding of the expert | 8 | 75.81 | **80.78** | +4.98 |
| | 16 | 88.90 | **90.62** | +1.73 |
| | 24 | 89.91† | **90.91**† | +1.00† |
| | 32 | 90.21† | **90.94**† | +0.73† |
| Learned token predictor | 8 | 69.78 | **72.24** | +2.46 |
| | 16 | **76.76** | 74.75 | −2.01 |

Uncoded expert: 94.55. Δ is the mean of per-seed paired differences; every per-seed 95 % log-clustered bootstrap
interval excludes zero. The learned predictor uses TransFuser BEV semantic maps and ego status. It is trained on
the greedy or the SBRQ codes of the same tokenizer.

### More results

- **Adaptive depth.** Paired within seed, the adaptive encoder reaches the fixed 24-bit distortion with 18.0–19.6 %
  fewer bits, and its cMSE at 16 bits is 17.3–17.7 % lower. SFR stays at 0.027–0.033 % across rates
  ([`results/tables/rd_curves.csv`](results/tables/rd_curves.csv)).
- **Other vocabularies.** On one-level K-Means and K-Disks vocabularies (K = 256–4,096), SBRQ lowers SFR by 1.5–64×
  and again equals exact search ([`results/tables/g3_test_summary.csv`](results/tables/g3_test_summary.csv)).

---

## 📦 2. Repository Structure

```bash
TopoAction/
├── topoaction/                  # library
│   ├── models/                  # RVQ tokenizer, P-CSQ Stage-2 loss, K-Means / K-Disks vocabularies, token predictor
│   ├── search/                  # beam search: greedy, geometry/semantic beams, SBRQ (certified branch-and-bound)
│   │   ├── beam.py              #   all encoders behind one SearchConfig (method, beam, certificate, depth, rate)
│   │   └── torch_geometry.py    #   GPU exact margins, signed/lifted bounds, certificates with a 1 mm guard band
│   ├── semantics/geometry.py    # vehicle footprint, drivable-area / red-light predicates, signed margins
│   ├── data/                    # NAVSIM log export and dataset
│   └── eval/rate.py             # rate accounting (level bits + depth header)
├── train_tokenizer.py           # Stage-1 geometric RVQ pretraining
├── train_pcsq.py                # Stage-2 P-CSQ + signed boundary loss (ablation)
├── train_policy.py              # learned token predictor (downstream)
├── experiments/                 # encoder comparison, certificate coverage, directional sensitivity, pair mining,
│                                # oracle tokenization, policy labels
├── scripts/                     # data export, bundles, run_*.sh pipelines, aggregation, statistics, latency
│                                # benchmarks, official PDM scoring, tables and figures
├── tests/                       # 48 unit tests (geometry, certificates, exactness of the certified search, ...)
├── results/                     # aggregated results: tables/, metrics/ (locks, paired tests), cert_latency/
└── docs/
    ├── REPRODUCE.md             # full pipeline, step by step
    └── DECISIONS.md             # pre-registered protocol decisions D01–D40
```

---

## ⚙️ 3. Installation

Environment of the experiments: Ubuntu, one NVIDIA RTX 4090 D, CUDA 12.4, Python 3.10, PyTorch 2.5.1+cu124,
NAVSIM v1.1 (commit `3e8291b`), nuplan-devkit v1.2.

```bash
git clone https://github.com/kang4u/TopoAction.git
cd TopoAction
conda create -n topoaction python=3.10 -y && conda activate topoaction
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Install [NAVSIM v1.1](https://github.com/autonomousvision/navsim) together with
[nuplan-devkit v1.2](https://github.com/motional/nuplan-devkit) following the NAVSIM installation guide, so that
`python -c "import navsim, nuplan"` works. They are needed for data export, the official drivable-area check and PDM
scoring. The tokenizer, the search and the unit tests run without them (one geometry test is skipped).

Data: nuPlan maps v1.0, the OpenScene/NAVSIM logs (`navtrain`, `test`) and the NAVSIM metric cache of `navtest`. Point
the scripts to them with the NAVSIM environment variables (defaults in brackets):

```bash
export NUPLAN_MAPS_ROOT=/path/to/nuplan/maps                 # [data/navsim/maps]
export OPENSCENE_DATA_ROOT=/path/to/openscene                # contains navsim_logs/{navtrain,test} [data/navsim/openscene]
export NAVSIM_EXP_ROOT=/path/to/exp                          # contains metric_cache/navtest [data/navsim/exp]
```

---

## 🚀 4. Usage

Run the unit tests (about 25 s; a GPU is used if present):

```bash
pytest -q
```

Encode a split with every encoder and compare them, e.g. SBRQ against fully labelled search at 32 bits:

```bash
python experiments/run_sbrq_comparison.py --ckpt checkpoints/rvq_K256_L4_s42/best.pt \
  --bundle data/processed/bundle_test_all.pkl --depth 4 --beam 8 --k-eval 16 --lam-b 0 --sigma 0.1 \
  --cert union --methods greedy,sbrq_bnb,em_full --batch 64 --tag demo
```

Time the certificate sets (lower bound only, + Lipschitz, + signed, both) and build the summary tables:

```bash
python scripts/bench_cert_latency.py --seeds 42,123,2026 --repeats 3
python scripts/cert_latency_report.py
```

The complete pipeline, from NAVSIM export to every reported table, is in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). The
protocol decisions are pre-registered in [`docs/DECISIONS.md`](docs/DECISIONS.md): splits, locked hyper-parameters,
seeds, statistics and thresholds, fixed before the test runs.

---

## 🙏 Acknowledgement

This work builds on [NAVSIM](https://github.com/autonomousvision/navsim),
[nuPlan](https://github.com/motional/nuplan-devkit) and [OpenScene](https://github.com/OpenDriveLab/OpenScene). We thank
their authors for releasing data, devkits and the official PDM scorer.

## 📝 Citation

The citation will be added when the paper is released.

## License

[MIT](LICENSE)
