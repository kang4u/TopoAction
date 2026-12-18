# Reproducing the experiments

Run every step from the repository root. Shell pipelines use `${PYTHON:-python}`; they skip outputs that already
exist, so an interrupted step can be restarted. Decision numbers (Dxx) refer to [`DECISIONS.md`](DECISIONS.md), where
each protocol choice was fixed before the test runs. Seeds are 42, 123 and 2026 throughout.

Outputs go to `data/processed/`, `checkpoints/`, `outputs/metrics/`, `outputs/tables/`, `outputs/downstream/` and
`figures/`. None of them is tracked; the aggregated results of our runs are in `results/`.

```bash
mkdir -p outputs/logs outputs/metrics outputs/tables
```

## 0. Data and environment variables

See the README for the installation of NAVSIM v1.1 and nuplan-devkit v1.2, and for `NUPLAN_MAPS_ROOT`,
`OPENSCENE_DATA_ROOT` and `NAVSIM_EXP_ROOT`. The navtest metric cache is created with the NAVSIM metric-caching
script and is read from `$NAVSIM_EXP_ROOT/metric_cache/navtest`.

## 1. Export, splits and bundles (D01–D07)

```bash
python scripts/export_navsim.py --split navtest  --logs-dir $OPENSCENE_DATA_ROOT/navsim_logs/test     --out data/processed/navsim
python scripts/export_navsim.py --split navtrain --logs-dir $OPENSCENE_DATA_ROOT/navsim_logs/navtrain --out data/processed/navsim
python scripts/make_splits.py                          # session-grouped train / val / test lists (D03)
python scripts/build_bundle.py --split test            # boundary segments of every test sample -> bundle_test_all.pkl
python scripts/build_bundle.py --split val --n 4000    # validation subset used for tuning -> bundle_val_4000.pkl
python scripts/validate_dac_official.py                # drivable-area predicate vs. the official NAVSIM scorer
python scripts/semantic_stats.py --split navtest       # dataset statistics (bash scripts/run_semstats.sh for train/val)
```

## 2. Stage-1 tokenizer (D08–D09)

```bash
for K in 16 64 256; do for s in 42 123 2026; do
  python train_tokenizer.py --codebook-size $K --levels 4 --seed $s
done; done
```

## 3. Semantic distortion of a geometry-only tokenizer (RQ1, RQ2; D15–D19)

```bash
bash scripts/run_scsa_grid.sh && python scripts/aggregate_rq1.py         # natural flip rates per K, depth, seed
python experiments/run_directional_sensitivity.py --split test           # controlled toward / away / tangent drifts
python scripts/gate2_bootstrap.py                                        # log-clustered paired bootstrap
```

## 4. Encoders: tuning on validation, locked test protocol (D20–D26, D33)

```bash
bash scripts/run_g3_val_sweep.sh          # exact-evaluation budget x depth on val
bash scripts/run_g3_tune.sh               # lambda_b / sigma grid on val (D20)
cp results/metrics/locked_g3_hparams.json outputs/metrics/   # D21 lock: lowest val J_SRD (rule recorded in the file)
bash scripts/run_g3_test.sh               # greedy, geometry / semantic / symmetric / signed beams, 3 seeds x 4 depths
bash scripts/run_g3_full.sh               # SBRQ (certified search; certificate ablations) and fully labelled search
bash scripts/run_ablation_tune.sh && python scripts/select_hparams.py && bash scripts/run_ablation_test.sh   # D23/D24
bash scripts/run_ablation_b1.sh           # beam width one (D38)
python experiments/run_certificate_coverage.py   # coverage and soundness of the certificates on real candidates
python scripts/aggregate_g3.py            # -> outputs/tables/g3_test_summary.csv, g3_test_comparisons.json
python scripts/table2_ablation.py         # -> outputs/tables/table2_ablation.csv, table2_comparisons.json
```

## 5. Other vocabularies (D32, D36)

```bash
bash scripts/run_kmeans.sh && bash scripts/run_kmeans_test.sh
bash scripts/run_kdisk_test.sh
```

## 6. Adaptive depth (D35)

```bash
bash scripts/run_vardepth_test.sh     # equality check on val (certified == exact search, codes and depths), seed-42 sweep
bash scripts/run_vardepth_seeds.sh    # seeds 123 / 2026 with their own tokenizers
bash scripts/run_vardepth_sweep3.sh   # dense lambda_r sweep for seeds 123 / 2026
python scripts/rd_analysis.py         # -> outputs/tables/rd_curves.csv
bash scripts/run_hparam_bl.sh && python scripts/hparam_table.py   # B / L sweep on validation (D37)
```

## 7. Stage-2 training ablation: P-CSQ and signed boundary loss (D27–D28)

```bash
bash scripts/run_cf_mining.sh         # counterfactual pairs (test: Prop. 1 check; train / val: P-CSQ)
bash scripts/run_pcsq.sh              # val grid, three seeds of the selected setting and controls, test evaluation
                                      # (incl. irrecoverable aliasing on conflicting pairs, experiments/eval_pairs.py)
python scripts/aggregate_pcsq.py
```

## 8. Official NAVSIM PDMS: oracle re-encoding and learned predictor (D29–D31)

```bash
bash scripts/run_official_export.sh   # semantics of the official navtest tokens -> bundle_test_official.pkl
bash scripts/run_bev_export.sh        # TransFuser BEV semantic maps + ego status (predictor inputs)
bash scripts/run_oracle.sh            # encode the expert trajectory, decode, official PDM scoring
bash scripts/run_full_bundles.sh      # semantics of every train / val sample (predictor targets)
bash scripts/run_downstream.sh        # targets from greedy / SBRQ / P-CSQ codes, predictor training, scoring
python scripts/aggregate_downstream.py
```

## 9. Encoding time

Each benchmark requires an otherwise idle GPU.

```bash
python scripts/bench_latency.py           # all encoders, 2,048 navtest inputs, batches of 64, 3 repeats
python scripts/bench_latency_greedy.py
python scripts/bench_cert_latency.py      # certificate sets: lower bound only, + Lipschitz, + signed, both (D40)
python scripts/cert_latency_report.py     # decomposition of the speed-up, LaTeX tables in addenda/cert_latency/
```

`bench_cert_latency.py` also checks that every certificate set reproduces the stored per-trajectory outputs of
step 4 (exact-test counts and cMSE).

## 10. Tables and figures

```bash
python scripts/make_paper_tables.py       # LaTeX tables -> outputs/latex/
python scripts/method_instance.py && python scripts/fig_method.py
for f in teaser tradeoff asymmetry rd; do python scripts/fig_$f.py; done      # -> figures/
```
