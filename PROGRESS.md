# Progress log

Read this at the start of a session, and update it before ending one.

_Last updated: 2026-12-03_

## Done
- **Foundation** (commit `64bf375`): data loading and cleaning, features and labels, chronological splits
  in `splits/`, sliding windows, metrics, results log (`results/results.csv`), seeds, 26 passing tests.
- **Problem 2 baselines** (`scripts/p2_baselines.py`), RMSE on the same-city test split:

  | City | Ridge | Persistence |
  |---|---|---|
  | Davis | 13.07 | 14.81 |
  | Amherst | 21.34 | 19.04 |

  Davis validation RMSE (about 23.6) is much worse than its test RMSE, probably because the validation and
  test periods fall in different seasons. Worth mentioning in the report.
- **This laptop set up** (2026-12-03): `.venv` via pip (no uv), torch 2.14.1+cu130 sees the MX550, 26 tests pass.
- **Data overview** (`scripts/data_overview.py`): `results/data_summary.csv` + 7 `data_*.png` figures.
  Amherst is 26% overcast vs 6-9% elsewhere; albedo correlates +0.73 with power in Davis but -0.38 in Amherst (snow).
- **Problem 2 XGBoost** (`scripts/p2_xgboost.py`, tuned on validation, GPU): test RMSE mean over 3 seeds

  | City | XGBoost nolag | XGBoost lag |
  |---|---|---|
  | Davis | 11.98 ± 0.14 | 9.82 ± 0.12 |
  | Amherst | 20.08 ± 0.05 | 15.70 ± 0.03 |

  `scripts/p2_summary.py` rebuilds `results/p2_summary.csv` and `p2_compare*.png` from results.csv.
- **Problem 2 MLP** (`scripts/p2_mlp.py`, PyTorch on the MX550, ~2-6 s per run; the template for later
  PyTorch scripts): test RMSE Davis nolag 12.22 ± 0.26, lag **9.58 ± 0.07** (best in Davis);
  Amherst nolag 20.23 ± 0.19, lag 15.96 ± 0.11 (XGBoost lag 15.70 still best). Run with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` set to silence the determinism warning.
- **Shared model code** in `src/pvproj/models.py` (`make_xgb`, `MLP`, `train_mlp`, `to_matrix`); the
  refactored `p2_mlp.py` reproduces its earlier GPU results digit for digit.
- **Cross-city zero-shot** (`scripts/p2_cross_city.py`, Davis 6yr -> Huron/SB/La Jolla 6yr + Amherst 3yr):
  power / training-period capacity is essential (raw kW gives nRMSE ~1.2-1.3). Zero-shot XGBoost lag,
  Davis feature scaling: nRMSE 0.062 / 0.121 / 0.081 / 0.142 vs same-city ceiling 0.044 / 0.072 / 0.062 / 0.124;
  beats persistence except in Santa Barbara. Per-city feature scaling is worse everywhere. Davis's
  output per unit of GHI is flat across seasons (Dec/Jun 1.07) while the others swing 1.35-1.44: likely
  array tilt, which limits transfer (inference, not a known spec). Relevant for Problem 5.
- **3yr vs 6yr ablation + history curve** (`scripts/p2_ablation.py`): more history barely helps (-4% to +2%)
  except Santa Barbara (+20% worse). Cause: NSRDB cloud-type labels shift in 2016 in every city (code 0
  "clear" drops, code 1 "probably clear" jumps; clear-sky index flat). Without cloud-type columns SB 6yr
  = 3yr. All 2014-2016 test periods are after the shift; mention in Problems 1 and 3 too.
- **Random forest (W06) + k-NN (W04)** (`scripts/p2_rf_knn.py`): RF lag Davis 10.22 (lowest MAE 4.64),
  Amherst 16.22; k-NN weakest (Davis 13.80 k=10, Amherst 19.13 k=80).
- **Sequence models (W15)** (`scripts/p2_sequence.py`): LSTM K=1/3/6/12, GRU K=12, XGBoost on flattened
  windows; cross-day windows + new_day flag. Forecast (window only) beats persistence ~25% in both cities.
  Amherst best overall: XGBoost on 6-reading window + weather at t, 14.25 ± 0.08 (vs 15.70 single-step).
  LSTM/GRU never beat flattened XGBoost; LSTM gets worse with longer K in Davis.
- **Problem 1 classification** (`scripts/p1_classification.py`): 7 classifiers (logreg W03, k-NN W04,
  RBF SVM W05, RF W06, Gaussian NB W07, XGBoost, MLP W13 on GPU) x sky {strict, loose, strict_nocloud}
  + regime {nolag, lag}, Davis and Amherst. Best balanced accuracy: sky strict 0.827 (Davis XGBoost),
  0.827 (Amherst MLP); regime 0.965 Davis, 0.811 Amherst (RF lag). Loose (DHI/DNI) -> 0.99 = leak.
  Without cloud type, sky drops to 0.74 / 0.59. Naive Bayes worst (correlated features). Hardest
  classes: partly cloudy vs overcast, and medium regime.
- **Problem 3 dimension reduction** (`scripts/p3_dimension_reduction.py` + `scripts/p3_figures.py`,
  reducers in `src/pvproj/reduce.py`): PCA / kernel PCA / autoencoder at d = 2, 5, 10 -> logreg/XGBoost
  (sky, strict features) and ridge/XGBoost (power, lag features). Reduction never helps: PCA d=10 is
  within 0.01 balanced accuracy on sky but 14-25% worse RMSE on power. No PCA elbow (90% needs 15-17
  comps). Autoencoder reconstructs 12-26x better than PCA but predicts no better. Trustworthiness:
  t-SNE 0.997, UMAP 0.99, AE 0.96, KPCA 0.82-0.86, PCA 0.79.
- **Problem 4 semi-supervised** (`scripts/p4_semi_supervised.py`): p = 5/10/30/50/100% labels, power
  (self-training XGB, harmonic label propagation, AE-pretrained MLP) and sky (self-training XGB, label
  spreading, co-training). At 10%: AE pretraining beats supervised MLP by 3.3% (Davis) / 1.8% (Amherst)
  nRMSE, 2/3 seeds; at 5% by ~4%, 3/3 seeds. Self-training helps Amherst sky (+0.013 at 10%). Label
  propagation and co-training hurt everywhere. Supervised curves are nearly flat: labels aren't the
  bottleneck.
- **Problem 5 transfer** (`scripts/p5_transfer.py`): Davis 6yr -> Amherst/Huron/SB/La Jolla 3yr,
  k = 10/50/100/500/1000 target labels; zero-shot, few-shot (ridge/XGB/MLP), recalibration (linear,
  seasonal), fine-tuning (head/all), pooled XGBoost. Transfer beats both baselines at k >= 50 everywhere
  and at k = 10 except Amherst (negative transfer vs zero-shot there). Amherst k=100: pooled 17.66 vs
  zero-shot 18.52 vs few-shot 19.23. Zero-shot over-predicts in summer, under in winter at every target
  (consistent with tilt); recal slope ~1 (scale transfers).
- **Code review page** for Jack: https://claude.ai/artifact/UpGXnwfuG7HWV5HPLW7Gy2 (208 blocks, lecture links,
  47 likely questions, progress saved in the browser). Generator scripts live in the session scratchpad
  (walk/build.py); rebuild it if the code changes.
- **Report draft in Google Docs** (2026-12-03): "ECE 571 Final Report - PV Power Prediction",
  https://docs.google.com/document/d/1z8AB8uZ8EMbgOwfgGjVaKZeLpomvunwHKk_G895Cm3Y/edit . Source is
  report/report.html (pasted into Docs via Chrome); report/ECE571_PV_Report.docx is the Word version.
  15 pages in Docs: needs trimming to 12, 2-3 grid-forecasting citations, Jack's own edits.
- **Next:** slides for the 8-12 minute video (plan in the writeup doc), then record.
- **All five problems have results.** Remaining: report + slides + video, Jack's line-by-line review.
- **Course connections** to jackkamataris.com/ece571 lectures are in the writeup doc.
- **Don't run two experiment scripts at once:** `log_result` reads and rewrites results.csv, so
  simultaneous runs can drop rows (checked 2026-12-03: none were lost).
- **Snow case study** (`scripts/p2_case_snow.py`): Amherst 2020-10-31 clear sky but 0 kW until noon
  (albedo 0.87). Candidate for the video's "most interesting finding".
- **Writeup doc** for the report and video: https://claude.ai/artifact/Bp7YJNJs7LyZsxEAQFpCGy
  (report structure, data, protocol, Problem 2, figures index, slide plan, AI disclosure). Add each new
  result and figure there as it is made.

## Compute
- The professor said the models must run on a GPU.
- Jack's Dell Inspiron 2-in-1 has an NVIDIA MX550 (2 GB). That's plenty: the planned models have
  roughly 6k–85k parameters, and a full city of data is about 2 MB. Setup steps are in `README.md`,
  "GPU setup".
- The professor confirmed (2026-12-03) the MX550 is fine, so Turing is optional.
- Jack requested a WPI Turing HPC account on 2026-12-03 and is waiting on it. Turing uses SLURM
  (`ssh <user>@turing.wpi.edu`, needs the WPI network or the GlobalProtect VPN; `--gres=gpu:1`; the
  `academic` partition has A30s; `--account` is the course or professor's account, not the username). Docs:
  https://docs.turing.wpi.edu/.

## Next up
1. ~~XGBoost~~ done; Jack still to go through `p2_xgboost.py` line by line.
2. ~~MLP~~ done; Jack still to go through `p2_mlp.py` line by line.
3. ~~Cross-city zero-shot~~ and ~~3yr vs 6yr ablation~~ done.
4. ~~LSTM/GRU sequence models~~ done (cross_day=True, K up to 12). Problem 2 is complete.
5. ~~Problems 1, 3, 4 and 5~~ done. Next: write the report and slides from the writeup doc.

The deadline is close (12/09), so the plan is one solid classical model and one deep model per problem
before any extra sweeps. Leave time for the report.

## Open questions
- **Answered 2026-12-03:** "the paper" in the spec's "comparison to the paper's findings" is Jack's own report;
  there is no external paper.
- **Answered 2026-12-03:** the laptop GPU (MX550) satisfies the professor's GPU requirement; Turing is not needed.
- **Report:** needs a paragraph disclosing AI use.
