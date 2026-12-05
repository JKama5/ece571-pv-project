> Working notes for the report and video, exported from the project's Claude writeup doc on 2026-12-05.
> The finished report is `report/report.html` (also `report/ECE571_PV_Report.docx`). Figures live in `results/figures/`.

# ECE 571 PV Project — Report & Presentation Writeup

Dec 3, 2026 · @Jack

## Report structure

The spec (section 7) asks for an 8–12 page PDF or DOCX report, an 8–12 minute narrated video over slides, and a runnable repo with `results.csv`. All three are due 11:59 pm on 12/09/2026, with a 20-point penalty per late day. This doc collects material for each required report section as the work gets done. Each finished experiment adds its method, numbers and figures here.

| Report section (spec §7) | Where the material is in this doc | Status |
| --- | --- | --- |
| Background | Background (draft below Course connections; needs 2–3 citations) | To write |
| Data description | Data and preprocessing | Drafted |
| Methods | One subsection per method under each Problem | Ridge, persistence, XGBoost |
| Experimental setup | Experimental protocol | Drafted |
| Results tables/figures | Problem sections + Figures index | Problem 2 in progress |
| Discussion | "What this shows" at the end of each Problem section | Problem 2 in progress |
| Limitations | Collected at the end of each Problem section | Started |
| Reproducibility | Experimental protocol (seeds, splits, environment) | Drafted |
| AI use disclosure | AI use disclosure draft | Drafted |

Grading weights from spec §6 decide where effort goes. Best metric vs baselines is 30 points. Correctness and reproducibility, breadth of methods, and analysis are 20 each. Report and video clarity is 10. Breadth means several classical methods plus at least one deep method per problem, plus an ablation table. The professor confirmed that "the paper" in "comparison to the paper's findings" is this report itself; there is no external paper to compare against. The analysis grade therefore rests on explaining why methods work, their failure modes, and how the findings across problems fit together.

## Course connections (ECE 571 lectures)

Every method so far comes straight from a lecture except XGBoost and the cross-city work, which extend W06 and W13 past what the course covers. Lecture titles and topics are from the [ECE571 study guides](https://jackkamataris.com/ece571). The report's Methods section can cite them as "builds on" or "extends".

| Project piece | Lecture | What it builds on | What goes beyond the lecture |
| --- | --- | --- | --- |
| Chronological train/val/test splits, early stopping on validation | [W02 Evaluating a model](https://jackkamataris.com/ece571/02-basic-concepts) | Train/validation/test, overfitting | Time-series data can't be shuffled or k-fold cross-validated, so splits are whole days in date order. The spring validation vs summer–winter test mismatch is a real-world caveat to W02's i.i.d. assumption. |
| Ridge baseline, feature scaling | [W03 Linear models](https://jackkamataris.com/ece571/03-linear-models), [W11 Regularization](https://jackkamataris.com/ece571/11-regularization) | Least squares, feature scaling, L2 penalty, choosing λ | λ (α) chosen by cross-validation over 13 values |
| XGBoost | [W06 Decision trees, bagging and random forests](https://jackkamataris.com/ece571/06-trees-forests) | Trees, greedy splits, threshold splits on continuous features, tree variance | *Boosting* is not in the course. W06 combines trees by bagging (independent trees, averaged); boosting adds trees in sequence, each fit to the remaining error. Row and column subsampling borrows the random-forest idea. |
| MLP | [W13 The multilayer perceptron and backpropagation](https://jackkamataris.com/ece571/13-mlp), [W11](https://jackkamataris.com/ece571/11-regularization) | Hidden layers, ReLU, backprop via the chain rule, non-convex training | Regularization by dropout and early stopping (both W11). The Adam optimizer and mini-batches go past plain gradient descent. |
| Cross-city zero-shot, 3yr vs 6yr ablation, cloud-label shift | W02 (generalization) | Generalization to unseen data | Distribution shift (new city, relabeled feature) is not a lecture topic; it's the project's own analysis. It sets up Problem 5. |
| *LSTM and GRU* on K-step windows (Problem 2 sequence variant) | [W15 Recurrent neural networks and LSTM](https://jackkamataris.com/ece571/15-rnn-lstm) | Unrolling, BPTT, vanishing gradients, LSTM gates, GRU, gradient clipping | — |
| *P*roblem 1 classifiers (done) | [W03](https://jackkamataris.com/ece571/03-linear-models) logistic regression, [W04 k-NN](https://jackkamataris.com/ece571/04-knn), [W05 SVM](https://jackkamataris.com/ece571/05-svm), [W06](https://jackkamataris.com/ece571/06-trees-forests) random forest, [W07 Naive Bayes](https://jackkamataris.com/ece571/07-naive-bayes), [W13](https://jackkamataris.com/ece571/13-mlp) MLP; W02 metrics | Confusion matrix, precision/recall/F1, class imbalance | Balanced accuracy and macro-F1 for imbalanced sky classes |
| *P*roblem 3 dimension reduction (done) | [W10 PCA, kernel PCA and ICA](https://jackkamataris.com/ece571/10-pca), [W13](https://jackkamataris.com/ece571/13-mlp) for the autoencoder | Explained variance, reconstruction error, kernel PCA | Autoencoder and t-SNE/UMAP are not lecture topics |
| *P*roblem 4 semi-supervised (done) | [W12 Semi-supervised learning](https://jackkamataris.com/ece571/12-semi-supervised); [W09 GMM and EM](https://jackkamataris.com/ece571/09-gmm) | Self-training (label flipping), co-training, label propagation; EM with missing labels | — |
| *P*roblem 5 transfer (done) | [W13](https://jackkamataris.com/ece571/13-mlp) (fine-tuning a trained network) | Training a network from a starting set of weights | Transfer learning is not a lecture topic |
| Possible extra: k-means clusters of weather regimes as features | [W08 K-means clustering](https://jackkamataris.com/ece571/08-kmeans) | Lloyd's algorithm, choosing k by elbow/silhouette | — |

**Added for breadth:** a random forest ([W06](https://jackkamataris.com/ece571/06-trees-forests): bagging, bootstrap samples, random feature subsets, out-of-bag error) and k-NN regression ([W04](https://jackkamataris.com/ece571/04-knn): choosing k, distance weighting, curse of dimensionality) are now in Problem 2. SVM ([W05](https://jackkamataris.com/ece571/05-svm)) will come in through Problem 1. W14 (CNNs) could appear as a 1-D convolution over the window if time allows. W16 (reinforcement learning) doesn't fit this data.

## Background (draft for the report)

Photovoltaic output can't be scheduled the way a gas plant's can: it follows the sun and the clouds, and it can change by more than half within 30 minutes. In Amherst's cloudiest test week the array jumps from about 27 to 77 kW between two consecutive half-hour readings (`p2_xgb_weeks_amherst_3yr_lag.png`). Grid operators use very-short-term forecasts, minutes to an hour ahead, to balance load, smooth these ramps, avoid voltage flicker, and decide when to charge or discharge storage (spec §1). This project predicts a PV array's output 30 minutes ahead and studies how far those predictions carry across seasons, years and cities.

The data pairs NSRDB satellite-derived weather (irradiance, clear-sky irradiance, cloud type, temperature, humidity, wind, pressure) with measured array output for five US sites, 11 readings a day from 10:00 to 15:00. The spec frames five learning problems on it: classification of sky condition and output regime, regression of output power, dimension reduction, semi-supervised learning with few labels, and transfer from a data-rich city (Davis) to data-poor ones.

Three questions run through the results:

1. How much of the output is predictable from current weather alone, and how much needs the array's own recent behavior (lags, sequence models)?
2. What breaks when the conditions change: a new city (array size and tilt), a new year (the 2016 cloud-label change), or the panels themselves (snow)?
3. Which methods from the course help on which question?

*To add before submission:* 2–3 citations for the grid-operations motivation. ("The paper" in spec §6 is this report, per the professor.)

## Data and preprocessing

The workbook has 9 sheets: five cities with 3 years of data and four cities with 6 years. Each sheet has 11 readings per day, every 30 minutes from 10:00 to 15:00 local solar time, with no missing days. Output power varies about 3.6× in scale across cities, from a 72 kW peak in La Jolla to 263 kW in Davis. That is why every cross-city comparison uses nRMSE. All numbers below come from `scripts/data_overview.py`, which also writes them to `results/data_summary.csv`.

| Sheet | Rows | Days | Dates | Mean power (kW) | Max power (kW) | Overcast / partly / clear | corr(power, GHI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Amherst 3yr | 12,056 | 1,096 | 2018-01-01 to 2020-12-31 | 60.9 | 132.0 | 26% / 32% / 42% | 0.80 |
| Davis 3yr | 12,056 | 1,096 | 2014-01-01 to 2016-12-31 | 163.3 | 258.7 | 9% / 18% / 73% | 0.97 |
| Huron 3yr | 12,056 | 1,096 | 2014-2016 | 50.0 | 76.6 | 6% / 17% / 78% | 0.94 |
| Santa Barbara 3yr | 12,056 | 1,096 | 2014-2016 | 49.8 | 76.3 | 6% / 16% / 78% | 0.74 |
| La Jolla 3yr | 12,056 | 1,096 | 2014-2016 | 48.4 | 72.3 | 6% / 21% / 73% | 0.85 |
| Davis 6yr | 24,112 | 2,192 | 2011-01-01 to 2016-12-31 | 164.0 | 262.8 | 9% / 17% / 75% | 0.97 |
| Huron 6yr | 24,112 | 2,192 | 2011-2016 | 50.1 | 77.0 | 6% / 16% / 78% | 0.93 |
| Santa Barbara 6yr | 24,112 | 2,192 | 2011-2016 | 49.1 | 76.7 | 8% / 15% / 78% | 0.75 |
| La Jolla 6yr | 24,112 | 2,192 | 2011-2016 | 47.3 | 72.3 | 7% / 22% / 72% | 0.84 |

**Findings to put in the report:**

- **Amherst is the hard city.** It's overcast 26% of the time vs 6–9% elsewhere. Its power tracks GHI much less closely (r = 0.80 vs 0.97 in Davis), so irradiance alone explains less.
- **Albedo flips sign in Amherst.** It correlates +0.73 with power in Davis but −0.38 in Amherst. Most likely high albedo in Amherst means snow, which reflects light but also covers the panels. That's a concrete case where a feature means different things in different cities, which matters for transfer (Problem 5).
- **Santa Barbara's power tracks GHI only loosely (r = 0.74)** for a sunny coastal city. Possible causes are marine-layer fog or the array's tilt. Worth one sentence of discussion; it hasn't been tested.
- **The 3-year sheets are exactly the last 3 years of the 6-year sheets.** Amherst is the exception: it has only 2018–2020.

**Preprocessing (the spec §3.2 recipe, as implemented in `src/pvproj/`):**

1. Column names are converted to snake\_case and a timestamp is built from Year–Minute (`data.py`).
2. Amherst's 4 missing power readings (2020-07-06, 10:00–11:30) are interpolated within that day and flagged `power_imputed`. Flagged rows are never used as test targets.
3. Engineered features (`features.py`):
   - clear-sky index k = GHI / clear-sky GHI, clipped to \[0, 1.5\]
   - sin/cos of hour and day-of-year, and sin/cos of wind direction (angles wrap around)
   - one-hot cloud type over a fixed list of codes 0–12, so every city gets the same columns
   - power lags t−1 and t−2 that never cross the overnight gap, so lags at 10:00 are missing
4. The raw year is never a feature, because it can't generalize to unseen years or cities.
5. Scalers are fit on training rows only, inside an sklearn `Pipeline` (or the equivalent for PyTorch).

Figures from this section: `data_power_by_city.png`, `data_daily_profile.png`, `data_seasonality.png`, `data_power_vs_ghi.png`, `data_sky_classes.png`, `data_feature_corr.png` (all in `results/figures/`).

![Output power vs GHI, Davis r = 0.97, Amherst r = 0.80](../results/figures/data_power_vs_ghi.png)

![Sky-condition class shares per city](../results/figures/data_sky_classes.png)

![Feature correlation with power, Davis vs Amherst](../results/figures/data_feature_corr.png)

## Experimental protocol

Every method uses the same chronological whole-day split, the same 3 seeds and the same metrics. The split indices are saved in `splits/*.json`, so every model is scored on identical rows. This section is the report's "Experimental setup" and most of its "Reproducibility" section.

**Splits** (`splits.py`): the first 80% of days are train + validation, and the last 20% are test. Validation is the last 10% of the train + validation days. Days are never cut in half, and the data is never shuffled.

| Sheet | Train | Validation | Test |
| --- | --- | --- | --- |
| Davis 3yr | 2014-01-01 to 2016-02-28 (789 days) | 2016-02-29 to 2016-05-26 (88 days) | 2016-05-27 to 2016-12-31 (219 days) |
| Amherst 3yr | 2018-01-01 to 2020-02-28 (789 days) | 2020-02-29 to 2020-05-26 (88 days) | 2020-05-27 to 2020-12-31 (219 days) |
| 6yr sheets | 1,579 days | 175 days | 438 days, from 2015-10-21 |

**Limitation to state:** the validation period is always spring (Mar–May), but the test period is summer to winter (late May–Dec). Seasons differ, so validation error doesn't predict test error well. Davis ridge: validation RMSE 23.6 vs test RMSE 13.1.

**Setups** (spec §3.1):

- *Same-city:* train and test inside one sheet (Davis 3yr and Amherst 3yr).
- *Cross-city zero-shot:* train on Davis 6yr, test on Huron, Santa Barbara and La Jolla.
- *3yr vs 6yr ablation:* both models are tested on the same period, the last 20% of the 3-year days. Only the amount of training history differs (`ablation_split`).

**Metrics** (`metrics.py`): RMSE and MAE in kW, plus nRMSE = RMSE / (max − min of the true test values), so cities of different size can be compared. Rows flagged `power_imputed` are dropped before scoring.

```latex
\mathrm{RMSE}=\sqrt{\tfrac{1}{n}\sum_i (y_i-\hat y_i)^2},\qquad \mathrm{MAE}=\tfrac{1}{n}\sum_i |y_i-\hat y_i|,\qquad \mathrm{nRMSE}=\frac{\mathrm{RMSE}}{\max y-\min y}
```

**Leakage rules:**

- Hyperparameters are tuned on validation only; the test split is used only for the final numbers.
- Scalers and tercile cut points are fit on training rows only.
- Lag features never cross the overnight gap.
- GHI, clear-sky GHI and k are never inputs for the sky-condition label.

**Reproducibility:**

- Seeds 0, 1 and 2 (`seeds.py`); every result is reported as mean ± std.
- Every run is appended to `results/results.csv` with its git commit and hyperparameters.
- Environment: Windows 11, Python 3.11, torch 2.14.1+cu130 on an NVIDIA GeForce MX550 (2 GB). The professor confirmed this laptop GPU meets the course's GPU requirement. Deep models (MLP, LSTM/GRU, autoencoders) and XGBoost train on it; each run's device and training time are logged in \`results.csv\`. Package versions are pinned in `requirements.txt`.
- To run: create `.venv`, `pip install -r requirements.txt` with the CUDA index (README "GPU setup"), then `python scripts/<experiment>.py <city>`.

Figure: `data_splits.png` (a timeline of train / validation / test per city).

![Chronological train, validation and test periods per city](../results/figures/data_splits.png)

## Problem 2: regression (same-city)

Once recent power is an input, every learned model except k-NN beats both baselines in both cities. In Davis the MLP with lags is best: test RMSE 9.58 ± 0.07 kW, vs 13.07 for ridge and 14.81 for persistence. In Amherst a sequence model is best: XGBoost on a 6-reading window plus the current weather reaches 14.25 ± 0.08 kW, 9% better than single-step XGBoost (15.70) and 25% better than persistence (19.04). Recent history helps in Amherst because clouds there change over several readings. Amherst stays about 3× harder in nRMSE (0.112 vs 0.038).

### How each method works

**Persistence.** Predict that power 30 minutes from now equals power now (ŷₜ = yₜ₋₁). It's the standard reference for very-short-term forecasting: a model that can't beat it adds nothing. It's undefined at 10:00, so it's scored on the 10 later steps.

**Ridge.** Linear regression with an L2 penalty α‖w‖² that shrinks the weights. Inputs are standardized, and α is picked from 13 values (10⁻³ to 10³) by cross-validation on the training rows. It has no lags, so it predicts from the current weather only. It can only fit a straight-line relationship, while power responds to irradiance in a curved, saturating way.

**XGBoost (gradient-boosted trees).** It builds an ensemble of small decision trees one at a time. Each new tree is fit to the residuals the trees so far still get wrong, and its output is added in, scaled by the learning rate η:

```latex
\hat y^{(m)}(x) = \hat y^{(m-1)}(x) + \eta\, f_m(x), \qquad f_m = \arg\min_f \sum_i \big(y_i - \hat y^{(m-1)}(x_i) - f(x_i)\big)^2 + \Omega(f)
```

Why it suits this data:

- Trees split on thresholds, so they capture non-linear effects without feature scaling, such as power saturating at high GHI.
- Missing values are handled natively. Each split learns which side the NaN rows go to, so the missing 10:00 lags need no filling.
- Interactions such as "high GHI but high albedo" come from stacked splits.

**Setup in `scripts/p2_xgboost.py`:**

- *Fixed settings:* up to 3,000 trees, with early stopping after 100 rounds without validation improvement. Each tree sees a random 80% of rows and 80% of features, so the 3 seeds give different models. Training runs on the GPU (`device="cuda"`).
- *Tuned on validation with seed 0:* `max_depth` ∈ {3, 5, 7} × learning rate ∈ {0.03, 0.1}.
- *Two feature sets:* `nolag` uses the same 34 inputs as ridge, for a fair comparison. `lag` adds power at t−1 and t−2, so it can be compared with persistence.

| City | Features | Chosen depth / η | Trees (seed 0) | Validation RMSE (kW) |
| --- | --- | --- | --- | --- |
| Davis | nolag | 3 / 0.1 | 241 | 21.31 |
| Davis | lag | 5 / 0.1 | 87 | 17.41 |
| Amherst | nolag | 5 / 0.1 | 27 | 19.10 |
| Amherst | lag | 5 / 0.03 | 109 | 14.79 |

The full tuning grids are in `results/p2_xgb_tuning_<city>_3yr_<features>.csv`. Deeper trees (depth 7) were worst in every grid: on about 8,700 training rows they overfit.

**MLP (multilayer perceptron, PyTorch, GPU).** A stack of fully connected layers. Each hidden layer computes h = ReLU(W·x + b), then dropout. The last layer outputs one number, the predicted power. Training uses the Adam optimizer on mean squared error: each mini-batch of 256 rows gives a loss, backpropagation computes the gradient for every weight, and each weight moves a small step downhill.

```latex
h^{(1)}=\mathrm{ReLU}(W_1x+b_1),\quad h^{(2)}=\mathrm{ReLU}(W_2h^{(1)}+b_2),\quad \hat y = w_3^\top h^{(2)}+b_3,\qquad \mathcal L=\tfrac1n\sum_i (y_i-\hat y_i)^2
```

What the script (`scripts/p2_mlp.py`) has to handle that trees don't:

- *No NaN inputs.* The missing 10:00 lags are set to 0, and a 0/1 `lag_missing` column marks those rows.
- *Scaling.* Inputs and the target are standardized with scalers fit on training rows. Predictions are converted back to kW before scoring.
- *Early stopping by hand.* Validation MSE is computed after every epoch. The best weights are kept, and training stops after 30 epochs without improvement (at most 500).
- *Regularization:* dropout 0.1.
- *Tuning grid on validation with seed 0:* hidden width ∈ {64, 128} × depth ∈ {2, 3} × learning rate ∈ {0.001, 0.003}.

In every case the chosen network has 2 hidden layers, with 6.5k–21k parameters. Each run takes 2–6 s on the MX550 GPU, with the whole dataset held in GPU memory. Run times are logged in `results.csv` as evidence for the GPU requirement.

| City | Features | Chosen width × depth / lr | Parameters | Best epoch (seed 0) | Validation RMSE (kW) |
| --- | --- | --- | --- | --- | --- |
| Davis | nolag | 128 × 2 / 0.003 | 21,121 | 3 | 20.40 |
| Davis | lag | 64 × 2 / 0.003 | 6,657 | 26 | 16.59 |
| Amherst | nolag | 64 × 2 / 0.003 | 6,465 | 1 | 18.53 |
| Amherst | lag | 64 × 2 / 0.001 | 6,657 | 28 | 14.87 |

**Random forest (W06).** Bagging: 300 deep trees, each grown on a bootstrap sample of the training rows. Each split chooses from a random subset of features, a fraction set by `max_features`. The prediction is the average over trees, which cancels much of a single tree's variance. Out-of-bag R² (each row scored only by trees that didn't see it) is 0.976 for Davis lag and 0.870 for Amherst lag. Tuned on validation: `max_features` ∈ {0.33, 0.6, 1.0} × `min_samples_leaf` ∈ {1, 5} (`scripts/p2_rf_knn.py`). Contrast with XGBoost: a forest averages independent trees, while boosting adds trees in sequence, each correcting the last.

**k-NN regression (W04).** Predict the average power of the k training rows nearest in standardized feature space, with uniform or distance weights. Chosen on validation from k ∈ {1, 3, 5, 10, 20, 40, 80, 160, 320}: k = 10 for Davis and k = 80 for Amherst, both with distance weights. At k = 1 training RMSE is 0, because the model memorizes the training set; validation error then falls as k grows. Amherst needs 8× more neighbors because its cloudy weather makes nearby points in feature space disagree more about power.

### Results (test, mean ± std over seeds 0, 1, 2)

| City | Method | Rows scored | RMSE (kW) | MAE (kW) | nRMSE |
| --- | --- | --- | --- | --- | --- |
| Davis | Persistence | steps 1–10 | 14.81 | 11.05 | 0.059 |
| Davis | k-NN nolag (k = 10) | all | 14.19 | 8.89 | 0.056 |
| Davis | k-NN lag (k = 10) | all | 13.80 | 8.51 | 0.055 |
| Davis | Ridge | all | 13.07 ± 0.00 | 7.25 | 0.052 |
| Davis | Random forest nolag | all | 12.35 ± 0.02 | 5.76 | 0.049 |
| Davis | MLP nolag | all | 12.22 ± 0.26 | 6.86 | 0.049 |
| Davis | XGBoost nolag | all | 11.98 ± 0.14 | 6.29 | 0.048 |
| Davis | Random forest lag | all | 10.22 ± 0.01 | **4.64** | 0.041 |
| Davis | XGBoost on 3-reading window + weather at t | all | 10.03 ± 0.03 | 4.98 | 0.040 |
| Davis | XGBoost lag | all | 9.82 ± 0.12 | 4.86 | 0.039 |
| Davis | MLP lag | all | **9.58 ± 0.07** | 5.18 | **0.038** |
| Amherst | k-NN nolag (k = 80) | all | 21.17 | 14.92 | 0.166 |
| Amherst | Ridge | all | 21.34 ± 0.00 | 15.01 | 0.168 |
| Amherst | MLP nolag | all | 20.23 ± 0.19 | 13.99 | 0.159 |
| Amherst | XGBoost nolag | all | 20.08 ± 0.05 | 14.06 | 0.158 |
| Amherst | Random forest nolag | all | 20.02 ± 0.03 | 13.23 | 0.157 |
| Amherst | k-NN lag (k = 80) | all | 19.13 | 13.40 | 0.150 |
| Amherst | Persistence | steps 1–10 | 19.04 | 12.42 | 0.150 |
| Amherst | Random forest lag | all | 16.22 ± 0.01 | 10.37 | 0.128 |
| Amherst | MLP lag | all | 15.96 ± 0.11 | 10.92 | 0.125 |
| Amherst | XGBoost lag | all | 15.70 ± 0.03 | 10.61 | 0.123 |
| Amherst | GRU, 12-reading window + weather at t | all | 14.30 ± 0.31 | 9.73 | 0.112 |
| Amherst | XGBoost on 6-reading window + weather at t | all | **14.25 ± 0.08** | **9.41** | **0.112** |

Roughly worst to best within each city (persistence is placed by its steps 1–10 score). The window models are from the sequence subsection below and are scored on the same test rows.

Ridge and persistence are deterministic, so their std is 0. The table is regenerated by `scripts/p2_summary.py` into `results/p2_summary.csv`.

![Problem 2 same-city test RMSE for all single-step methods](../results/figures/p2_compare.png)

![XGBoost lag predicted vs true, Davis test](../results/figures/p2_xgb_pred_vs_true_davis_3yr_lag.png)

![XGBoost learning curve, Davis lag](../results/figures/p2_xgb_learning_curve_davis_3yr_lag.png)

![MLP learning curve, Davis lag: validation bottoms out at epoch 26 while training loss keeps falling](../results/figures/p2_mlp_learning_curve_davis_3yr_lag.png)

### What this shows

- **Non-linearity is worth about 8%; recent power is worth 18–22% more.** In Davis, going from ridge to nolag XGBoost cuts RMSE 8% (13.07 to 11.98). Adding lags cuts another 18% (11.98 to 9.82). In Amherst the lag gain is larger, 22% (20.08 to 15.70). Clouds there make the weather features less informative, so the last observed output carries more.
- **The weather features alone can't beat persistence in Amherst.** Ridge (21.34) and nolag XGBoost (20.08) both lose to "same as 30 minutes ago" (19.04). In Davis they both win. This is a clear sunny-vs-cloudy contrast for the report.
- **GHI dominates.** In the Davis lag model, GHI accounts for 71% of total split gain, power\_lag1 for 11%, the clear-sky index for 6%, and zenith for 3% (`p2_xgb_importance_*.png`).
- **Errors are spread across the day in Amherst** (12.6–18.0 kW by half hour). The worst bars are 10:00, where there's no lag, and 14:00. Davis is mostly sunny, so its errors are concentrated on cloudy days (`p2_xgb_weeks_*.png`).
- **Seeds barely matter** (std at most 0.14 kW). Differences between methods are 10–100× larger than the seed noise, so the ranking is reliable.

**MLP vs XGBoost.** The two finish within 0.3 kW RMSE of each other on every setup, and the winner flips by city. The MLP has lower RMSE in Davis, but XGBoost has lower MAE in both cities. The MLP makes fewer large misses but more small ones; trees fit the many easy clear-sky rows almost exactly. The MLP varies more across seeds (std up to 0.26 kW vs 0.14). Its learning curve shows the usual overfitting pattern: training loss keeps falling, but validation loss bottoms out early (epoch 26 for Davis lag), which is what early stopping is for. With about 8,700 training rows and 34–37 inputs, the inputs already carry most of the signal, so model class matters less than whether recent power is included. That points to the sequence models as the next place to gain.

**Bagging vs boosting vs neighbors.** The random forest lands between nolag and lag XGBoost on RMSE but has the lowest MAE in Davis (4.64 kW): averaging deep trees nails the many easy clear-sky rows. Boosting still wins RMSE in both cities (Davis 9.82 vs 10.22, Amherst 15.70 vs 16.22): it fixes the hard cloudy rows that a forest averages away. k-NN is the weakest learned model, worse than ridge in Davis. With 34–37 standardized features, the nearest neighbors are often not close in the ways that matter (time of day, GHI). That's the curse of dimensionality from W04.

![k-NN train and validation RMSE vs k, Amherst](../results/figures/p2_knn_k_sweep_amherst_3yr.png)

![XGBoost feature importance, Davis lag](../results/figures/p2_xgb_importance_davis_3yr_lag.png)

![Sunniest and cloudiest Amherst test weeks, truth vs XGBoost](../results/figures/p2_xgb_weeks_amherst_3yr_lag.png)

### Case study: snow on the panels (Amherst, 2020-10-30/31)

On 2020-10-30, Amherst's surface albedo jumps from 0.13 to 0.87 and the temperature falls to about 0 °C: snow. On 2020-10-31 the sky is perfectly clear (GHI = clear-sky GHI, 547–622 W/m² all morning), yet the array produces 0.0 kW until 12:00. Output then climbs to 88 kW by 13:30 as the snow slides or melts off.

- The lag model predicts 74 kW at 10:00, because the sky is clear and no earlier reading that day shows the panels are dead.
- From 10:30 on, the t−1 lag sees the zero output and the prediction collapses toward it.
- The weather features don't describe the panels, which is a limit of any model trained only on them.

| Features | Test rows with albedo > 0.5 | RMSE on snow rows | RMSE without snow rows | Share of squared error from snow |
| --- | --- | --- | --- | --- |
| nolag | 143 of 2,405 (13 days) | 21.87 | 20.04 | 7.0% |
| lag | 143 of 2,405 (13 days) | 10.47 | 15.93 | 2.7% |

With lags, snow rows actually become *easier* than average: once output is near zero, "same as last reading" is very accurate. The bigger source of Amherst error is fast-moving clouds. Candidate for "the single most interesting finding" in the video. Figure: `p2_case_snow_amherst.png`; script: `scripts/p2_case_snow.py`.

![Amherst snow storm Oct 30-31 2020: clear sky, zero output](../results/figures/p2_case_snow_amherst.png)

### Cross-city zero-shot (Davis 6yr → unseen cities)

The Davis model transfers to new cities only after power is divided by each city's capacity. With that, zero-shot XGBoost reaches nRMSE 0.062–0.142, about 1.2–1.7× worse than a model trained on the target city itself. It beats persistence in Huron, La Jolla and Amherst, but not Santa Barbara. Without the capacity normalization, the Davis model predicts Davis-sized output (about 210 kW where Huron makes about 70 kW), and nRMSE is 1.2–1.3.

**Setup** (`scripts/p2_cross_city.py`):

- *Training:* Davis 6yr only, with early stopping on Davis validation. Hyperparameters are the Davis-tuned ones (XGBoost depth 5 / η 0.1; MLP 64 × 2 / lr 0.003), never re-tuned on a target.
- *Testing:* each target's own test split, 2015-10-21 to 2016-12-31 for the 6yr sheets and 2020-05-27 to 2020-12-31 for Amherst.
- *Capacity normalization:* target = power / capacity, where capacity = the max power in that city's *training* period. That's 262.8 kW for Davis, 77.0 for Huron, 76.7 for Santa Barbara, 72.3 for La Jolla and 132.0 for Amherst. Lags are scaled the same way, and predictions are multiplied back by the target's capacity. The assumption: an operator knows their array's rated size.
- *Two feature-scaling variants:*
  - *source:* every city is standardized with Davis's statistics.
  - *per\_city:* each city is standardized with its own training-period weather. This uses no target labels, so it is still zero-shot.

| Target | Persistence (steps 1–10) | Zero-shot XGBoost lag, source | Zero-shot MLP lag, source | Zero-shot XGBoost lag, per\_city | Same-city XGBoost lag (ceiling) |
| --- | --- | --- | --- | --- | --- |
| Huron | 5.26 / 0.071 | **4.60 / 0.062** | 4.63 / 0.062 | 6.05 / 0.081 | 3.28 / 0.044 |
| La Jolla | 5.98 / 0.087 | **5.55 / 0.081** | 6.01 / 0.088 | 7.17 / 0.105 | 4.24 / 0.062 |
| Santa Barbara | **6.57 / 0.089** | 8.92 / 0.121 | 9.00 / 0.122 | 9.89 / 0.134 | 5.35 / 0.072 |
| Amherst | 19.04 / 0.150 | **18.10 / 0.142** | 19.28 / 0.152 | 26.56 / 0.209 | 15.78 / 0.124 |

Values are test RMSE in kW / nRMSE, mean over 3 seeds; zero-shot std is at most 0.006 nRMSE. The best zero-shot result per row is bold. Every number is in `results/p2_cross_city_summary.csv`.

![Cross-city zero-shot nRMSE per target and variant](../results/figures/p2_cross_city_nrmse.png)

![Huron week: raw-kW Davis model predicts \~210 kW, capacity-normalized model tracks the truth](../results/figures/p2_cross_city_normalization_huron.png)

![Zero-shot predicted vs true for each target city](../results/figures/p2_cross_city_pred_vs_true.png)

**What this shows:**

- **Per-city normalization of the target is essential; per-city normalization of the features hurts.** Irradiance in W/m² means the same thing in every city. Re-standardizing each city erases real differences, such as Amherst's lower irradiance, and the model misreads them. The source-scaled models are better for every target.
- **Trees and the MLP transfer about equally well**: within 0.01 nRMSE on three targets. The MLP is worse in Amherst (0.152 vs 0.142).
- **Lags matter even more across cities.** Without lags, zero-shot nRMSE rises to 0.08–0.18. The last reading carries the target array's own behavior, which the Davis weather mapping can't know.
- **Why Santa Barbara transfers worst: probably array tilt.** Clear-sky output per unit of GHI, as a ratio of December to June, is 1.07 in Davis but 1.35–1.44 at the other sites, highest in Santa Barbara. Davis's array behaves as if nearly flat or sun-tracking, while the others behave like tilted panels that favor the low winter sun. A Davis model learns power ≈ GHI with no seasonal tilt gain, so it under-predicts winter and over-predicts summer at tilted sites. This is an inference from the data, not a known spec of the arrays. It matters again for Problem 5 (transfer).
- **Dropping cloud type doesn't fix Santa Barbara's zero-shot gap** (8.92 → 8.97 kW). Its problem here is geometry, not the 2016 label shift described below.

### 3-year vs 6-year ablation

More history barely helps. With the same 2016 test period, going from 3 to 6 years of training changes XGBoost lag RMSE by between −4% (Davis, 9.82 → 9.42 kW) and +2% (Huron). Santa Barbara is the exception: it gets 20% *worse* (4.60 → 5.53 kW). The cause is a change in how the data labels clouds in 2016, not in the weather or the array. Without the cloud-type features, Santa Barbara 6yr matches 3yr (4.61 vs 4.70 kW).

**Setup** (`scripts/p2_ablation.py`, using `splits.ablation_split`):

- Both models are scored on the same rows: the last 20% of the 3-year sheet's days, 2016-05-27 to 2016-12-31.
- 3yr trains on 789 days (from 2014-01-01); 6yr trains on 1,776 days (from 2011-01-01). Validation is the last 10% of each training period.
- Methods: ridge, XGBoost lag and MLP lag, with the Davis-tuned hyperparameters.
- A history curve also trains XGBoost lag on the last 1, 2, 3, 4 or 5 years before the test period.

| City | Ridge 3yr → 6yr | XGBoost lag 3yr → 6yr | MLP lag 3yr → 6yr |
| --- | --- | --- | --- |
| Davis | 13.07 → 13.96 | 9.82 → **9.42** | 9.58 → 9.51 |
| Huron | 3.50 → 3.72 | **2.60** → 2.66 | 2.65 → 2.70 |
| Santa Barbara | 8.76 → 11.02 | **4.60** → 5.53 | 4.85 → 5.53 |
| La Jolla | 6.45 → 6.51 | 4.15 → **4.12** | 4.18 → 4.17 |

Values are test RMSE in kW, mean over 3 seeds (std at most 0.17). Tables: `results/p2_ablation_summary.csv` and `results/p2_history_curve.csv`.

![3yr vs 6yr test RMSE for ridge, XGBoost lag and MLP lag](../results/figures/p2_ablation_3yr_vs_6yr.png)

![Test RMSE vs years of training history; Santa Barbara rises steadily](../results/figures/p2_history_curve.png)

**The history curve:**

- Going from 1 to 2 years helps every city, by 1.7% (Davis) to 4.1% (La Jolla). After that the curve is flat for Davis, Huron and La Jolla.
- Santa Barbara gets steadily worse from 3 years on, reaching +13% at 5 years.
- The flat curve means the model is limited by the information in the inputs, not by the amount of data. That's another reason to expect gains from sequence models rather than more history.

**Tracking down Santa Barbara.** Three hypotheses were tested in order:

1. *The array degraded or changed:* rejected. Clear-sky output per unit of GHI is flat within ±1.5% from 2011 to 2016 in all four cities.
2. *Early stopping picks a different model with a longer validation period:* rejected. With a fixed number of trees (50–400), 6yr is still worse at every count (5.20–5.45 vs 4.62–4.73 kW).
3. *The cloud-type labels changed:* confirmed. In 2016, the share of rows coded 0 ("clear") falls and code 1 ("probably clear") jumps in every city. In Santa Barbara, code 0 drops from about 70% to 28% and code 1 rises from about 4% to 46%. The clear-sky index (actual cloudiness) barely moves: mean k is 0.892 in 2016 vs 0.857–0.913 before. So the labeling changed, not the sky, most likely a change in the NSRDB cloud product. A model trained on 2011–2015 learned what code 0 and code 1 used to mean. Removing the 13 cloud-type columns closes the gap (5.53 → 4.61 kW).

![Share of cloud type 0 and 1 by year, all four cities: both shift in 2016](../results/figures/p2_cloud_code_shift.png)

![XGBoost lag 3yr vs 6yr with and without the cloud-type columns](../results/figures/p2_ablation_nocloud.png)

**Implications for the report:**

- *Every same-city test period* on the 3yr and 6yr sheets falls in 2016, after the label change. Dropping cloud type costs 0–5% elsewhere (Davis 9.82 → 10.29 kW), so cloud type still carries signal; only the mapping moved.
- *Problem 1 and Problem 3* use cloud type as an input too, so this shift should be mentioned there.
- It's a concrete example of dataset shift in features, separate from the shift between cities. Good analysis material (spec §6: "failure modes").

### Sequence variant: LSTM and GRU on the last K readings (W15)

A true 30-minute-ahead forecast (no weather at the target time) beats persistence by about 25% in both cities. Davis: 11.11 vs 14.81 kW; Amherst: 13.86 vs 19.04 kW (steps 1–10). In Amherst, seeing the weather at the target time adds nothing on top of a 6-reading history (13.88 vs 13.86 kW). In Davis it helps 10% (11.11 → 9.99 kW). The recurrent networks come within 1–5% of XGBoost on the same windows but never beat it.

**Setup** (`scripts/p2_sequence.py`):

- *Window:* each sample holds the K readings before the target time t (rows t−K…t−1). Each row carries its 34 weather features, its power, and a `new_day` flag.
- *K = 12 doesn't fit in a day:* a day has only 11 readings, so a 12-step window always reaches into the previous afternoon. Windows may cross the overnight gap (`make_windows(cross_day=True)`), and the flag marks it. This also means every K is scored on exactly the same test rows.
- *Two variants:*
  - *forecast:* only the window. This is what the spec asks for, and persistence is its fair baseline.
  - *nowcast:* the window plus the weather at t, joined after the recurrent layer. This is comparable to the single-step lag models.
- *Network:* LSTM or GRU (one layer) → last hidden state (+ weather at t) → 64-unit ReLU layer → power.
- *Training:* Adam, MSE, gradient-norm clipping at 1.0 (W15: guards against exploding gradients), early stopping on validation (patience 25).
- *Tuning:* hidden size ∈ {32, 64} × learning rate ∈ {0.001, 0.003}, on validation with seed 0, LSTM, K = 12. Chosen: 64 / 0.003, except Davis forecast at 32 / 0.003. 11k–35k parameters, 4–7 s per run on the MX550.
- *Comparisons:* LSTM for K ∈ {1, 3, 6, 12}, GRU at K = 12, and XGBoost on the same window flattened into one row (K × 36 columns).

| City | Model | Forecast, all rows | Forecast, steps 1–10 | Nowcast, all rows | Nowcast, steps 1–10 |
| --- | --- | --- | --- | --- | --- |
| Davis | Persistence | — | 14.81 | — | — |
| Davis | LSTM, best K | 14.84 (K = 1) | 12.59 (K = 3) | 10.50 ± 0.62 (K = 1) | 10.41 (K = 1) |
| Davis | GRU, K = 12 | 15.13 | 12.66 | 10.36 ± 0.38 | 10.25 |
| Davis | XGBoost on window, best K | **13.39** (K = 12) | **11.11** (K = 12) | **10.03 ± 0.03** (K = 3) | **9.99** (K = 6) |
| Amherst | Persistence | — | 19.04 | — | — |
| Amherst | LSTM, best K | 16.50 (K = 6) | 14.57 (K = 6) | 14.46 ± 0.07 (K = 3) | 14.16 (K = 3) |
| Amherst | GRU, K = 12 | 16.32 | 14.32 | 14.30 ± 0.31 | 13.98 |
| Amherst | XGBoost on window, best K | **16.00** (K = 6) | **13.86** (K = 6) | **14.25 ± 0.08** (K = 6) | **13.88** (K = 3) |

Values are test RMSE in kW, mean over 3 seeds. Every K and model is in `results/p2_seq_summary_<city>_3yr.csv`.

![Amherst: test RMSE vs window length, forecast and nowcast](../results/figures/p2_seq_rmse_vs_k_amherst_3yr.png)

![Davis: test RMSE vs window length, forecast and nowcast](../results/figures/p2_seq_rmse_vs_k_davis_3yr.png)

**What this shows:**

- **Window length matters in Amherst, not in Davis.** In Amherst, going from 1 to 3 readings cuts nowcast RMSE 8% (15.51 → 14.27 kW), and K = 3–6 is the sweet spot. Clouds there evolve over 1–3 hours, so recent trend carries information. In Davis, XGBoost is flat across K (10.03–10.07), and the LSTM gets *worse* with longer windows (10.50 at K = 1 vs 11.20 at K = 12). More steps add noise the network fits instead of signal.
- **The 10:00 forecast is the weak spot.** With only yesterday's readings, the Davis LSTM forecast has 29 kW RMSE at 10:00, vs 11–16 kW the rest of the day. Persistence is worst at 15:00 (20 kW), when output drops quickly toward the end of the window.
- **The recurrent structure doesn't pay off here.** The flattened XGBoost matches or beats LSTM and GRU at every K, with far less seed noise (std ≤ 0.12 vs up to 0.66 kW). With windows of 1–12 steps and about 8,700 samples, there is little long-range structure for an LSTM to exploit, and trees handle the tabular per-step features well. The GRU, with fewer gates, matches or beats the LSTM at K = 12 in all four comparisons.
- **Amherst's NSRDB weather at time t is no better than its own recent history** (nowcast 13.88 vs forecast 13.86 kW, steps 1–10). This fits the earlier finding that Amherst power tracks GHI loosely (r = 0.80).

![Davis: error by time of day for forecast, nowcast and persistence](../results/figures/p2_seq_rmse_by_hour_davis_3yr.png)

![Amherst cloudiest test week: truth, persistence, LSTM forecast and nowcast](../results/figures/p2_seq_week_amherst_3yr.png)

### Limitations so far

- The test period is late May–December and validation is March–May, so tuning on spring may not pick the best summer settings.
- The tuning grid is small (6 settings).
- No sequence model (K = 12) yet. Cross-city and ablation runs reuse the Davis-tuned hyperparameters rather than tuning per setup. All 2014–2016 test periods fall after the 2016 cloud-label shift.

### Still to do for Problem 2

- [x] MLP (first PyTorch model, on the GPU)
- [x] Cross-city zero-shot: Davis 6yr → Huron, Santa Barbara, La Jolla, Amherst
- [x] 3yr vs 6yr ablation (all four cities) + history curve + cloud-type finding
- [x] Sequence models: LSTM (K = 1, 3, 6, 12), GRU, XGBoost on windows; forecast and nowcast
- [x] Random forest (W06) and k-NN (W04)
- [ ] Optional: sequence models cross-city; 1-D CNN over the window (W14)

## Problem 1: classification (same-city)

With leak-free inputs, the best classifiers reach 0.83 balanced accuracy on sky condition in both cities. On generation regime they reach 0.97 in Davis and 0.81 in Amherst. Almost every error is between adjacent classes, overcast vs partly cloudy or medium vs high. In the best models' confusion matrices, at most 8 of about 2,400 test rows jump two classes (clear ↔ overcast or low ↔ high): 8 for Davis sky, 1 for Amherst sky, 0 for Davis regime and 5 for Amherst regime. Apart from naive Bayes and k-NN, the classifiers finish within 0.03 of each other on 7 of the 8 leak-free setups. The choice of features matters far more than the choice of classifier.

**Labels** (spec §4, `features.py`):

- *Sky condition:* clear-sky index k = GHI / clear-sky GHI; overcast below 0.4, partly cloudy 0.4–0.85, clear 0.85 and up. Clear dominates: in the test sets it's 81% of Davis rows and 48% of Amherst rows.
- *Generation regime:* power terciles, cut on each city's *training* power. Davis cuts at 132.8 / 206.0 kW, Amherst at 27.8 / 87.3 kW. Test shares are 31 / 29 / 40% in Davis and 26 / 38 / 36% in Amherst.

**Feature sets:**

- *Sky, strict* (29 features): GHI, clear-sky GHI and k are removed, and so are DHI and DNI, because GHI ≈ DNI·cos(zenith) + DHI rebuilds the label.
- *Sky, loose* (31): keeps DHI and DNI, to measure how much they leak.
- *Sky, strict without cloud type* (16): tests the cloud-type columns (see the 2016 label shift in Problem 2).
- *Regime, nolag and lag:* the Problem 2 inputs, without and with power at t−1 and t−2.

**Classifiers** (`scripts/p1_classification.py`), each tuned on *validation* balanced accuracy with seed 0, then run with 3 seeds and scored once on test:

| Classifier | Lecture | Tuned on validation | Imbalance handling |
| --- | --- | --- | --- |
| Logistic regression (multinomial) | W03 | C ∈ {0.01, 0.1, 1, 10} | class\_weight = balanced |
| k-NN (distance-weighted) | W04 | k ∈ {5, 15, 45, 135} | — |
| SVM, RBF kernel | W05 | C ∈ {0.3, 3, 30}, γ = scale | class\_weight = balanced |
| Random forest (300 trees) | W06 | max\_features × min\_samples\_leaf | balanced\_subsample |
| Gaussian naive Bayes | W07 | var\_smoothing ∈ {1e-9, 1e-6, 1e-3} | — |
| XGBoost (early stopping) | W06 + boosting | max\_depth ∈ {3, 5} | balanced sample weights |
| MLP, 2 hidden layers, GPU | W13 | width ∈ {64, 128} × lr ∈ {0.001, 0.003} | class-weighted cross-entropy |

The MLP outputs 3 logits, and softmax plus cross-entropy (W13) is the loss. Class weights make a mistake on a rare class cost more, so the model can't win by always predicting "clear".

### Results (test balanced accuracy, mean over 3 seeds)

| Setup | LogReg | k-NN | SVM | RF | NB | XGBoost | MLP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Davis sky, strict | 0.813 | 0.758 | 0.819 | 0.815 | 0.700 | **0.827** | 0.799 |
| Davis sky, loose | 0.980 | 0.838 | 0.962 | 0.986 | 0.908 | **0.992** | 0.980 |
| Davis sky, strict no cloud | 0.694 | 0.619 | 0.715 | 0.628 | 0.674 | **0.736** | 0.718 |
| Davis regime, nolag | 0.948 | 0.900 | 0.948 | **0.959** | 0.724 | 0.956 | 0.949 |
| Davis regime, lag | **0.965** | 0.907 | 0.957 | 0.959 | 0.776 | **0.965** | 0.960 |
| Amherst sky, strict | 0.811 | 0.802 | 0.819 | 0.808 | 0.672 | 0.812 | **0.827** |
| Amherst sky, loose | 0.987 | 0.888 | 0.975 | 0.984 | 0.936 | **0.989** | 0.985 |
| Amherst sky, strict no cloud | 0.578 | 0.538 | 0.568 | 0.573 | 0.536 | **0.588** | 0.574 |
| Amherst regime, nolag | 0.741 | 0.726 | 0.757 | 0.758 | 0.664 | **0.759** | 0.746 |
| Amherst regime, lag | 0.789 | 0.741 | 0.781 | **0.811** | 0.697 | 0.806 | 0.793 |

Chance is 0.333. Macro-F1, accuracy, every confusion matrix and per-class recall for every seed are in `results/results.csv` (problem `p1`). Summaries are in `results/p1_summary_<city>_3yr.csv`.

![Davis: balanced accuracy by classifier, all feature sets](../results/figures/p1_balanced_acc_davis_3yr.png)

![Amherst: balanced accuracy by classifier, all feature sets](../results/figures/p1_balanced_acc_amherst_3yr.png)

### Which classes are hardest, and why

**Sky: partly cloudy and overcast blur into each other.** The Davis confusion matrix (XGBoost, strict) shows:

- 19% of overcast rows are called partly cloudy, and 24% of partly cloudy rows are called overcast.
- Clear sits apart: 94% recall, and only 8 of 1,952 clear rows are called overcast.
- Amherst (MLP) is similar: overcast 73%, partly cloudy 79%, clear 97% recall.

The classes are cuts on a continuous index (k = 0.4, 0.85), so rows near a cut differ only slightly in k but get different labels. Without irradiance inputs, nothing in the weather variables marks exactly where the cut falls.

![Davis sky (strict) confusion matrix, XGBoost](../results/figures/p1_confusion_sky_strict_davis_3yr.png)

![Amherst sky (strict) confusion matrix, MLP](../results/figures/p1_confusion_sky_strict_amherst_3yr.png)

**Regime: medium is hardest.** In Amherst (random forest, lag), 24% of medium rows are called high and 7% low, for a medium recall of 0.69, vs 0.84 for low and 0.91 for high. Medium is a band with a neighbor on each side, so it has two borders to get wrong. Amherst's cuts (27.8 / 87.3 kW) put many partly cloudy midday rows near the upper cut.

![Amherst regime (lag) confusion matrix, random forest](../results/figures/p1_confusion_regime_lag_amherst_3yr.png)

![Amherst per-class recall for every classifier, sky and regime](../results/figures/p1_per_class_recall_amherst_3yr.png)

### What this shows

- **DHI and DNI leak the sky label almost completely.** Adding them lifts balanced accuracy from 0.83 to 0.99 (Davis XGBoost 0.827 → 0.992; Amherst 0.812 → 0.989), and even logistic regression reaches 0.98. That's the GHI ≈ DNI·cos(zenith) + DHI identity at work. The strict set is the honest result; the loose set shows why the spec's leakage warning matters.
- **Cloud type carries most of what is left.** Removing the 13 cloud-type columns drops Amherst from 0.81 to 0.59 and Davis from 0.83 to 0.74. NSRDB's cloud type is a satellite cloud classification, so it is closely tied to the sky label without being computed from GHI. Whether it counts as "weather" or as a near-proxy of the label is worth a sentence in the report. The 2016 relabeling found in Problem 2 hits this task too: every test period is in 2016.
- **Naive Bayes is the clear loser, and W07 explains why.** It assumes features are independent given the class, but here they are strongly correlated (temperature and dew point, the sin/cos pairs, 13 one-hot cloud columns). It double-counts evidence and nearly never predicts partly cloudy in Amherst (recall 0.10) or medium in Amherst regime (0.30).
- **k-NN is second-worst in every setup:** distance in a 29–36-dimensional standardized space is a weak notion of "similar weather" (W04, curse of dimensionality).
- **Regime is easy in Davis (0.97) and hard in Amherst (0.81),** matching Problem 2: Davis power tracks GHI closely (r = 0.97), Amherst's doesn't (r = 0.80). Lags help Amherst most (+0.05 for the random forest).
- **Linear is nearly enough.** Logistic regression is within 0.02 of the best model on 8 of 10 setups, and it ties for best on Davis regime with lags. The class boundaries here are close to linear in standardized weather features.

## Problem 3: dimension reduction

Compressing the features never helped. At d = 10, PCA keeps sky balanced accuracy within 0.01 of raw features (Davis 0.818 vs 0.827; Amherst 0.813 vs 0.809, within seed noise). Power RMSE gets 14–25% worse (Davis 12.44 vs 9.98 kW; Amherst 18.47 vs 16.17 kW). At d = 2 every reducer loses a lot. The autoencoder rebuilds its inputs 12–26× more accurately than PCA at d = 10, yet predicts no better. Keeping the most *variance* is not the same as keeping what matters for the *task*.

**Setup** (`scripts/p3_dimension_reduction.py`, figures from `scripts/p3_figures.py`, reducers in `src/pvproj/reduce.py`):

- *What is reduced:* for sky, the 29 strict sky features (no irradiance, so no leak). For power, the 37 Problem 2 inputs with lags and the missing-lag flag. Both are standardized with training statistics first.
- *Reducers* (all unsupervised, fit on training rows only):
  - PCA (W10): projection onto the top-d eigenvectors of the covariance.
  - Kernel PCA (W10): RBF kernel, γ = 1/n\_features, fit on a 3,000-row training subsample because the kernel matrix is n × n.
  - Autoencoder (W13): encoder in → 64 → 32 → d and mirrored decoder, MSE, trained on the GPU with early stopping on validation.
- *Intrinsic quality:* PCA explained variance; reconstruction MSE on the held-out test rows for d ∈ {1, 2, 3, 5, 7, 10, 15, 20}; trustworthiness of 2-D maps (k = 10).
- *Downstream:* d ∈ {2, 5, 10} fed to a linear model and XGBoost, 3 seeds, vs the same models on raw features. Sky uses logistic regression and the XGBoost classifier (balanced accuracy); power uses ridge and XGBoost (RMSE). Hyperparameters are the earlier ones, not re-tuned.

### Choosing d: there is no sharp elbow

Variance is spread across many directions. PCA needs 15–17 components for 90% of the variance and 17–20 for 95%, out of 29 (sky) or 37 (power) inputs. d = 2 keeps 33–41%, d = 5 keeps 52–58%, and d = 10 keeps 73–75%. The curve bends gently around d ≈ 15, so the spec's d = 10 sits on the steep part. That alone predicts some information loss. The features are weather measurements, time encodings and 13 one-hot cloud codes, which share little linear structure.

![PCA explained variance and held-out reconstruction MSE vs d, Davis](../results/figures/p3_intrinsic_davis_3yr.png)

| City / input | d | PCA recon. MSE | Kernel PCA | Autoencoder |
| --- | --- | --- | --- | --- |
| Davis sky | 2 / 5 / 10 | 0.651 / 0.504 / 0.198 | 0.707 / 0.568 / 0.408 | **0.268 / 0.103 / 0.016** |
| Davis power | 2 / 5 / 10 | 0.596 / 0.453 / 0.297 | 0.669 / 0.554 / 0.335 | **0.230 / 0.096 / 0.023** |
| Amherst sky | 2 / 5 / 10 | 0.572 / 0.416 / 0.238 | 0.595 / 0.462 / 0.306 | **0.222 / 0.074 / 0.009** |
| Amherst power | 2 / 5 / 10 | 0.554 / 0.388 / 0.223 | 0.579 / 0.450 / 0.323 | **0.232 / 0.086 / 0.019** |

MSE is on test rows in standardized units (1.0 = predicting the mean). The autoencoder wins easily because its non-linear decoder can encode the one-hot cloud columns and the sin/cos pairs compactly. Kernel PCA reconstructs worst; its pre-image is only approximate, and γ was not tuned.

### Downstream: reduce-then-predict vs raw features

| Setup | Raw | PCA d = 2 / 5 / 10 | Kernel PCA d = 2 / 5 / 10 | Autoencoder d = 2 / 5 / 10 |
| --- | --- | --- | --- | --- |
| Davis sky, XGBoost (bal. acc.) | **0.827** | 0.747 / 0.735 / 0.818 | 0.693 / 0.739 / 0.779 | 0.720 / 0.777 / 0.803 |
| Amherst sky, XGBoost (bal. acc.) | 0.809 | 0.613 / 0.714 / **0.813** | 0.661 / 0.771 / 0.796 | 0.769 / 0.796 / 0.805 |
| Davis power, XGBoost (RMSE kW) | **9.98** | 21.09 / 13.27 / 12.44 | 28.04 / 15.51 / 13.32 | 34.01 / 15.95 / 13.69 |
| Amherst power, XGBoost (RMSE kW) | **16.17** | 20.21 / 18.68 / 18.47 | 22.76 / 19.34 / 18.89 | 24.27 / 19.96 / 18.24 |

Mean over 3 seeds. The linear-model columns (logistic regression, ridge) and std are in `results/p3_runs_<city>_3yr.csv`. The raw power numbers differ slightly from Problem 2 (9.98 vs 9.82 in Davis) because here the missing 10:00 lags are filled with 0 plus a flag, so every reducer sees the same matrix.

![Downstream: reduced vs raw, Davis](../results/figures/p3_downstream_davis_3yr.png)

![Downstream: reduced vs raw, Amherst](../results/figures/p3_downstream_amherst_3yr.png)

**What this shows:**

- **Power is hurt much more than sky.** The power target depends sharply on a few specific inputs: GHI (71% of XGBoost's split gain in Problem 2) and the power lag. PCA mixes them with dozens of weakly related columns. Variance is not relevance: wind direction has as much variance as GHI after standardization. Sky condition depends on broad weather patterns (humidity, cloud type), which the top components do capture.
- **Better reconstruction does not mean better prediction.** At d = 2 the autoencoder reconstructs 2.5× better than PCA, but Davis power RMSE is *worse* (34.0 vs 21.1 kW). Its compact code is tuned to rebuild one-hot cloud columns, not to preserve irradiance. Reconstruction error is an intrinsic metric, and the task is the extrinsic one (spec §5.3).
- **Linear models suffer more:** ridge on kernel PCA d = 2 gives 39 kW in Davis, vs 11.7 kW on raw features. Trees can recover some non-linear structure from mixed components; a linear model can't.
- **Practical answer:** keep the raw features. With 29–37 inputs and about 8,700 rows there is no curse-of-dimensionality problem to solve, so compression only throws information away. It would matter if features were in the hundreds, or for visualization.

### 2-D maps (visualization deliverable)

All 2,405–2,409 test rows, strict sky features (29 dims), colored by sky class (top) and power (bottom). Trustworthiness (k = 10) measures whether points that are neighbors on the map are also neighbors in 29-D.

| Map | Davis | Amherst |
| --- | --- | --- |
| PCA | 0.791 | 0.785 |
| Kernel PCA | 0.856 | 0.820 |
| Autoencoder | 0.958 | 0.969 |
| t-SNE | **0.997** | **0.997** |
| UMAP | 0.992 | 0.994 |

![2-D maps, Amherst: PCA, kernel PCA, autoencoder, t-SNE, UMAP](../results/figures/p3_maps_amherst_3yr.png)

![2-D maps, Davis](../results/figures/p3_maps_davis_3yr.png)

- **Clear rows form their own clusters in the autoencoder, t-SNE and UMAP maps, while overcast and partly cloudy rows mix inside shared clusters.** That's the Problem 1 confusion pattern seen without any labels: the weather features separate "clear" from "cloudy" but not *how* cloudy.
- **The** islands most likely come from the 13 one-hot cloud codes: rows with different codes sit far apart in standardized space, so t-SNE and UMAP probably split by code first. That's an inference, not yet checked by coloring the maps by cloud type.
- **t-SNE and UMAP preserve local neighborhoods almost perfectly (0.99+), but they only embed the rows they're given.** They have no transform for new rows, so they're for visualization, not as model inputs. PCA's map is the least faithful (0.79) but is the only one that is linear and cheap to apply.

Limitations: kernel PCA used one γ and a 3,000-row subsample; no VAE or supervised reduction (e.g. PLS) was tried; downstream hyperparameters were not re-tuned on reduced inputs.

## Problem 4: semi-supervised learning

At 10% labels, autoencoder pretraining on all training rows beats the same MLP trained on labels alone in both cities (power nRMSE: Davis 0.0445 vs 0.0460, Amherst 0.1338 vs 0.1362), but only by 2–3%, and in 2 of 3 seeds. At 5% labels the gain is 4% and holds in every seed. The bigger finding is that labels are barely the bottleneck: with only 5% of training labels (434 rows), supervised logistic regression already comes within 0.015 macro-F1 of using all 8,679 sky labels (XGBoost within 0.04), and supervised power models within 12–26% nRMSE. That leaves little for unlabeled data to add. Graph label propagation and co-training made things worse at every label fraction.

**Setup** (`scripts/p4_semi_supervised.py`):

- *Labels:* for p ∈ {5, 10, 30, 50, 100}% and each of 3 seeds, a random p of training rows keeps its label; the rest are unlabeled (features only). Validation labels are cut to the same p, since a label-poor deployment has few validation labels too. Test is always the full, labeled test split.
- *Power regression* (Problem 2 inputs with lags; nRMSE):
  - baselines: XGBoost and an MLP (37 → 64 → 32 → 1) on labeled rows only;
  - *self-training:* 5 subsampled XGBoost models label the unlabeled rows; the 50% they agree on most become pseudo-labels; refit; 3 rounds;
  - *harmonic label propagation* (W12): a symmetric 10-NN graph over all training rows; each unlabeled value is repeatedly set to its neighbors' average while labeled values stay fixed; test rows are predicted from their 10 nearest training rows;
  - *autoencoder pretraining:* the MLP's first two layers are first trained as an encoder to reconstruct **all** training rows, then the whole network is fine-tuned on the labeled rows (GPU).
- *Sky classification* (strict sky features; macro-F1):
  - baselines: logistic regression and XGBoost on labeled rows only;
  - *self-training:* sklearn SelfTrainingClassifier around XGBoost, adding predictions above 0.9 probability;
  - *label spreading* (W12, graph-based) on a 10-NN graph;
  - *co-training* (W12): view A = humidity, dew point, precipitable water, temperature, pressure, wind; view B = cloud codes, sun geometry, time, albedo, clear-sky DHI/DNI. Each view's logistic regression adds its 200 most confident unlabeled rows to the shared pool, for 10 rounds.

### Label-efficiency curves (spec §5.4, required figure)

![Label-efficiency curves, Amherst: power nRMSE and sky macro-F1 vs labeled fraction](../results/figures/p4_label_efficiency_amherst_3yr.png)

![Label-efficiency curves, Davis](../results/figures/p4_label_efficiency_davis_3yr.png)

| City | Task | Method | 5% | 10% | 30% | 50% | 100% | Normalized AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Davis | power (nRMSE ↓) | sup MLP | 0.0497 | 0.0460 | 0.0429 | 0.0409 | 0.0393 | 0.0418 |
| Davis | power | AE-pretrained MLP | **0.0477** | **0.0445** | **0.0407** | **0.0405** | — | 0.0421 |
| Davis | power | sup XGBoost | 0.0472 | 0.0448 | 0.0425 | 0.0413 | 0.0397 | 0.0418 |
| Davis | power | self-trained XGBoost | 0.0481 | 0.0461 | 0.0425 | 0.0413 | — | 0.0435 |
| Davis | power | label propagation | 0.1137 | 0.0929 | 0.0686 | 0.0604 | — | 0.0760 |
| Amherst | power (nRMSE ↓) | sup MLP | 0.1422 | 0.1362 | 0.1304 | **0.1269** | 0.1265 | 0.1291 |
| Amherst | power | AE-pretrained MLP | **0.1366** | **0.1338** | **0.1299** | 0.1272 | — | 0.1308 |
| Amherst | power | sup XGBoost | 0.1428 | 0.1367 | 0.1312 | 0.1296 | 0.1271 | 0.1306 |
| Amherst | power | self-trained XGBoost | 0.1389 | 0.1351 | 0.1315 | 0.1294 | — | 0.1324 |
| Amherst | power | label propagation | 0.1824 | 0.1678 | 0.1554 | 0.1502 | — | 0.1592 |
| Davis | sky (macro-F1 ↑) | sup logistic regression | **0.743** | **0.761** | 0.734 | 0.749 | 0.756 | 0.749 |
| Davis | sky | sup XGBoost | 0.739 | 0.738 | 0.757 | 0.762 | 0.779 | 0.762 |
| Davis | sky | self-trained XGBoost | 0.721 | 0.735 | **0.762** | **0.772** | — | 0.755 |
| Davis | sky | label spreading | 0.665 | 0.687 | 0.751 | 0.728 | — | 0.723 |
| Davis | sky | co-training | 0.618 | 0.635 | 0.655 | 0.685 | — | 0.654 |
| Amherst | sky (macro-F1 ↑) | sup logistic regression | **0.794** | **0.804** | 0.806 | **0.815** | 0.809 | 0.809 |
| Amherst | sky | sup XGBoost | 0.761 | 0.785 | 0.803 | 0.797 | 0.807 | 0.798 |
| Amherst | sky | self-trained XGBoost | 0.775 | 0.798 | **0.806** | 0.799 | — | 0.801 |
| Amherst | sky | label spreading | 0.746 | 0.757 | 0.789 | 0.793 | — | 0.779 |
| Amherst | sky | co-training | 0.560 | 0.599 | 0.648 | 0.666 | — | 0.633 |

Mean over 3 seeds; bold = best at that fraction. SSL methods have no 100% point (nothing is unlabeled). The normalized AUC is the trapezoid area under each curve divided by the p range; semi-supervised curves stop at 50%, so their AUC covers 5–50% only and isn't directly comparable to the baselines'. Per-seed numbers are in `results/p4_runs_<city>_3yr.csv` and gains in `results/p4_gains_<city>_3yr.csv`.

![Gain of each SSL method over its supervised baseline, Amherst](../results/figures/p4_gain_amherst_3yr.png)

![Gain of each SSL method over its supervised baseline, Davis](../results/figures/p4_gain_davis_3yr.png)

### The spec's question: does SSL beat the 10%-supervised baseline?

| City | Task | SSL method vs its baseline at 10% labels | Gain | Seeds won |
| --- | --- | --- | --- | --- |
| Davis | power | AE-pretrained MLP vs sup MLP | 0.0460 → 0.0445 nRMSE (−3.3%) | 2 / 3 |
| Amherst | power | AE-pretrained MLP vs sup MLP | 0.1362 → 0.1338 nRMSE (−1.8%) | 2 / 3 |
| Amherst | sky | self-trained XGBoost vs sup XGBoost | 0.785 → 0.798 macro-F1 (+0.013) | 3 / 3 |
| Davis | sky | self-trained XGBoost vs sup XGBoost | 0.738 → 0.735 (−0.003) | — |

**Yes, modestly, for power in both cities and for sky in Amherst.** At 5% labels the autoencoder gain is clearer: 4.0% in Davis and 3.9% in Amherst, in every seed. In Amherst at 10% the pretrained MLP is also the best model overall, ahead of both supervised baselines. For sky, the plain supervised logistic regression stays best at 5–10% in both cities, so SSL improves XGBoost without beating the strongest supervised model.

### What this shows

- **Labels are cheap here because the mapping is simple.** Power is mostly GHI × a capacity factor plus the last reading (Problem 2). About 400 labeled rows pin that down, so the supervised curves are almost flat. Semi-supervised learning pays off when the labeled set can't define the decision boundary on its own, which isn't the case here.
- **Autoencoder pretraining is the most reliable SSL method.** It only asks the unlabeled rows to teach the network the *shape* of the input space, which Problem 3 showed an autoencoder does very well. It never feeds wrong labels back in, so it can't make things much worse. Its gain is 2–5% from 5% to 30% labels (largest at 30% in Davis), and it is gone by 50%.
- **Graph methods fail because their core assumption fails.** Label propagation assumes nearby points share labels (the smoothness / cluster assumption, W12). In 34–37 standardized dimensions, nearest neighbors are often not similar in the ways that matter: k-NN was already the weakest model in Problems 1 and 2. Propagating over that graph spreads errors: power nRMSE is 2.4× the supervised baseline at 5% in Davis.
- **Co-training fails because its two conditions fail** (Blum & Mitchell, W12): each view should be enough to classify on its own, and the views should be independent given the class. View A (humidity, temperature, wind) is weak on its own, so its confident mistakes enter the shared pool. After 10 rounds, up to 4,000 pseudo-labels outnumber the 434–868 true ones. Amherst macro-F1 falls to 0.56 at 5% labels.
- **Self-training helps when the base model is uncertain, and hurts when it's confidently wrong.** For Amherst sky it adds +0.014 at 5%; for Davis sky, where 81% of rows are clear, confident pseudo-labels reinforce the majority class and cost −0.018 at 5%.

Limitations: one label mask per seed; SSL hyperparameters (confidence threshold, rounds, graph k) were not tuned; no deep SSL method beyond pretraining (e.g. consistency training or Mean Teacher).

## Problem 5: transfer learning (Davis 6yr → Amherst and three more cities)

Transfer beats both required baselines at k = 50 and 100 labeled target readings in all four target cities, and at k = 10 in three of them. In Amherst, the spec's main target, the best transfer method at k = 100 (pooled XGBoost, 17.66 kW) is 4.7% better than zero-shot (18.52) and 8% better than the best target-only model (19.23). At k = 10, nothing beats the Davis model used as is: with 10 labels every adjustment adds more noise than it removes. The other three targets gain much more (17–26% over zero-shot at k = 100), because what doesn't transfer there is a simple, learnable seasonal bias.

**Setup** (`scripts/p5_transfer.py`):

- *Source:* Davis 6yr (1,579 training days). *Targets:* Amherst 3yr (spec), plus Huron, Santa Barbara and La Jolla 3yr.
- *Target labels:* k ∈ {10, 50, 100, 500, 1000} readings drawn at random from the target's training split (3 seeds). Each target's test split is scored in full.
- *Assumptions:* power is divided by each city's capacity (max training power, standing in for the rated size an operator knows), as in the Problem 2 cross-city work. Inputs are standardized with Davis statistics. With 10–100 labels there's no target validation set, so all target-side training uses fixed settings chosen in advance.
- *Baselines (spec):* zero-shot (the Davis XGBoost / MLP applied as is); few-shot ridge, XGBoost and MLP trained only on the k target samples.
- *Transfer methods:*
  - *recal\_linear:* a·ŷ + b on top of the Davis XGBoost prediction, fit on the k samples.
  - *recal\_seasonal:* adds ŷ·cos(day of year) and ŷ·sin(day of year), a gain that varies with season, which a different panel tilt would need (ridge).
  - *finetune\_head:* the Davis MLP with only its last layer retrained (200 epochs, lr 0.001).
  - *finetune\_all:* every layer of the Davis MLP retrained (100 epochs, lr 0.0003).
  - *pooled\_xgboost:* XGBoost on Davis training rows plus the k target rows, with the target rows carrying 20% of the total weight (instance transfer).
- *Ceiling:* same-city XGBoost trained on the target's full training split (8,679 labeled readings).

### Results: zero-shot vs few-shot vs transfer (spec deliverable table)

| Target | k | Zero-shot | Best few-shot | Best transfer | Gain vs few-shot | Gain vs zero-shot | Ceiling (all target data) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Amherst | 10 | **18.52** | 27.03 (MLP) | 18.79 (pooled) | +8.24 | −0.27 | 16.17 |
| Amherst | 50 | 18.52 | 22.29 (ridge) | **18.15** (finetune head) | +4.14 | +0.37 | 16.17 |
| Amherst | 100 | 18.52 | 19.23 (XGBoost) | **17.66** (pooled) | +1.57 | +0.86 | 16.17 |
| Huron | 10 | 4.13 | 9.12 (ridge) | **3.57** (finetune all) | +5.56 | +0.57 | 2.62 |
| Huron | 50 | 4.13 | 4.50 (XGBoost) | **3.24** (finetune all) | +1.25 | +0.89 | 2.62 |
| Huron | 100 | 4.13 | 3.92 (XGBoost) | **3.04** (finetune all) | +0.87 | +1.09 | 2.62 |
| Santa Barbara | 10 | 8.81 | 12.75 (ridge) | **8.03** (finetune all) | +4.72 | +0.78 | 4.62 |
| Santa Barbara | 50 | 8.81 | 9.21 (XGBoost) | **7.40** (finetune all) | +1.81 | +1.41 | 4.62 |
| Santa Barbara | 100 | 8.81 | 7.35 (ridge) | **7.09** (finetune all) | +0.26 | +1.72 | 4.62 |
| La Jolla | 10 | 5.62 | 10.35 (ridge) | **5.25** (pooled) | +5.10 | +0.37 | 4.16 |
| La Jolla | 50 | 5.62 | 5.89 (XGBoost) | **4.97** (pooled) | +0.92 | +0.64 | 4.16 |
| La Jolla | 100 | 5.62 | 5.41 (ridge) | **4.64** (pooled) | +0.77 | +0.97 | 4.16 |

Values are test RMSE in kW, mean over 3 seeds; gains in kW, positive = transfer helped. "Gain vs few-shot" is the spec's transfer gain (metric of a model trained only on target data minus the transfer metric). The Amherst k = 10 row is **negative transfer** relative to zero-shot, reported as the spec asks. In Amherst, the k = 50 and k = 100 wins over zero-shot hold in all 3 seeds. Every method and k is in `results/p5_summary.csv`, gains in `results/p5_gain.csv`.

![RMSE vs number of labeled target readings, all four targets and all methods](../results/figures/p5_rmse_vs_k.png)

### What transferred and what didn't

- **Scale transferred.** The linear recalibration slope a, fit with 1,000 target readings, is 0.91–1.04 across targets. After capacity normalization, the Davis model's output is already on the right scale, so per-city capacity normalization is the single most important transfer step (Problem 2: nRMSE 1.3 → 0.06).
- **The seasonal shape didn't.** The zero-shot model *over*-predicts in May–August and *under*-predicts in October–December at every target, by up to +0.15 of capacity at Santa Barbara in May. This is the pattern you'd expect if Davis's array is nearly flat (or tracking) and the targets are tilted toward the low winter sun (Problem 2: clear-sky output per unit of GHI swings 7% across the year in Davis vs 35–44% at the other sites). It is an inference about the arrays, not a known spec.
- **Correcting the season helps where the bias is clean.** With 50 labels, seasonal recalibration brings Huron's and La Jolla's monthly bias within about ±0.03 of capacity and roughly halves Santa Barbara's. In Amherst it makes the bias *worse*, probably because Amherst's errors are driven more by clouds and snow than by season, so a seasonal fit to 50 random readings chases noise (not tested further). At k = 10 the 4-parameter seasonal fit overfits everywhere (Amherst 28.6 kW).
- **Fine-tuning the whole network wins in Huron and Santa Barbara, and pooling wins in La Jolla and at k = 100 in Amherst.** Both keep Davis's broad knowledge (how irradiance, clouds and lags map to output) and let the target's few labels adjust it. Retraining only the last layer changes fewer weights, which is safer at tiny k but leaves less room to correct the seasonal shape. It wins only in Amherst at k = 50.
- **Target-only models catch up only in Santa Barbara, and only by k = 1,000.** By k = 1,000, few-shot XGBoost reaches Santa Barbara 5.19 kW, beating the best transfer (5.40). With 1,000 readings (about 3 months of data), the target can stand on its own. In Amherst, fine-tuning all layers with 1,000 labels reaches 16.62 kW, within 3% of the ceiling that uses 8,679 labels.
- **The few-shot MLP is unstable** (La Jolla k = 500: 8.46 ± 4.3 kW): 300 fixed epochs on a few hundred rows sometimes overfits badly. Fine-tuned MLPs don't show this, because they start from good weights.

![Zero-shot bias by month, and after seasonal recalibration with 50 labels](../results/figures/p5_bias_by_month.png)

![Amherst test week: truth, zero-shot, and transfer with 50 labels](../results/figures/p5_week_amherst.png)

Limitations: one random sample of k readings per seed (a seasonally stratified sample would likely help the seasonal recalibration); fine-tuning settings fixed rather than tuned; capacity assumed known; only Davis as a source.

## Figures index

There are 30 figures so far, all 200 dpi PNGs in `results/figures/`, each made by a script that reads only logged data. Rerun the script to regenerate a figure. Per-city XGBoost figures come in four versions: `<city>` is `davis` or `amherst`, and `<feat>` is `lag` or `nolag`.

| Figure file | What it shows | Use in | Script |
| --- | --- | --- | --- |
| `data_power_by_city.png` | Power distribution per city (box plot); scales from 72 to 263 kW | Report: data | `data_overview.py` |
| `data_daily_profile.png` | Mean power by time of day, normalized; 11 readings peaking near solar noon | Report: data; slide 3 | `data_overview.py` |
| `data_seasonality.png` | Monthly mean power, normalized; summer peak, winter low | Report: data / limitations | `data_overview.py` |
| `data_power_vs_ghi.png` | Power vs GHI scatter, Davis (r = 0.97) vs Amherst (r = 0.80) | Report: data; slide 3 | `data_overview.py` |
| `data_sky_classes.png` | Sky-class shares per city; Amherst 26% overcast vs 6–9% elsewhere | Report: data + Problem 1 | `data_overview.py` |
| `data_feature_corr.png` | Each feature's correlation with power, Davis vs Amherst; albedo flips sign | Report: data / Problem 5 discussion | `data_overview.py` |
| `data_splits.png` | Train / validation / test timeline per city | Report: setup; slide 4 | `data_overview.py` |
| `p2_compare.png` | Test RMSE by method, all rows, both cities, with ±std | Report: Problem 2 results; slide 6 | `p2_summary.py` |
| `p2_compare_steps1-10.png` | Same, on the steps where persistence is defined | Report: Problem 2 results | `p2_summary.py` |
| `p2_xgb_pred_vs_true_<city>_3yr_<feat>.png` | Predicted vs true scatter on test, with RMSE and MAE (spec deliverable) | Report: Problem 2; slide 6 | `p2_xgboost.py` |
| `p2_xgb_learning_curve_<city>_3yr_<feat>.png` | Train and validation RMSE vs number of trees, with the early-stop line (spec deliverable) | Report: Problem 2 methods | `p2_xgboost.py` |
| `p2_xgb_importance_<city>_3yr_<feat>.png` | Top 15 features by share of split gain | Report: Problem 2 discussion | `p2_xgboost.py` |
| `p2_xgb_rmse_by_hour_<city>_3yr_<feat>.png` | Test RMSE per half-hour step | Report: Problem 2 discussion | `p2_xgboost.py` |
| `p2_xgb_weeks_<city>_3yr_<feat>.png` | Truth vs prediction for the sunniest and cloudiest test weeks | Report: Problem 2; slide 7 | `p2_xgboost.py` |
| `p2_case_snow_amherst.png` | Snow storm of 2020-10-30/31: clear sky, zero output, model over-predicts at 10:00 | Report: discussion; slide 8 (headline finding) | `p2_case_snow.py` |

MLP figures (`p2_mlp.py`): `p2_mlp_learning_curve_<city>_3yr_<feat>.png` (train and validation MSE per epoch, with the best-epoch line) and `p2_mlp_pred_vs_true_<city>_3yr_<feat>.png`. Tuning grids are in `results/p2_mlp_tuning_*.csv`, and seed-0 test predictions in `results/p2_pred_mlp_*.parquet`.

Cross-city figures (`p2_cross_city.py`):

- `p2_cross_city_nrmse.png`: nRMSE per target and variant, with the same-city ceiling
- `p2_cross_city_normalization_huron.png`: raw-kW vs normalized predictions, one Huron week
- `p2_cross_city_pred_vs_true.png`: one panel per target

Ablation figures (`p2_ablation.py`):

- `p2_ablation_3yr_vs_6yr.png`: paired bars by city and method
- `p2_history_curve.png`: RMSE vs 1–5 years of history
- `p2_cloud_code_shift.png`: cloud-type 0 and 1 shares by year
- `p2_ablation_nocloud.png`: with vs without the cloud-type columns

Tables: `results/p2_cross_city_summary.csv`, `p2_ablation_summary.csv`, `p2_history_curve.csv`, `p2_ablation_nocloud.csv`, `p2_cloud_code_shift.csv`.

Sequence figures (`p2_sequence.py`, per city):

- `p2_seq_rmse_vs_k_<city>_3yr.png`: RMSE vs window length, forecast and nowcast
- `p2_seq_rmse_by_hour_<city>_3yr.png`: error by time of day
- `p2_seq_week_<city>_3yr.png`: cloudiest test week
- `p2_seq_learning_curve_<city>_3yr.png`: LSTM K = 12 learning curves

Random forest and k-NN (`p2_rf_knn.py`): `p2_knn_k_sweep_<city>_3yr.png` shows train and validation RMSE vs k. Tables: `p2_seq_summary_*.csv`, `p2_seq_tuning_*.csv`, `p2_rf_tuning_*.csv`, `p2_knn_sweep_*.csv`.

Data tables behind the figures: `results/data_summary.csv`, `results/p2_summary.csv`, `results/p2_xgb_tuning_*.csv`, `results/p2_xgb_importance_*.csv` and `results/p2_case_snow_amherst.csv`. Seed-0 test predictions are in `results/p2_pred_xgboost_*.parquet` for later overlays of several models.

Ten key figures are embedded in their sections above.

## Presentation outline

The video is 8–12 minutes, narrated over slides; a silent slideshow is not enough (spec §7). This plan has 14 slides in about 11 minutes. It leaves slots for Problems 1 and 3–5 and gets filled as results arrive. The spec asks the video to cover motivation, methods, key results and "the single most interesting finding". The snow case is the current candidate for that finding.

| # | Slide | Content | Figure | Time |
| --- | --- | --- | --- | --- |
| 1 | Title | Project, name, course, date | — | 0:15 |
| 2 | Why forecast PV | Output is intermittent; grid operators need 30-minute-ahead forecasts to balance load and storage | — | 0:45 |
| 3 | The data | 9 sheets, 5 cities, 11 readings a day; scale 72–263 kW; Davis vs Amherst | `data_power_vs_ghi.png`, `data_daily_profile.png` | 1:00 |
| 4 | Protocol | Chronological whole-day splits, 3 seeds, nRMSE, leakage rules | `data_splits.png` | 0:45 |
| 5 | Problem 2 methods | Persistence, ridge, k-NN, random forest, XGBoost, MLP, LSTM/GRU; what each adds, tied to lectures W03–W15 | Boosting diagram (to draw) | 1:00 |
| 6 | Problem 2 results | Best with lags: MLP 9.58 kW in Davis, XGBoost 15.70 kW in Amherst; both beat both baselines | `p2_compare.png`, `p2_xgb_pred_vs_true_davis_3yr_lag.png` | 1:00 |
| 7 | Sunny vs cloudy | Errors live on cloudy days; Amherst weather features alone lose to persistence | `p2_xgb_weeks_amherst_3yr_lag.png` | 0:45 |
| 8 | Most interesting finding (alternative: 2016 cloud-label shift, p2\_cloud\_code\_shift.png) | Snow: clear sky, 0 kW; lags rescue the model after 10:00 | `p2_case_snow_amherst.png` | 1:00 |
| 9 | Problem 2 cross-city + ablation | Zero-shot needs capacity normalization (nRMSE 1.3 → 0.06); tilt limits Santa Barbara; 6yr ≈ 3yr except a 2016 cloud-label shift | To come | 0:45 |
| 10 | Problem 1 classification | 0.83 sky / 0.97 and 0.81 regime balanced accuracy; DHI/DNI leak (0.99); cloud type carries the signal; naive Bayes fails (W07) | To come | 1:00 |
| 11 | Problem 3 dimension reduction | No elbow (90% needs 15–17 of 29–37 dims); reduction never helps; better reconstruction ≠ better prediction; t-SNE/UMAP maps | To come | 0:45 |
| 12 | Problem 4 semi-supervised | Label-efficiency curves; 5% labels nearly match 100%; AE pretraining helps 2–4%; graph methods and co-training fail (assumptions broken) | To come | 0:45 |
| 13 | Problem 5 transfer | Transfer beats both baselines at k ≥ 50 everywhere; Amherst +4.7% at k = 100, negative at k = 10; scale transfers, seasonal (tilt) shape doesn't | To come | 0:45 |
| 14 | Takeaways + limitations | Best numbers per problem; seasons mismatch; panels unseen | Summary table | 0:45 |

## AI use disclosure draft

The spec (§8) requires one short paragraph naming the tools and what they were used for. Edit this so it is accurate when you submit:

> I used Claude Code (Anthropic) as a coding assistant throughout this project. It helped set up the data pipeline (loading, cleaning, feature engineering, chronological splits and metric functions), write the experiment scripts for each method, generate the figures, and draft notes that I turned into this report. I reviewed and can explain every line of the submitted code. All design decisions about splits, leakage rules and which methods to compare were checked against the assignment spec, and every reported metric comes from runs I executed on my own laptop (NVIDIA MX550 GPU) and can reproduce with the fixed seeds and saved split indices in the repository.
