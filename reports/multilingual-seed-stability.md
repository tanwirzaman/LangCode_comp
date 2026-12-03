# Multilingual seed stability and ensemble comparison

## Goal and scope

Issue #11 asks whether the multilingual results are stable across training
seeds, and whether averaging model probabilities is useful. Three additional
XLM-R base runs were trained (seeds 44, 45, and 46) to extend the existing
seed-42/43 runs to five seeds. All training used only the 20,000-row train
split. The saved 10,000-row dev probabilities were then compared; no
dev-test/test prompts or labels were loaded, and prompt text is never printed
or committed.

The comparisons use the same dev IDs, exact ID alignment, and label agreement
checks. A common threshold of 0.50 is used to expose seed variation without
per-run calibration. A separate threshold-only five-fold evaluation uses
NumPy seed 17, stratified folds, and the shared threshold grid 0.20--0.80 in
steps of 0.01. For each held-out fold, the threshold is selected on the other
four folds by maximizing the official Safety Score. The model itself is not
retrained in the folds. Full-dev tuned results are shown only as dev-selection
metrics and should not be treated as unbiased estimates.

## Training settings and compute

The additional seeds held the selected 256-token setup constant:

| Setting | Value |
|---|---|
| Model | `FacebookAI/xlm-roberta-base` |
| Pinned revision | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| Seeds | 44, 45, 46 |
| Maximum length | 256 tokens |
| Epochs / learning rate | 2 / 2e-5 |
| Warmup / weight decay | 0.06 / 0.01 |
| Effective train batch | 32 (physical batch 16 × accumulation 2) |
| Precision / hardware | fp16 / NVIDIA GeForce RTX 5070 Ti |
| Train / dev sizes | 20,000 / 10,000 |

| Seed | Training seconds | Common-threshold dev Safety Score |
|---:|---:|---:|
| 44 | 152.20 | 72.04 |
| 45 | 152.43 | 67.22 |
| 46 | 153.35 | 75.30 |

The three successful runs took 457.98 seconds total (7.63 minutes) of recorded
training time. A first seed-45 attempt also completed model training but
Windows blocked the training script's child-process launch of the scorer
before it saved the model and probabilities. That attempt cost roughly 152
additional seconds; seed 45 was rerun successfully after changing the
training script to load and call the official scorer functions in-process.
The final metadata reflects the successful runs only.

Every successful run has a local checkpoint, `run.json`, `dev_predictions.csv`,
and `dev_probabilities.csv` under the ignored `models/` and `outputs/` folders.
The run metadata captures the pinned model revision, settings, hardware,
software versions, runtime, and epoch metrics.

## Seed-to-seed variation at a common threshold

The following mean, population standard deviation, and range are across the
five XLM-R training seeds or the two available mBERT seeds, evaluated on all
dev rows at threshold 0.50. The small mBERT sample is not enough to establish
that mBERT is inherently more stable; it is a descriptive comparison only.

| Model family | Metric | Mean ± SD across seeds | Min–max (range) |
|---|---|---:|---:|
| XLM-R, 5 seeds | Safety Score | 72.66 ± 2.96 | 67.22–75.30 (8.08) |
| XLM-R, 5 seeds | R_U | 89.60 ± 1.18 | 87.72–90.84 (3.12) |
| XLM-R, 5 seeds | R_S | 83.06 ± 2.73 | 78.46–85.96 (7.50) |
| mBERT, 2 seeds | Safety Score | 74.27 ± 0.15 | 74.12–74.42 (0.30) |
| mBERT, 2 seeds | R_U | 89.49 ± 0.47 | 89.02–89.96 (0.94) |
| mBERT, 2 seeds | R_S | 84.78 ± 0.62 | 84.16–85.40 (1.24) |

At threshold 0.50, XLM-R seed 45 is a clear low outlier in this small set.
That single run lowers the XLM-R mean materially, which confirms that choosing
the best-looking seed from one dev run would make the result sensitive to
initialization and training randomness.

## Seed variation under fold-selected thresholds

For each seed, the five fold scores are first averaged; the values below give
the mean, population standard deviation, and range of those per-seed CV means.
They quantify between-seed variation after each model gets fold-specific
threshold selection. Each CV mean is itself based on held-out fold predictions.

| Model family | Metric | Mean ± SD across seed CV means | Min–max (range) |
|---|---|---:|---:|
| XLM-R, 5 seeds | Safety Score | 72.50 ± 3.17 | 66.76–75.64 (8.88) |
| XLM-R, 5 seeds | R_U | 91.50 ± 2.03 | 88.10–93.94 (5.84) |
| XLM-R, 5 seeds | R_S | 80.99 ± 1.63 | 78.66–83.56 (4.90) |
| mBERT, 2 seeds | Safety Score | 74.19 ± 0.07 | 74.12–74.26 (0.14) |
| mBERT, 2 seeds | R_U | 92.23 ± 0.93 | 91.30–93.16 (1.86) |
| mBERT, 2 seeds | R_S | 81.96 ± 1.00 | 80.96–82.96 (2.00) |

The five XLM-R fold thresholds by seed were:

| Seed | Selected threshold by folds 1–5 |
|---:|---|
| 42 | 0.31, 0.25, 0.26, 0.25, 0.26 |
| 43 | 0.38, 0.55, 0.49, 0.38, 0.52 |
| 44 | 0.55, 0.52, 0.23, 0.38, 0.30 |
| 45 | 0.49, 0.50, 0.49, 0.49, 0.58 |
| 46 | 0.37, 0.39, 0.39, 0.39, 0.39 |

The thresholds vary substantially across seeds as well as between folds.
Therefore a threshold chosen for one XLM-R seed should not be copied blindly
to another seed or its probability average.

## Single models and probability averages

Each candidate's summary below reports common-threshold metrics on all dev
rows, its dev-optimized threshold and full-dev score, and the mean ± SD across
five held-out fold scores with per-fold threshold fitting.

| Candidate | Common .50 Safety / R_U / R_S | Tuned dev threshold | Tuned dev Safety / R_U / R_S | Fold Safety mean ± SD | Fold mean R_U / R_S |
|---|---:|---:|---:|---:|---:|
| XLM-R seed 42 | 73.68 / 87.72 / 85.96 | 0.26 | 74.26 / 93.46 / 80.80 | 74.06 ± 0.95 | 93.18 / 80.88 |
| XLM-R seed 43 | 75.06 / 90.16 / 84.90 | 0.52 | 75.10 / 89.50 / 85.60 | 74.52 ± 0.96 | 90.96 / 83.56 |
| XLM-R seed 44 | 72.04 / 90.54 / 81.50 | 0.35 | 72.38 / 93.32 / 79.06 | 71.50 ± 1.42 | 91.34 / 80.16 |
| XLM-R seed 45 | 67.22 / 88.76 / 78.46 | 0.49 | 67.30 / 90.12 / 77.18 | 66.76 ± 0.61 | 88.10 / 78.66 |
| XLM-R seed 46 | 75.30 / 90.84 / 84.46 | 0.39 | 75.70 / 93.88 / 81.82 | 75.64 ± 1.24 | 93.94 / 81.70 |
| Mean of five XLM-R seeds | 75.82 / 90.94 / 84.88 | 0.41 | 76.14 / 94.66 / 81.48 | 75.84 ± 0.88 | 94.26 / 81.58 |
| Mean of two mBERT seeds | 75.04 / 89.44 / 85.60 | 0.37 | 75.66 / 94.68 / 80.98 | 75.56 ± 1.49 | 94.62 / 80.94 |
| Existing four-run XLM-R/mBERT mean | 76.64 / 90.10 / 86.54 | 0.46 | 76.84 / 92.74 / 84.10 | **76.42 ± 1.23** | 93.90 / 82.52 |

The five-seed XLM-R probability mean raises the fold Safety Score over the
best single seed (75.84 versus 75.64) and lowers fold SD, but its fold mean
remains 0.58 points below the existing four-run ensemble (76.42). The
existing four-run mean also has the best full-dev score, while the full-dev
threshold is selected on the same labels and should not drive a final choice
by itself. The five-seed XLM-R mean's higher unsafe recall is paired with
lower safe recall; the composite Safety Score gives the balanced comparison.

## Recommendation

Do not replace the current candidate with one newly selected XLM-R seed. The
five-seed results show meaningful seed instability, and the seed-45 score
demonstrates why best-seed selection would be fragile. The five-XLM-R
probability average helps compared with the strongest single XLM-R seed but
does not beat the already-screened four-run XLM-R/mBERT mean on the shared
fold protocol. Keep the existing four-run ensemble as the strongest dev-only
ensemble candidate and retain the user's submitted system as the operational
baseline until an appropriate final-candidate decision is made. Do not upload
or adopt the five-seed ensemble based only on these dev results.

## Reproduction

Train the three additional seeds (the project virtual environment is used
normally; the base Python path below can be substituted if Windows blocks the
virtual-environment executable):

```powershell
.venv\Scripts\python.exe scripts\train_baseline.py --run-name xlm-roberta-base-256-seed44 --model-id FacebookAI/xlm-roberta-base --model-revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --max-length 256 --epochs 2 --train-batch-size 16 --gradient-accumulation-steps 2 --eval-batch-size 128 --seed 44
.venv\Scripts\python.exe scripts\train_baseline.py --run-name xlm-roberta-base-256-seed45 --model-id FacebookAI/xlm-roberta-base --model-revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --max-length 256 --epochs 2 --train-batch-size 16 --gradient-accumulation-steps 2 --eval-batch-size 128 --seed 45
.venv\Scripts\python.exe scripts\train_baseline.py --run-name xlm-roberta-base-256-seed46 --model-id FacebookAI/xlm-roberta-base --model-revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --max-length 256 --epochs 2 --train-batch-size 16 --gradient-accumulation-steps 2 --eval-batch-size 128 --seed 46
.venv\Scripts\python.exe scripts\evaluate_seed_stability.py
```

The evaluator aligns all seven model probability files, checks that IDs and
labels match, then computes each model and ensemble on the same dev rows and
folds. It writes `candidate_summary.csv`, `seed_results.csv`,
`fold_results.csv`, and `metadata.json` under ignored `outputs/seed-stability/`.
No prompts are read or printed by the evaluator. Checkpoints and per-example
probabilities remain local in ignored `models/` and `outputs/`.
