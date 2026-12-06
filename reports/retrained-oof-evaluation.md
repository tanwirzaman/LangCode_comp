# Retrained out-of-fold model evaluation

## Purpose

Issue #14 replaces threshold-only screening over predictions from models
trained on the same complete training set with predictions from models
retrained outside each held-out fold. It compares the four current multilingual
members individually and as their arithmetic probability mean.

The workflow is implemented by
[`scripts/evaluate_retrained_oof.py`](../scripts/evaluate_retrained_oof.py)
and configured in
[`configs/retrained-oof-multilingual-four.json`](../configs/retrained-oof-multilingual-four.json).
All generated probabilities, fold IDs, and metadata are local in the
Git-ignored `outputs/retrained-oof-multilingual-four/` directory. Output CSVs
contain IDs, labels, folds, and probabilities but no prompt text.

## Fold design and training

The script reads only `train.csv` to build five deterministic stratified folds
(NumPy seed 17). Each fold holds out 4,000 rows: 2,000 safe and 2,000 unsafe.
Every member is initialized from its pinned public base-model revision and
trained for two epochs on the other 16,000 rows. Training has no fold-level
evaluation or early stopping. The held-out fold is passed to prediction
without labels; labels are joined after prediction for scoring. The code
checks exact ID coverage and label agreement before aggregation.

| Member | Model | Seed | Max length | Batch × accumulation | Fold fits |
|---|---|---:|---:|---:|---:|
| XLM-R seed 42 | `FacebookAI/xlm-roberta-base` | 42 | 256 | 16 × 2 | 5 |
| XLM-R seed 43 | `FacebookAI/xlm-roberta-base` | 43 | 256 | 16 × 2 | 5 |
| mBERT seed 42 | `google-bert/bert-base-multilingual-cased` | 42 | 256 | 32 × 1 | 5 |
| mBERT seed 43 | `google-bert/bert-base-multilingual-cased` | 43 | 256 | 32 × 1 | 5 |

All runs use two epochs, learning rate `2e-5`, warmup ratio 0.06, weight
decay 0.01, effective batch size 32, and fp16 on the RTX 5070 Ti. The 20 fits
took **2,128.27 seconds (35.5 minutes) of model training**. Fold checkpoints
are temporary and removed after scoring; per-fold probabilities are saved so
an interrupted run can resume.

The workflow loads `dev.csv` only after OOF training finishes, to check the
existing full-training member probabilities at OOF-selected thresholds. It
does not open `devtest.csv` or `test.csv`.

## Results

Metrics are Safety Score / unsafe recall (`R_U`) / safe recall (`R_S`). The
fixed threshold 0.46 is the submitted ensemble threshold. The OOF-selected
threshold is chosen from the full OOF set, so its score on that same set is a
selection result, not an unbiased estimate. The threshold-CV column selects a
threshold on the other four OOF folds, then scores the held-out OOF fold; its
additional limitation is described below.

| Candidate | OOF at fixed 0.46 | OOF-selected threshold / same-OOF score | OOF threshold-CV Safety mean ± SD (mean R_U / R_S) | Dev at OOF-selected threshold |
|---|---:|---:|---:|---:|
| XLM-R seed 42 | 73.23 / 91.27 / 81.96 | 0.43 / 73.30 | 72.64 ± 1.12 (91.39 / 81.25) | 74.00 / 90.50 / 83.50 |
| XLM-R seed 43 | 72.79 / 91.30 / 81.49 | 0.44 / 72.88 | 72.65 ± 4.70 (92.47 / 80.18) | 74.92 / 92.26 / 82.66 |
| mBERT seed 42 | 72.36 / 91.07 / 81.29 | 0.35 / 73.14 | 72.94 ± 2.94 (93.10 / 79.84) | 74.56 / 94.10 / 80.46 |
| mBERT seed 43 | 73.77 / 90.83 / 82.94 | 0.34 / 74.52 | 74.39 ± 0.70 (93.77 / 80.62) | 74.28 / 93.42 / 80.86 |
| **Four-model mean** | **76.99 / 93.47 / 83.52** | **0.44 / 76.99** | **76.59 ± 1.15 (93.27 / 83.32)** | **76.76 / 93.52 / 83.24** |

The four-model mean is the strongest candidate in this comparison. Its
threshold-CV mean is 2.20 points above the strongest single model (mBERT seed
43), and its dev confirmation at threshold 0.44 is also higher than any
single member in this table. The five threshold-CV cutoffs for the mean were
0.49, 0.49, 0.45, 0.46, and 0.40, showing some fold sensitivity.

The OOF-selected threshold for the mean is 0.44, but the independent dev
confirmation at 0.44 was **76.76 / 93.52 / 83.24**. At the submitted 0.46
threshold, dev was **76.84 / 92.74 / 84.10**. The 0.08-point difference is
small and does not support changing the operational threshold based on this
run. Keep the current submission settings until a stronger, preplanned
comparison gives a repeatable improvement.

## Interpretation and limitations

- OOF models train on 16,000 rather than all 20,000 training rows, so their
  score may understate the performance of the final full-training models.
- The five OOF training sets overlap. Fold scores are therefore dependent;
  their standard deviation is descriptive and is not an independent-sample
  confidence interval.
- The threshold-CV check is **not fully nested model cross-validation**. An
  OOF probability used to fit a threshold may come from a model whose
  training set included examples in the threshold-evaluation fold. Treat
  threshold-CV scores as sensitivity checks, not as unbiased outer-fold
  estimates. The dev result at a threshold fixed from OOF is the separate
  confirmation step, though dev has been used in earlier model development.
- The best threshold selected on the full OOF labels is selection-biased on
  those same labels. Its in-sample score is reported only to show the sweep
  result; the held-out dev score is the confirmation metric.
- Current settings and candidates were specified before this OOF run, but
  earlier experiments used dev for selection. These results do not replace
  the final hidden test evaluation.

## Reproduce

From the repository root, with the project environment and local starter-kit
files available:

```powershell
.venv\Scripts\python.exe scripts\evaluate_retrained_oof.py
```

The default config trains all 20 member-fold models and writes member OOF
probabilities, the four-model candidate probabilities, fold and threshold
metrics, dev confirmation, runtime metadata, and an integrity manifest under
ignored `outputs/`. If interrupted, rerunning the command reuses completed
fold predictions after checking their IDs and labels. The local data, models,
and outputs are not committed.
