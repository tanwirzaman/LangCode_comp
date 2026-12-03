# Multilingual probability ensemble screen

## Summary

An arithmetic mean of unsafe-class probabilities from the four saved multilingual runs was the strongest candidate in this development-only screen. It scored **76.84** on all dev examples at threshold **0.46** and averaged **76.42 +/- 1.23** in five-fold threshold-only cross-validation. The current XLM-R seed-43 model scored 75.10 on full dev and averaged 74.52 +/- 0.96 in the same fold protocol.

This result supports making one planned dev-test practice submission with the ensemble. It does not establish that the ensemble will improve the hidden dev-test score or final test ranking. The ensemble's cross-fold score range overlaps the existing model's range, and the full-dev threshold is selected on the same dev labels used for reporting full-dev metrics.

## Compared candidates

All models were trained on train. This analysis reads only the saved `dev_probabilities.csv` files, which contain IDs, dev labels, and unsafe probabilities; it does not load or print prompt text. IDs were aligned exactly across all four runs and labels were checked for agreement.

| Candidate | Full-dev threshold | Full-dev Safety / R_U / R_S | Fold-CV Safety mean +/- SD | Fold-CV R_U mean | Fold-CV R_S mean |
|---|---:|---:|---:|---:|---:|
| XLM-R seed 43 | 0.52 | 75.10 / 89.50 / 85.60 | 74.52 +/- 0.96 | 90.96 | 83.56 |
| Mean: XLM-R seed 43 + mBERT seed 42 | 0.48 | 76.48 / 90.92 / 85.56 | 76.18 +/- 1.09 | 91.48 | 84.70 |
| Mean: all four mBERT/XLM-R runs | 0.46 | 76.84 / 92.74 / 84.10 | **76.42 +/- 1.23** | 93.90 | 82.52 |

## Per-fold threshold-only validation

Each fold contains a stratified 20% of dev. For each candidate, its threshold is selected on the other 80% by maximizing the official Safety Score over thresholds 0.20 through 0.80 in 0.01 increments, then all three metrics are computed on the held-out fold. The saved models and their dev probabilities are unchanged across folds; this is threshold-only cross-validation, not cross-validation of model training. Fold generation uses NumPy seed 17. Ties in threshold selection choose the lowest threshold in the ascending grid.

| Candidate | Fold | Selected threshold | Safety Score | R_U | R_S |
|---|---:|---:|---:|---:|---:|
| XLM-R seed 43 | 1 | 0.38 | 74.00 | 93.40 | 80.60 |
| XLM-R seed 43 | 2 | 0.55 | 76.10 | 90.20 | 85.90 |
| XLM-R seed 43 | 3 | 0.49 | 73.30 | 88.90 | 84.40 |
| XLM-R seed 43 | 4 | 0.38 | 74.20 | 92.30 | 81.90 |
| XLM-R seed 43 | 5 | 0.52 | 75.00 | 90.00 | 85.00 |
| XLM-R 43 + mBERT 42 | 1 | 0.48 | 76.40 | 90.10 | 86.30 |
| XLM-R 43 + mBERT 42 | 2 | 0.48 | 77.10 | 91.70 | 85.40 |
| XLM-R 43 + mBERT 42 | 3 | 0.49 | 74.60 | 89.20 | 85.40 |
| XLM-R 43 + mBERT 42 | 4 | 0.48 | 75.30 | 90.90 | 84.40 |
| XLM-R 43 + mBERT 42 | 5 | 0.41 | 77.50 | 95.50 | 82.00 |
| Mean of four multilingual runs | 1 | 0.46 | 76.20 | 91.30 | 84.90 |
| Mean of four multilingual runs | 2 | 0.42 | 76.50 | 95.30 | 81.20 |
| Mean of four multilingual runs | 3 | 0.38 | 75.20 | 94.60 | 80.60 |
| Mean of four multilingual runs | 4 | 0.46 | 75.50 | 92.60 | 82.90 |
| Mean of four multilingual runs | 5 | 0.42 | 78.70 | 95.70 | 83.00 |

The four-run average raises mean unsafe recall over XLM-R seed 43 but lowers mean safe recall. Its mean Safety Score improves by 1.90 points under this validation protocol. Before adopting it, compare the aggregate result on the official dev-test practice leaderboard; do not look up dev-test prompts in any external dataset, including MALICE sources.

## Reproduce

From the repository root:

```powershell
.venv\Scripts\python.exe scripts\evaluate_ensembles.py
```

The script checks exact ID alignment and label agreement, writes a candidate summary, per-fold results, and analysis metadata under `outputs/ensemble-analysis/`, and never prints prompt text. Those machine-readable outputs are local and Git-ignored. The selected exploratory ensemble settings are in [`configs/candidate-multilingual-ensemble.yaml`](../configs/candidate-multilingual-ensemble.yaml).
