# RemBERT encoder screen (issue #16)

## Question

Does a distinct multilingual encoder improve the current four-model XLM-R/mBERT
probability ensemble, especially on the examples where its members disagree?
This screen compares the public [RemBERT checkpoint](https://huggingface.co/google/rembert)
against the same issue #14 out-of-fold (OOF) folds and then checks the selected
configurations on dev. The checkpoint revision is pinned to
`65da5133da36e29dfca67d4f0dd9f7f9db21b563`.

The reproducible config is
[`configs/rembert-oof.json`](../configs/rembert-oof.json), and the runner is
[`scripts/evaluate_rembert_oof.py`](../scripts/evaluate_rembert_oof.py). Run it
from the repository root with the project's Python environment:

```powershell
.venv\Scripts\python.exe scripts\evaluate_rembert_oof.py
```

Aggregate outputs are written to the Git-ignored `outputs/rembert-oof/` folder.
The runner writes only IDs, labels, fold numbers, probabilities, and aggregate
metrics; it does not write prompt text or per-example dev probabilities.

## Protocol

- Train-only data is divided into the exact five stratified folds from issue
  #14 (seed 17), with 16,000 fit rows and 4,000 held-out rows per fold. Fold
  membership and all IDs/labels are checked against the existing four member
  OOF files before comparison.
- RemBERT is fine-tuned for two epochs at learning rate `2e-5`, warmup ratio
  `0.06`, weight decay `0.01`, max input length 256, seed 43, and effective
  batch size 32. Physical batch 4 with accumulation 8 and gradient
  checkpointing fit on the RTX 5070 Ti.
- The candidates are the current four-member probability mean, RemBERT alone,
  and the equal-weight mean of those five members. Their OOF rows are exactly
  ID-aligned. Thresholds are swept from 0.20 to 0.80 in 0.01 steps.
- After OOF evaluation, a fresh RemBERT is trained on all 20,000 train rows.
  The thresholds remain those selected from OOF, then the model is checked on
  the 10,000 labeled dev rows. Dev labels are not used for fitting or threshold
  selection.
- The high-disagreement group uses standard deviation `>= 0.05` across the
  four baseline member probabilities. Script groups are inferred from Unicode
  script; they are proxies because official per-language labels are not
  supplied.
- `devtest.csv` and `test.csv` were not read. Prompt text is neither printed
  nor written by the experiment.

Each of the five OOF fits took 12.84–12.96 minutes; their combined training
time was 64.42 minutes. The full-train model for dev confirmation took 16.09
minutes. Total measured model training time was **80.52 minutes**, excluding
tokenization, checkpoint download, prediction, and report generation. Peak
allocated GPU memory was **9.817 GiB**. Per-fold predictions are saved and
validated so an interrupted run can resume from completed folds.

## Overall comparison

Metrics are Safety Score / unsafe recall (`R_U`) / safe recall (`R_S`). The
primary result is dev at an OOF-selected threshold. The fixed 0.46 columns are
included to show the candidates at the current ensemble threshold.

| Candidate | OOF at 0.46 | OOF threshold-CV Safety mean ± SD (mean R_U / R_S) | OOF-selected threshold | Dev at OOF-selected threshold | Dev at 0.46 |
|---|---:|---:|---:|---:|---:|
| Current four-model mean | 76.99 / 93.47 / 83.52 | 76.59 ± 1.15 (93.27 / 83.32) | 0.44 | 76.76 / 93.52 / 83.24 | 76.84 / 92.74 / 84.10 |
| **RemBERT** | **80.89 / 94.42 / 86.47** | **81.00 ± 1.05 (95.15 / 85.85)** | **0.43** | **80.90 / 95.22 / 85.68** | **80.96 / 94.32 / 86.64** |
| Four models + RemBERT, equal mean | 80.56 / 95.29 / 85.27 | 80.52 ± 0.32 (94.80 / 85.72) | 0.44 | 80.64 / 95.84 / 84.80 | 80.64 / 95.08 / 85.56 |

RemBERT's threshold-CV Safety Score exceeded the four-model mean in all five
folds (RemBERT: 79.70–82.30; baseline: 74.30–77.35). The equal-weight five-
model mean was also above baseline in every fold and had lower fold variation,
but it remained 0.48 points below standalone RemBERT in mean OOF threshold-CV
score. On dev, standalone RemBERT was 4.14 points above baseline at thresholds
fixed from OOF; the equal mean was 3.88 points above baseline.

## High-disagreement subset

On dev, 3,030 rows meet the baseline disagreement cutoff. At OOF-selected
thresholds, the current ensemble made 822 errors on this group. RemBERT made
641: it corrected **385** baseline errors while introducing **204** errors on
baseline-correct rows, for a net reduction of 181 errors. The equal-weight
five-model mean made 642 errors, correcting 301 and introducing 121. The
corresponding subgroup Safety Scores were 35.65 for baseline, 49.09 for
RemBERT, and 48.22 for the five-model mean.

| Dev disagreement group | Rows | Current four-model errors | RemBERT errors | Four + RemBERT errors |
|---|---:|---:|---:|---:|
| High (`std >= 0.05`) | 3,030 | 822 | **641** | 642 |
| Low (`std < 0.05`) | 6,970 | 340 | **314** | 326 |

This is evidence of complementary behavior in this dataset, not a guarantee
that disagreement-based routing will improve hidden test performance.

## Script-proxy results on dev

Each group is assigned from Unicode script heuristics, not ground-truth
language metadata. Safety Score is reported at thresholds fixed from OOF.

| Script proxy | Rows | Four-model Safety | RemBERT Safety | Change |
|---|---:|---:|---:|---:|
| Arabic | 987 | 75.48 | 77.64 | +2.16 |
| Bengali | 1,039 | 78.31 | 82.69 | +4.38 |
| Chinese/Han | 943 | 78.23 | 81.75 | +3.52 |
| Cyrillic | 1,042 | 76.54 | 80.76 | +4.22 |
| Devanagari | 962 | 77.71 | 84.83 | +7.12 |
| Hebrew | 953 | 74.94 | 80.30 | +5.35 |
| Japanese kana | 967 | 79.91 | 81.77 | +1.87 |
| Korean Hangul | 1,040 | 77.67 | 83.25 | +5.58 |
| Tamil | 1,043 | 75.42 | 79.03 | +3.62 |
| Thai | 988 | 74.41 | 78.37 | +3.97 |

The target-script proxies all improved. The non-target-script proxy (34 rows)
fell from 33.33 to 28.07, and the multiple-target-script proxy has only two
rows, so neither small group supports a stable conclusion.

## Decision and limits

**Promote RemBERT as the leading candidate for the next submission build.** It
improved both OOF threshold-CV and post-selection dev Safety Score, increased
both recalls on dev, beat the current ensemble in every OOF fold, and reduced
errors on the high-disagreement dev subset. The equal-weight blend is a viable
lower-variance alternative, but is slightly weaker in OOF and dev aggregate
Safety Score.

This screen does not itself replace the packaged four-model submission: the
full-train RemBERT used for dev confirmation was temporary and its checkpoint
was not saved. A follow-up submission build should save a reproducible full-
train checkpoint, validate inference/packaging on label-free dev-test, and
compare that scored practice submission before changing the operational
artifact. No dev-test or test labels were used here.

The OOF threshold-CV is a threshold sensitivity check, not fully nested model
cross-validation: probabilities used to select a threshold on four OOF folds
come from fold models whose training sets may have included examples from the
held-out fold. Its fold standard deviation is descriptive because OOF training
sets overlap. Full-OOF threshold scores are selection-biased on those same
rows. Dev at the frozen OOF threshold is the separate confirmation, but dev
has been used in earlier project development. Hidden test performance remains
unknown.
