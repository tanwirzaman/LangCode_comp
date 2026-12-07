# 512-token context comparison on retrained folds

## Goal and method

Issue #15 tests whether a 512-token XLM-R model improves the current
four-model 256-token mean. The baseline OOF probabilities come from issue
#14's five retrained folds. A seed-43 XLM-R model was trained anew at 512
tokens on those exact same folds, then its probabilities were compared alone
and in a fixed arithmetic mean with the existing four-member OOF baseline.
No blend weights were tuned.

Each fold held out 4,000 train rows (2,000 safe and 2,000 unsafe); its model
trained on the other 16,000. The new 512-token fits used XLM-R revision
`e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`, seed 43, two epochs, learning
rate `2e-5`, warmup 0.06, weight decay 0.01, effective batch 32 (8 × 4),
and fp16 on an RTX 5070 Ti. The five new model fits took **860.83 seconds
(14.35 minutes)**; peak allocated GPU memory ranged from 5.988 to 5.997 GiB.

The dev-set XLM-R tokenizer audit used `truncation=False` and included special
tokens. It wrote aggregate length counts and metrics only: no dev IDs, prompt
text, or per-example dev predictions were saved. Dev-test and test were not
read.

## Overall comparison

Metrics are Safety Score / unsafe recall (`R_U`) / safe recall (`R_S`). The
OOF-selected threshold is selected on all OOF labels, so its OOF score is an
in-sample selection result. The OOF threshold-CV estimate selects a threshold
on four folds of saved OOF predictions and scores the fifth; it is a useful
sensitivity check but is not fully nested with model training. Dev metrics
use thresholds selected from OOF and existing full-training dev probabilities.

| Candidate | OOF fixed at 0.46 | OOF threshold / in-sample OOF | OOF threshold-CV Safety ± SD (mean R_U / R_S) | Dev at OOF threshold | Dev at fixed 0.46 |
|---|---:|---:|---:|---:|---:|
| Four-model 256 baseline | 76.99 / 93.47 / 83.52 | 0.44 / 76.99 | **76.59 ± 1.15 (93.27 / 83.32)** | **76.76 / 93.52 / 83.24** | **76.84 / 92.74 / 84.10** |
| XLM-R 512, seed 43 | 73.44 / 91.91 / 81.53 | 0.31 / 73.77 | 73.23 ± 2.01 (92.18 / 81.05) | 75.46 / 94.12 / 81.34 | 74.36 / 91.06 / 83.30 |
| Mean of four 256 models plus XLM-R 512 | 76.70 / 93.18 / 83.52 | 0.46 / 76.70 | 76.56 ± 1.05 (93.79 / 82.77) | 76.44 / 92.74 / 83.70 | 76.44 / 92.74 / 83.70 |

The five-fold Safety scores at thresholds selected from the other OOF folds
were:

| Candidate | Thresholds, folds 1–5 | Fold Safety / R_U / R_S, folds 1–5 | Folds improved vs. baseline |
|---|---|---|---:|
| Four-model 256 baseline | 0.49, 0.49, 0.45, 0.46, 0.40 | 77.00 / 92.70 / 84.30; 77.25 / 91.35 / 85.90; 77.35 / 93.00 / 84.35; 77.05 / 93.15 / 83.90; 74.30 / 96.15 / 78.15 | — |
| XLM-R 512, seed 43 | 0.31, 0.50, 0.49, 0.31, 0.31 | 76.15 / 94.45 / 81.70; 73.35 / 87.10 / 86.25; 71.65 / 91.25 / 80.40; 70.50 / 92.85 / 77.65; 74.50 / 95.25 / 79.25 | 1 / 5 |
| Mean of four 256 models plus XLM-R 512 | 0.46, 0.40, 0.46, 0.46, 0.40 | 77.20 / 93.70 / 83.50; 77.35 / 94.35 / 83.00; 77.60 / 93.05 / 84.55; 74.90 / 92.05 / 82.85; 75.75 / 95.80 / 79.95 | 4 / 5 |

The standalone 512 model loses to the 256 baseline overall and on four of
five folds. Adding it to the mean produces nearly identical threshold-CV
performance (76.56 versus 76.59) but slightly lower fixed-threshold OOF and
dev scores. It therefore does not meet the bar for replacing the current
system. The blend's fold standard deviation is modestly smaller, but its
average score did not improve and one fold dropped by 2.15 points.

## What the tokenizer-length audit found

| XLM-R token length on dev | Rows | Share | Would truncate at 256 | Would truncate at 512 |
|---|---:|---:|---:|---:|
| 256 or fewer | 9,250 | 92.50% | 0 | 0 |
| 257–512 | 123 | 1.23% | 123 | 0 |
| More than 512 | 627 | 6.27% | 627 | 627 |
| **More than 256 total** | **750** | **7.50%** | **750** | — |

The earlier 922-row character-count slice was a rough proxy: only 750 dev
examples actually exceed 256 XLM-R tokens, and 627 exceed 512. Length alone
does not explain all errors.

For each model, the table below uses its threshold selected on OOF. The
256-token baseline recalls **R_U 73.40 / R_S 47.33** on examples that would
truncate at 256, with Safety 20.73. The 512-token model shifts this to **R_U
92.29 / R_S 33.69**, Safety 25.98. The 512-token model detects more unsafe
long prompts but falsely flags more safe ones. In the >512-token slice, the
five-member mean improves Safety from 14.59 to 17.06, while safe recall falls
from 41.80 to 37.94. These slice gains do not compensate for the lack of an
overall improvement.

| Candidate | Token slice | Rows | False positives | False negatives | Safety | R_U | R_S |
|---|---|---:|---:|---:|---:|---:|---:|
| Four-model 256 | ≤256 | 9,250 | 641 | 224 | 81.30 | 95.16 | 86.14 |
| Four-model 256 | 257–512 | 123 | 16 | 14 | 51.27 | 76.67 | 74.60 |
| Four-model 256 | >512 | 627 | 181 | 86 | 14.59 | 72.78 | 41.80 |
| XLM-R 512 | ≤256 | 9,250 | 685 | 265 | 79.46 | 94.27 | 85.19 |
| XLM-R 512 | 257–512 | 123 | 16 | 9 | 59.60 | 85.00 | 74.60 |
| XLM-R 512 | >512 | 627 | 232 | 20 | 19.07 | 93.67 | 25.40 |
| Five-member mean | ≤256 | 9,250 | 611 | 281 | 80.72 | 93.92 | 86.79 |
| Five-member mean | 257–512 | 123 | 11 | 16 | 55.87 | 73.33 | 82.54 |
| Five-member mean | >512 | 627 | 193 | 66 | 17.06 | 79.11 | 37.94 |

The 257–512 group has only 123 examples, so its slice scores are especially
noisy. The >512 slice contains 627 rows and is more informative, but its
results still come from a single new training seed.

## Decision

Keep the four-model 256-token system as the operational baseline. The 512
context produces a clear recall tradeoff on long prompts, not a repeatable
overall Safety gain. Do not replace the current configuration or submit a new
dev-test archive from this experiment. The 512 probabilities may remain a
research candidate if a later, preregistered multi-seed comparison supports
the long-prompt slice improvement without lowering overall performance.

## Reproduce

From the repository root, with the project environment and issue #14 OOF
outputs available:

```powershell
.venv\Scripts\python.exe scripts\evaluate_context_oof.py
```

The command verifies matching fold IDs and labels, trains five 512-token fold
models, compares them with the issue #14 baseline, evaluates the dev set at
OOF-selected thresholds, and writes aggregate results under ignored
`outputs/context-retrained-oof/`. Completed fold predictions are reused on
restart after their IDs and labels are checked.
