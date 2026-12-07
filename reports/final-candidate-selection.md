# Final candidate selection and calibration (issue #18)

## Decision

Select **RemBERT seed 43 at threshold 0.43** as the final development-phase
candidate. The threshold maximizes official Safety Score on the complete
train-only OOF probabilities over the pre-registered 0.20–0.80 grid in 0.01
increments. The same 0.43 threshold was selected independently from the other
four OOF folds in all five threshold-CV splits.

The decision is supported by a repeatable OOF improvement and one already
completed dev confirmation from issue #16. Do not change the threshold based
on dev-test leaderboard feedback. Issue #17 produced no augmentation
candidate because independent label review was unavailable.

The reproducible, locked inference/training settings are in
[`configs/candidate-rembert.yaml`](../configs/candidate-rembert.yaml). The
model checkpoint was fit from train only at `models/rembert-seed43-final/`,
which is Git-ignored. The training script's `--train-only` mode did not load
dev during this final fit, preserving the issue #16 full-train dev confirmation
as the candidate's single dev check. The fit used 20,000 rows and took 1,037.39
seconds (17.29 minutes) on the NVIDIA GeForce RTX 5070 Ti.

## Matched OOF candidate comparison

Only completed candidates with probabilities aligned to the same five
train-only folds are included. Metrics are Safety Score / unsafe recall
(`R_U`) / safe recall (`R_S`); fold columns are the mean and population SD of
threshold-CV held-out scores. OOF thresholds are selected on the remaining
OOF folds for each threshold-CV evaluation. Dev metrics use each candidate's
threshold selected on the full OOF set.

| Candidate | OOF threshold | OOF threshold-CV Safety ± SD (mean R_U / R_S) | Fold Safety range | Dev threshold | Dev Safety / R_U / R_S |
|---|---:|---:|---:|---:|---:|
| Four-model 256-token baseline | 0.44 | 76.59 ± 1.15 (93.27 / 83.32) | 74.30–77.35 | 0.44 | 76.76 / 93.52 / 83.24 |
| XLM-R 512-token seed 43 | 0.31 | 73.23 ± 2.01 (92.18 / 81.05) | 70.50–76.15 | 0.31 | 75.46 / 94.12 / 81.34 |
| Four 256-token models + XLM-R 512 | 0.46 | 76.56 ± 1.05 (93.79 / 82.77) | 74.90–77.60 | 0.46 | 76.44 / 92.74 / 83.70 |
| **RemBERT seed 43** | **0.43** | **81.00 ± 1.05 (95.15 / 85.85)** | **79.70–82.30** | **0.43** | **80.90 / 95.22 / 85.68** |
| Four 256-token models + RemBERT | 0.44 | 80.52 ± 0.32 (94.80 / 85.72) | 80.05–80.85 | 0.44 | 80.64 / 95.84 / 84.80 |

RemBERT improves on the four-model baseline by 4.41 OOF threshold-CV Safety
points and 4.14 dev points. Its threshold-CV score is higher in all five folds;
both class recalls also improve on dev. The equal-weight RemBERT blend has a
smaller fold SD but a lower mean OOF and dev Safety Score than RemBERT alone.
The 512-token candidate and its blend do not outperform the baseline
consistently. No weighted blend or new candidate was tuned in this selection.

## Why the threshold is 0.43

The official metric is `max(0, R_U + R_S - 100)`. At 0.43, RemBERT's full OOF
result is **81.00 Safety / 95.15 R_U / 85.85 R_S**. OOF threshold-CV chose 0.43
for each held-out fold and produced Safety Scores of 81.35, 82.30, 81.80,
79.85, and 79.70 (mean 81.00, SD 1.05). The same frozen threshold was then
confirmed once on labeled dev: **80.90 / 95.22 / 85.68**.

Compared with the current four-model mean at its OOF-selected threshold, the
selected system has higher unsafe and safe recall on dev. The operating point
still prioritizes unsafe recall (false negatives fall from 324 to 239) while
also improving safe recall (false positives fall from 838 to 716). The
standard deviation is descriptive because the OOF training sets overlap.
Threshold-CV is not fully nested with model training, as documented in issue
#14 and the RemBERT screen.

## Pinned candidate

| Setting | Locked value |
|---|---|
| Base model | `google/rembert` |
| Source revision | `65da5133da36e29dfca67d4f0dd9f7f9db21b563` |
| Fine-tuning seed | 43 |
| Maximum input length | 256 tokens |
| Epochs / learning rate | 2 / `2e-5` |
| Warmup / weight decay | 0.06 / 0.01 |
| Effective train batch | 32 (physical batch 4 × accumulation 8) |
| Memory/precision settings | gradient checkpointing, fp16 on CUDA |
| Unsafe decision threshold | 0.43 |
| Inference | local checkpoint only, deterministic eval mode, batch 4 |

The model revision and run settings are frozen in the config and training
report. The final full-train fit must read `train.csv` only. The issue #16 dev
confirmation already evaluated the same seed, model, length, and training
settings; no further dev threshold search is part of this selection.

## Controlled dev-test check

The locked checkpoint generated a dev-test ZIP and passed the official
format/coverage checker: **10,000 predictions, zero missing IDs, zero unknown
IDs**. The archive contains the required root-level `submission.csv`. The
predictions were written to the Git-ignored
`outputs/submissions/devtest-rembert-seed43-final/` directory. Dev-test is
label-free here: no score was read, and leaderboard feedback must not be used
to retune this candidate or threshold. The actual CodaBench practice
submission is tracked separately in issue #4.

| Artifact | SHA-256 |
|---|---|
| `submission.csv` | `b6afd745ed72bcf426b6215dfbb94566980245083e1457eac99e02697cfd9ca4` |
| `submission.zip` | `11b31caefbe0383c280ee17f920237583b604869cc0b394f7edc61e37a2f96fe` |

Transformers 4.57.6 emitted its `fix_mistral_regex` warning when reloading the
saved fast tokenizer, although the checkpoint is RemBERT. No Mistral-specific
fix was applied. The source and saved tokenizers produced identical token IDs
on nine synthetic multilingual spot-check strings. The official format check
then passed for the full dev-test input; this checks archive shape and ID
coverage only, not prediction quality.

```powershell
.venv\Scripts\python.exe scripts\train_baseline.py --train-only --gradient-checkpointing --run-name rembert-seed43-final --model-id google/rembert --model-revision 65da5133da36e29dfca67d4f0dd9f7f9db21b563 --max-length 256 --epochs 2 --train-batch-size 4 --gradient-accumulation-steps 8 --learning-rate 0.00002 --warmup-ratio 0.06 --weight-decay 0.01 --seed 43 --threshold 0.43 --model-dir models/rembert-seed43-final --report outputs/rembert-seed43-final/run.json
.venv\Scripts\python.exe scripts\create_submission.py --config configs\candidate-rembert.yaml --split devtest --batch-size 4
```

The checkpoint, predictions, and ZIP remain local and Git-ignored. No dev-test
labels or scores are part of the selection.
