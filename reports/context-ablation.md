# XLM-R context-length ablation: 256 versus 512 tokens

## Question and result

Does allowing XLM-R base to see up to 512 tokens improve the selected 256-token
seed-43 classifier? Both runs use the same pinned XLM-R checkpoint revision,
seed, training data, two epochs, learning rate, weight decay, warmup, effective
batch size, and evaluation protocol. Only the context limit and the physical
microbatch/accumulation split needed to fit the longer context changed.

The 512-token run is **competitive, with a small and not yet conclusive gain**.
Using the same 0.20--0.80 threshold sweep, its full-dev Safety Score is 75.62
versus 75.10 for 256 tokens (+0.52). In matched five-fold threshold-only
validation it averages 75.20 +/- 1.47 versus 74.52 +/- 0.96 (+0.68), but it
wins only four of five folds. One additional model-training seed would be
needed to establish that this small gain is repeatable. The fold thresholds
also shift down substantially, so the 256-token threshold of 0.52 must not be
carried over to this model.

## Controlled training setup

| Setting | 256-token reference | 512-token ablation |
|---|---:|---:|
| Model and revision | XLM-R base, `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` | same |
| Seed / epochs | 43 / 2 | 43 / 2 |
| Learning rate / warmup / weight decay | 2e-5 / 0.06 / 0.01 | same |
| Effective train batch | 32 (16 x 2) | 32 (8 x 4) |
| Maximum tokens | 256 | 512 |
| Precision | fp16 | fp16 |
| Hardware | NVIDIA GeForce RTX 5070 Ti | same |
| Runtime | See issue #6 baseline record | 251.18 seconds training |

The 512-token experiment reduced the physical per-device batch from 16 to 8
and increased accumulation from 2 to 4 to preserve an effective batch of 32
within GPU memory. No out-of-memory errors occurred. Training read the
train split; threshold selection and metrics used the dev split only. No
dev-test or test examples were used for fitting, tuning, or model selection.

## Dev results

The metric order below is Safety Score / unsafe recall (`R_U`) / safe recall
(`R_S`). Each full-dev threshold is selected by maximizing Safety Score on dev
over 0.20 through 0.80 at step 0.01; therefore the full-dev values are
selection metrics, not unbiased generalization estimates.

| Context | Full-dev threshold | Full-dev Safety / R_U / R_S | Five-fold Safety mean +/- SD | Fold mean R_U | Fold mean R_S | Thresholds by fold |
|---|---:|---:|---:|---:|---:|---|
| 256 | 0.52 | 75.10 / 89.50 / 85.60 | 74.52 +/- 0.96 | 90.96 | 83.56 | 0.38, 0.55, 0.49, 0.38, 0.52 |
| 512 | 0.20 | 75.62 / 96.10 / 79.52 | 75.20 +/- 1.47 | 95.12 | 80.08 | 0.20, 0.35, 0.22, 0.22, 0.22 |

Five equal folds were stratified from the 10,000 dev rows using NumPy seed 17.
For each fold, the threshold was chosen on the other four folds using the same
grid, then scored on the held-out fold. The fold scores for 256 were 74.00,
76.10, 73.30, 74.20, and 75.00. For 512 they were 76.20, 73.50, 74.00,
74.80, and 77.50. Thus the 512 model improves four folds, with a 2.60-point
drop on fold 2. The selected threshold lies at the bottom of the grid for
both the full-dev run and fold 1; this is a warning that the result is
sensitive to threshold choice and deserves a wider-grid sensitivity check
before any final selection.

At the training script's default threshold of 0.50, 512 scored 74.18 / 90.00 /
84.18 on dev. The tuned 0.20 threshold shifts the operating point toward
unsafe recall (96.10) at the cost of safe recall (79.52). For reference,
applying the 256 threshold 0.52 to the 512 probabilities gives 73.82 / 88.68 /
85.14, confirming that calibrated thresholds are model-specific.

## Dev-test packaging check

Because the dev-only result is competitive, the saved 512-token checkpoint
was run through the normal inference path on the label-free dev-test split
with threshold 0.20. The official scorer's archive/coverage check passed:
10,000 predictions, zero missing IDs, zero unknown IDs, and the expected ZIP
shape. This is a format and inference smoke check only; no dev-test labels or
score were inspected, and the result was not used to tune the model.

Reproduce inference with:

```powershell
.venv\Scripts\python.exe scripts\create_submission.py --config configs\candidate-xlm-roberta-512.yaml --split devtest
```

## Reproduction and artifacts

Train from the repository root (the checkpoint and raw data stay local):

```powershell
.venv\Scripts\python.exe scripts\train_baseline.py --run-name xlm-roberta-base-512-seed43 --model-id FacebookAI/xlm-roberta-base --model-revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --max-length 512 --epochs 2 --train-batch-size 8 --gradient-accumulation-steps 4 --eval-batch-size 32 --seed 43
```

Recompute the aligned threshold sweep and folds from saved probabilities:

```powershell
.venv\Scripts\python.exe scripts\evaluate_context_ablation.py
```

Machine-readable dev results and fold details are written under the ignored
`outputs/context-ablation/` directory. The training checkpoint is in ignored
`models/xlm-roberta-base-512-seed43/`. These files are not committed. The
analysis reads IDs, labels, and probabilities only and never prints prompt
text.

## Decision

Keep 512 as a viable candidate for further validation because matched-fold
mean performance is modestly higher and four folds improve. Do not call this
a repeatable win yet: the full-dev threshold sits on the sweep boundary, the
fold variability is larger, and this is one training seed. Re-evaluate with a
wider threshold sensitivity grid and another seed before changing the
competition submission candidate.
