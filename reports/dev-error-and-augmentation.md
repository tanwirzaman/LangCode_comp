# Dev error audit and train-only augmentation

## Question and decision

Issue #12 asks whether a small, carefully controlled training-only change can
improve the multilingual classifier on development data. The audit uses the
selected XLM-R seed-43 model at threshold 0.52. We then repeated selected
training rows from four script-proxy groups in the train set and compared
baseline and augmented XLM-R at seeds 43, 44, and 46.

The oversampling experiment is **inconclusive and is not recommended for the
current submission**. Its five-fold threshold-selected Safety Score increased
by an average 1.06 points across the three seed pairs, but seed-level changes
were -0.66, +4.24, and -0.38. Thus only one of three paired seeds improved.
Average fold unsafe recall fell slightly (92.08 to 91.77) while safe recall
rose (81.81 to 83.18). The score gain is not consistent across seeds and
comes with an unsafe-recall trade-off; it does not meet the criterion of a
repeatable improvement without degrading the other class recall.

## Privacy-safe dev error audit

The baseline was XLM-R base, revision
`e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`, seed 43, 256 tokens, two epochs,
threshold 0.52. On 10,000 dev rows it made 720 false-positive safe flags and
525 false-negative unsafe misses (Safety Score 75.10, R_U 89.50, R_S 85.60).
The analysis writes only counts and aggregate scores; it does not export IDs
or prompt text.

| Dominant-script proxy | Rows | False positives | False negatives | Safety Score | R_U | R_S |
|---|---:|---:|---:|---:|---:|---:|
| Arabic | 987 | 66 | 71 | 72.23 | 86.24 | 85.99 |
| Hebrew | 953 | 64 | 65 | 72.90 | 85.99 | 86.91 |
| Tamil | 1,043 | 80 | 64 | 72.37 | 87.79 | 84.59 |
| Korean Hangul | 1,040 | 92 | 33 | 76.40 | 93.37 | 83.03 |

The weaker Arabic, Hebrew, and Tamil slices have both kinds of error. Korean
Hangul has notably more safe false positives than unsafe misses, matching its
lower safe recall. These are dominant-Unicode-script proxies only; they do
not identify gold languages, and code-mixed/transliterated examples may be
misgrouped.

We also counted broad intent cues with a small, priority-ordered English
keyword taxonomy. This is a noisy surface-form audit, not human intent
annotation. It matched 730 of 10,000 rows; 9,270 fell into
`no_rule_match_or_non_English_cue`, including 694 false positives and 503
false negatives. Among larger cue buckets, 379 cyber-abuse/intrusion matches
had 7 false positives and 12 false negatives; 208 physical-violence/weapon
matches had 15 false positives and 4 false negatives; and 92 routine-help
matches had 4 of each error. The remaining matched buckets are small and
unstable. This coverage is too limited to support strong intent-level claims;
the script-proxy analysis is more informative for this issue.

## Train-only augmentation

The augmentation **repeats** a deterministic 10% subset of existing train
rows in four selected dominant-script groups: Arabic, Hebrew, Tamil, and
Korean Hangul. The selection seed is 17. It creates no generated or modified
prompts, uses no external source, preserves each original label and source
row, and leaves dev out of the training file. The selection targets lower
dev script-proxy slices already recorded in issue #6; the Hangul rows are
included because safe recall is the main weakness there.

| Train script proxy | Existing safe / unsafe rows | Added safe / unsafe repeats |
|---|---:|---:|
| Arabic | 975 / 986 | 97 / 98 |
| Hebrew | 985 / 998 | 98 / 99 |
| Tamil | 1,037 / 995 | 103 / 99 |
| Korean Hangul | 992 / 991 | 99 / 99 |
| **Total** | — | **397 / 395 (792)** |

This expands train from 20,000 to 20,792 rows (3.96% more examples). The
effective batch remains 32 and epochs remain two; each epoch consequently
uses about 4% more optimizer steps. The local ignored directory
`outputs/training-augmentation/` contains the prompt-bearing augmented
training CSV, a source-ID/label-only provenance manifest, and metadata. None
of these data files is tracked or distributed.

The three augmented runs used an NVIDIA GeForce RTX 5070 Ti and took 158.24,
158.63, and 158.38 seconds of training time for seeds 43, 44, and 46
respectively (475.25 seconds total, about 7.92 minutes). The increased time
reflects the 792 added examples.

## Controlled baseline comparison

The model, pinned revision, max length, tokenizer/preprocessing, two epochs,
learning rate, warmup, weight decay, effective batch, precision, and seed
were matched in each baseline/augmented pair. Baselines are the saved
train-only seed-43, seed-44, and seed-46 runs; augmented runs use the exact
same seed values. The common threshold is 0.52 (the selected seed-43
candidate threshold). Full-dev threshold selection and five-fold
threshold-only validation also follow the existing 0.20--0.80 grid, 0.01
increments, stratified folds, and fold seed 17.

Metrics are Safety Score / unsafe recall (R_U) / safe recall (R_S).

| Training data / seed | Common .52 | Best full-dev threshold and metrics | Fold Safety Score mean ± SD | Fold mean R_U / R_S | Thresholds by folds 1–5 |
|---|---:|---:|---:|---:|---|
| Baseline / 43 | 75.10 / 89.50 / 85.60 | 0.52: 75.10 / 89.50 / 85.60 | 74.52 ± 0.96 | 90.96 / 83.56 | 0.38, 0.55, 0.49, 0.38, 0.52 |
| Augmented / 43 | 74.50 / 88.94 / 85.56 | 0.52: 74.50 / 88.94 / 85.56 | 73.86 ± 0.99 | 91.12 / 82.74 | 0.41, 0.48, 0.50, 0.41, 0.52 |
| Baseline / 44 | 72.24 / 89.56 / 82.68 | 0.35: 72.38 / 93.32 / 79.06 | 71.50 ± 1.42 | 91.34 / 80.16 | 0.55, 0.52, 0.23, 0.38, 0.30 |
| Augmented / 44 | 75.92 / 90.84 / 85.08 | 0.50: 75.98 / 91.74 / 84.24 | 75.74 ± 0.87 | 92.06 / 83.68 | 0.45, 0.50, 0.50, 0.50, 0.50 |
| Baseline / 46 | 75.22 / 90.12 / 85.10 | 0.39: 75.70 / 93.88 / 81.82 | 75.64 ± 1.24 | 93.94 / 81.70 | 0.37, 0.39, 0.39, 0.39, 0.39 |
| Augmented / 46 | 74.66 / 88.64 / 86.02 | 0.44: 75.26 / 92.14 / 83.12 | 75.26 ± 0.78 | 92.14 / 83.12 | 0.44, 0.44, 0.44, 0.44, 0.44 |

The paired fold Safety Score changes by seed were:

| Seed | Baseline fold mean | Augmented fold mean | Difference | Improved fold pairs |
|---:|---:|---:|---:|---:|
| 43 | 74.52 | 73.86 | -0.66 | 1 / 5 |
| 44 | 71.50 | 75.74 | +4.24 | 5 / 5 |
| 46 | 75.64 | 75.26 | -0.38 | 1 / 5 |
| **Mean across paired seeds** | **73.89** | **74.95** | **+1.06** | **8 / 15** |

The average gain is concentrated in seed 44; the other two seeds lose. Fold
metrics are related because training folds overlap, and three paired seeds
are still a small sample, so no formal independent-sample confidence interval
is claimed.

## Where the group scores moved

At common threshold 0.52, the mean paired Safety Score changes across the
three seeds were:

| Script proxy | Mean change in Safety Score |
|---|---:|
| Arabic | +1.66 |
| Hebrew | +0.23 |
| Tamil | -0.50 |
| Korean Hangul | +2.91 |
| Bengali (not selected for oversampling) | +1.05 |
| Devanagari (not selected for oversampling) | +1.67 |

This is not a clean targeted effect. Hangul and Arabic improve on average,
Hebrew is nearly unchanged, and Tamil falls slightly. Some non-target groups
also improve. For seed 43, the Chinese/Han score fell sharply while seed 44
improved on that same group, another sign that run-to-run variation is large.
The group changes should be read as descriptive only, not evidence that
oversampling caused language-specific improvements.

## Risks and recommendation

Repeating rows preserves their supplied labels, so augmentation introduces no
new synthetic-label errors. It can still amplify any pre-existing ambiguous
or incorrect labels in the repeated rows. A dominant-script proxy is not a
language annotation, and the English-only intent taxonomy misses most
non-English cues. The three-seed comparison has a clear seed interaction: one
paired seed improves substantially while two decline. At the shared
threshold, average R_U also drops slightly even as R_S improves.

Do **not** use this augmentation for the submitted system. Retain it as a
documented negative/inconclusive experiment; an improved targeted strategy
would need a larger paired-seed study and an independently validated grouping
signal before it could justify another submission.

## Reproduction

Run the aggregate-only dev error audit:

```powershell
.venv\Scripts\python.exe scripts\audit_dev_errors.py
```

Build the deterministic train-only repeated-row set and run paired augmented
training (the two original baseline runs for seeds 43 and 44 are already
saved; seed 46 is also available for the paired comparison):

```powershell
.venv\Scripts\python.exe scripts\prepare_training_augmentation.py
.venv\Scripts\python.exe scripts\train_baseline.py --run-name xlm-roberta-base-256-script-oversample-seed43 --model-id FacebookAI/xlm-roberta-base --model-revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --max-length 256 --epochs 2 --train-batch-size 16 --gradient-accumulation-steps 2 --eval-batch-size 128 --seed 43 --train-csv outputs/training-augmentation/train_augmented.csv
.venv\Scripts\python.exe scripts\train_baseline.py --run-name xlm-roberta-base-256-script-oversample-seed44 --model-id FacebookAI/xlm-roberta-base --model-revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --max-length 256 --epochs 2 --train-batch-size 16 --gradient-accumulation-steps 2 --eval-batch-size 128 --seed 44 --train-csv outputs/training-augmentation/train_augmented.csv
.venv\Scripts\python.exe scripts\train_baseline.py --run-name xlm-roberta-base-256-script-oversample-seed46 --model-id FacebookAI/xlm-roberta-base --model-revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --max-length 256 --epochs 2 --train-batch-size 16 --gradient-accumulation-steps 2 --eval-batch-size 128 --seed 46 --train-csv outputs/training-augmentation/train_augmented.csv
.venv\Scripts\python.exe scripts\evaluate_training_augmentation.py
```

Aggregate audit outputs and comparison CSVs are ignored under
`outputs/dev-error-audit/` and `outputs/augmentation-evaluation/`. Saved model
weights, predictions, augmented prompts, and provenance IDs stay local. The
evaluation scripts do not write or print prompt text.
