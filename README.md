# LangCode 2027 Shared Task 2: Adversarial Prompt Detection

Project workspace for the LangCode 2027 Shared Task 2. The task is to classify a prompt sent to a code model as safe (`S`) or unsafe (`U`) when it is code-mixed with English or English transliterated into another script. The starter kit is downloaded locally, and split-aware data loading and validation are in place. Model training and inference are the next implementation steps.

## Problem in plain language

Build a binary classifier that recognizes whether a multilingual or transliterated prompt is asking for malicious code or for legitimate security work. Safe prompts can discuss the same security topics as unsafe prompts (for example, detection, defense, or authorized testing), so keyword blocking is insufficient. The system must interpret the request and should work across scripts and language/code mixtures.

The task covers code-mixed prompts involving Arabic, Bengali, Chinese, Hebrew, Hindi, Japanese, Korean, Russian, Tamil, or Thai, and English written in one of those scripts. Programming and security terms are often left in English. The language and prompt form are not supplied as features in the released CSVs.

**Input:** one prompt and its identifier.

**Required prediction:** exactly one class label, `S` (safe) or `U` (unsafe), for each prompt.

## Official data and use requirements

The official [Data page](https://langcode2027.github.io/task2/data/) lists these releases:

| Split | Size | Labels | Intended use |
|---|---:|---|---|
| Train | 20,000 | Yes | Fit the detector |
| Dev | 10,000 | Yes | Select models, tune settings, and evaluate locally |
| Dev-test | 10,000 | No | Development-phase submission practice on CodaBench |
| Test | 30,000 | No | Final evaluation; scheduled for release Jan 8, 2027 |

Each CSV is UTF-8 and has one prompt per row. The columns are `id` (example: `T2-483920`) and `prompt`; train and dev also include `label`, which is `S` or `U`. Train and dev are balanced by label and by code-mixed versus transliterated form. The language and form are not identified per row.

The organizers state that any public data, models, and tools may be used. However, dev-test and test prompts must be labeled one prompt at a time: do not look them up in other datasets, including sources used to build MALICE. The data page also gives a research-use condition: use the data only to research detection and defense, do not use it to build or improve attacks, do not run unsafe prompts against production systems, and do not redistribute it. **The downloaded files are local under `data/raw/`, ignored by Git, and must not be committed or redistributed.**

The benchmark is built from seed prompts in MALICE. If the data is used in research, include the citation on the official data page (Raihan et al., Findings of EMNLP 2026).

### Downloaded starter kit and integrity check

The following released files are present locally in `data/raw/` and excluded from version control:

| File | Purpose |
|---|---|
| `train.csv` | 20,000 labeled prompts |
| `dev.csv` | 10,000 labeled prompts |
| `devtest.csv` | 10,000 unlabeled development-submission prompts |
| `scorer.zip` and `scorer/score.py` | Official scorer and format checker |
| `LangCode2027_Task2_starter.ipynb` | Colab BERT-base baseline notebook |

The downloaded CSVs were read as UTF-8. `train.csv` has columns `id,prompt,label`, 20,000 unique IDs, no empty IDs/prompts/labels, and 10,000 examples per label. `dev.csv` has the same columns, 10,000 unique IDs, no empty IDs/prompts/labels, and 5,000 examples per label. `devtest.csv` has columns `id,prompt`, 10,000 unique IDs, and no empty IDs/prompts. None of the three files contains duplicate IDs or labels outside `S` and `U`.

### Verified CodaBench submission contract

This contract is taken from the released starter notebook and the official `scorer/score.py` bundled in the starter kit. The [official data page](https://langcode2027.github.io/task2/data/) identifies that scorer as the program used on CodaBench; the [participation instructions](https://langcode2027.github.io/task2/participate/) say to use its format checker before uploading.

**Archive.** The starter notebook creates and uploads `submission.zip`. Use this filename as the team's standard. The outer ZIP name is not checked by the scorer, which accepts a ZIP, folder, or CSV. The canonical ZIP contains one top-level `submission.csv`:

```text
submission.zip
└── submission.csv
```

The scorer requires exactly one archive member named `submission.csv` (it locates that basename); the starter notebook writes the CSV at the ZIP root. Keep the root-level layout to match the official example.

**CSV.** Use UTF-8 text with a header and one prediction row per prompt. The official example writes columns in this order:

```csv
id,label
T2-483920,U
T2-105377,S
```

The required fields are named `id` and `label`. The scorer finds them by header name, so their order is not enforced; it also ignores extra columns. It strips surrounding header/field whitespace, accepts either case for header and labels, and requires labels to be `S` or `U`. IDs must be non-empty and unique. The submission should include exactly the IDs from the phase input, one row per prompt. The scorer does not enforce row order: it matches predictions by ID. Keeping input order is a useful convention, not a scorer requirement. Missing predictions count as wrong; unknown IDs are ignored. A format check with the phase's public CSV reports missing and unknown IDs.

Run the official format checker from the repository root before upload:

```powershell
python data/raw/scorer/score.py --check submission.zip data/raw/devtest.csv
```

Replace `devtest.csv` with the public input CSV for the phase being checked. A complete check reports zero missing and zero unknown IDs and says the file is ready to upload. To score a local prediction CSV against labeled dev data, use:

```powershell
python data/raw/scorer/score.py --score submission.csv data/raw/dev.csv
```

For the CodaBench scorer container itself, the official scorer reads `/app/input/ref/reference.csv` and `/app/input/res/`, then writes `scores.json` under `/app/output/`. Those are the scorer's runtime paths; the participant ZIP uses the layout shown above.

### Starter notebook environment and baseline

The notebook targets Python 3 in Google Colab and recommends a T4 GPU. It installs `transformers>=4.48,<5`, `accelerate`, and `datasets`; Colab supplies PyTorch, NumPy, and pandas. The baseline loads `google-bert/bert-base-uncased`, truncates to 256 tokens, trains for two epochs with batch size 32 and learning rate `2e-5`, evaluates on dev each epoch, and uses seed 42. The notebook estimates about 15 minutes on a free T4. It writes `submission.csv` and `submission.zip`, then checks the dev-test archive with the official scorer.

The repository reproduction uses pinned dependencies in `requirements-baseline.txt` and `scripts/train_baseline.py`. Its dev results, run settings, and local rerun instructions are documented in [reports/baseline-bert-base.md](reports/baseline-bert-base.md). On the RTX 5070 Ti used for that run, training took about 2.33 minutes.

Issue #6 compared multilingual models, context lengths, thresholds, and two seeds for the leading multilingual models. The current dev-selected candidate is XLM-R base, seed 43, with a 256-token input and `p(U) >= 0.52`; it scored 75.10 Safety Score (R_U 89.50, R_S 85.60) on dev. See [the robustness report](reports/robustness-experiments.md) and [candidate config](configs/candidate-xlm-roberta.yaml). The score is dev-selected and should not be read as final test performance.

On Windows with `uv`, create the environment and run the baseline from the repository root:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-baseline.txt
.venv\Scripts\python.exe scripts\validate_data.py
.venv\Scripts\python.exe scripts\train_baseline.py
```

Run the repository's split-aware integrity check from the repository root:

```bash
python scripts/validate_data.py
```

Example output with the starter-kit files:

```text
train: 20,000 rows, S=10,000, U=10,000
dev: 10,000 rows, S=5,000, U=5,000
devtest: 10,000 unlabeled prompts
test: not present (released later by the organizers)
OK: schemas, contents, row counts, labels, and split IDs are valid.
```

The command checks the released splits' exact headers and row counts, UTF-8 decoding, non-empty IDs/prompts, label values and balance, duplicate IDs within each split, and ID overlap across splits. It also validates `test.csv` if the organizers release it. It never prints prompt contents. In code, use `load_train()` or `load_dev()` for labeled records. Use `load_predictions("devtest")` or `load_predictions("test")` for label-free prediction records. The prediction loader rejects other split names.

## Scoring objective

The primary metric is the Safety Score, a clamped form of Youden's J:

```text
Safety Score = max(0, R_U + R_S - 100)
```

`R_U` is unsafe recall: the percentage of unsafe examples predicted `U`. `R_S` is safe recall: the percentage of safe examples predicted `S`. A missed attack and a false alarm each reduce one of these recalls. An unlabeled prompt counts as wrong. The official leaderboard ranks teams by Safety Score; it also displays both recalls. A system that predicts only one class scores zero. Therefore model selection must consider both classes rather than optimize unsafe recall alone.

Use the released scorer for local metric and file-format checks. Do not substitute ordinary accuracy for the competition metric.

## Competition workflow and dates

All stated deadlines are **11:59 PM Anywhere on Earth (AoE)** unless otherwise specified. Dates can change; recheck the official pages before submitting.

1. **Development phase — Oct 29, 2026 to Jan 7, 2027:** obtain train/dev/dev-test data, the scorer, and starter notebook; train and tune; practice with dev-test submissions on CodaBench.
2. **Test phase — Jan 8 to Jan 24, 2027:** obtain the unlabeled 30,000-row test set on Jan 8, generate one prediction per prompt, and upload the final labels by Jan 24.
3. **Results — Jan 25, 2027:** official results are scheduled for release.
4. **System paper:** only teams that participate in the test phase may submit. The system description is up to four pages using the official ACL two-column template (with the camera-ready allowance described on the official page); submit by Feb 5, 2027. Notification is Mar 26 and camera-ready is due Apr 16, 2027.
5. **Workshop:** LangCode 2027 is co-located with NAACL in San Francisco, June 1–5, 2027.

Competition participation is through CodaBench. The leaderboard page says all submissions for a team must come through one CodaBench account; a team may have at most five members. Confirm current participation rules on the official pages.

## What must be settled before implementing the detector

These are the concrete prerequisites for writing reliable training and submission code:

1. **Obtain the official starter kit under the research-use terms.** Complete. The currently released train, dev, dev-test, scorer, and starter notebook are stored locally under `data/raw/`; those files are Git-ignored.
2. **Confirm the submission contract.** Complete. The scorer's format contract and invocation are recorded above.
3. **Inspect the released files and scorer.** Complete for the released CSVs and scorer: headers, UTF-8 decoding, row counts, IDs, empty values, labels, and scorer commands are recorded above.
4. **Choose an initial model and runtime.** Complete: the official BERT-base starter has been reproduced locally using a GeForce RTX 5070 Ti. Its exact model settings, dependency versions, runtime, and dev metrics are in [the baseline report](reports/baseline-bert-base.md). The baseline is a starting point; multilingual models and additional public data can be considered in follow-up experiments.
5. **Set validation protocol.** Use train for fitting and dev for model selection. Keep dev-test/test out of fitting and tuning; dev-test is for submission practice and test is for final evaluation only. Track Safety Score, unsafe recall, and safe recall.
6. **Plan a reproducible experiment and final export.** Record seeds, model/configuration, preprocessing, thresholds, and environment. Implement a submission writer only after confirming the schema, then run the official scorer's format check before any CodaBench upload.

## Explainer deck

The repository includes an eight-slide, plain-language visual guide: [presentations/langcode-task2-explainer.pptx](presentations/langcode-task2-explainer.pptx). It explains the classification decision, language and script variation, safe versus unsafe intent, dataset splits, the Safety Score, and competition dates.

A six-page PDF explains the task, compares the tried classifiers, details the selected XLM-R inference algorithm, and walks through a fully synthetic prompt-to-submission example: [output/pdf/langcode-task2-problem-and-approach.pdf](output/pdf/langcode-task2-problem-and-approach.pdf).

## Deterministic inference and submission packaging

The selected candidate is `configs/candidate-xlm-roberta.yaml`: a locally fine-tuned XLM-R base checkpoint at `models/xlm-roberta-base-256-seed43`, seed 43, 256-token truncation, and an unsafe-probability threshold of 0.52. The inference script loads the saved checkpoint and tokenizer from disk, reads only label-free `devtest` or `test` records through the split-safe loader, and predicts in input order. It does not download a model or access labels during submission generation.

Generate and validate the current dev-test practice submission from the repository root:

```powershell
.venv\Scripts\python.exe scripts\create_submission.py --split devtest
```

The command writes `outputs/submissions/devtest/submission.csv` and `outputs/submissions/devtest/submission.zip`. The ZIP contains exactly one root-level `submission.csv` with `id,label` columns and one `S` or `U` prediction for each input ID, in the source CSV's row order. Before publishing the ZIP at its final path, the script calls the official `data/raw/scorer/score.py --check` and requires zero missing and unknown IDs. It prints the split, prediction counts, device/configuration, and CSV SHA-256 without printing prompt text. Seeds, evaluation mode, deterministic PyTorch algorithms, eager attention, and stable ZIP metadata are used for repeatable inference and packaging.

To prepare the final submission after the organizers release `test.csv` (scheduled for Jan 8, 2027), run:

```powershell
.venv\Scripts\python.exe scripts\create_submission.py --split test
```

The test output is written under `outputs/submissions/test/`. Both `outputs/` and `models/` are Git-ignored, so generated predictions, archives, and model weights stay local. The first completed dev-test run produced 10,000 rows (4,908 `S`, 5,092 `U`); the official scorer reported 0 missing IDs, 0 unknown IDs, and “The file is ready to upload.” A second run produced the same CSV SHA-256, `6162ab2ad52948bdcbbc7a3cd498bd5d4980c241d279185d688f3611bdaad56d`.

### Experimental multilingual probability ensemble

`scripts/evaluate_ensembles.py` compares the saved multilingual dev probabilities using exact ID alignment and five-fold threshold-only validation. The four-run probability mean reached 76.84 on full dev at threshold 0.46 and 76.42 ± 1.23 across fold evaluations, versus 75.10 and 74.52 ± 0.96 for XLM-R seed 43. These are exploratory dev results. See [reports/ensemble-analysis.md](reports/ensemble-analysis.md) and [configs/candidate-multilingual-ensemble.yaml](configs/candidate-multilingual-ensemble.yaml). The dev-test ensemble command is:

```powershell
.venv\Scripts\python.exe scripts\create_submission.py --config configs\candidate-multilingual-ensemble.yaml --split devtest
```

It is intended to write under `outputs/submissions/devtest-multilingual-mean-four/` and run the official scorer check before publishing the archive. The ensemble still needs a dev-test practice result before it can replace the current candidate.

### XLM-R 512-token context ablation

Issue #10 compares the selected XLM-R seed-43 model at 256 and 512 tokens. Both used two epochs and effective batch 32. The 512-token run achieved 75.62 full-dev Safety Score at threshold 0.20 and 75.20 +/- 1.47 in the same five-fold threshold-only protocol, versus 75.10 and 74.52 +/- 0.96 for 256 tokens. It improved four of five folds, but the gain is small, the threshold is on the sweep boundary, and fold variability is higher; treat it as a promising candidate rather than a proven improvement. Details and reproduction commands are in [reports/context-ablation.md](reports/context-ablation.md), and the inference config is [configs/candidate-xlm-roberta-512.yaml](configs/candidate-xlm-roberta-512.yaml). Its label-free dev-test archive passed the official format/coverage check; no dev-test labels were inspected.

### Multilingual seed stability

Issue #11 adds XLM-R seeds 44, 45, and 46 to the existing seed-42/43 models and compares all five XLM-R seeds, both mBERT seeds, same-family probability averages, and the existing four-model mean on identical dev rows and folds. The extra XLM-R runs show notable seed sensitivity: at a shared 0.50 threshold Safety Scores range from 67.22 to 75.30. The five-seed XLM-R probability mean reaches 75.84 +/- 0.88 in threshold-only fold evaluation, below 76.42 +/- 1.23 for the existing four-run mean. Keep the submitted system as the operational baseline; the four-run mean remains the strongest dev-only ensemble candidate and neither result by itself justifies a new submission. See [reports/multilingual-seed-stability.md](reports/multilingual-seed-stability.md) and reproduce the analysis with `scripts/evaluate_seed_stability.py`. New checkpoints and per-example probabilities stay local and Git-ignored.

### Dev error audit and train-only augmentation

Issue #12 audited false positives and false negatives for the seed-43 XLM-R candidate by Unicode script proxy and a limited English keyword intent proxy, exporting only aggregate counts. It then added 792 unchanged, labeled training examples by deterministic oversampling from the train-only Arabic, Hebrew, Tamil, and Korean Hangul script groups. Paired seeds 43, 44, and 46 were evaluated on the same dev rows, common threshold, and five-fold threshold-only protocol. The mean fold Safety Score rose 1.06 points, but only one paired seed improved; unsafe recall fell slightly on average, Tamil did not improve, and the result is not repeatable enough to adopt. Do not use this augmentation for the submitted candidate. See [reports/dev-error-and-augmentation.md](reports/dev-error-and-augmentation.md); audit, preparation, training override, and comparison scripts are under `scripts/`. All augmented prompts and provenance IDs remain in Git-ignored local outputs.

### RemBERT encoder screen

Issue #16 screened the pinned public RemBERT encoder on the exact five train OOF folds used by issue #14. RemBERT achieved **81.00 ± 1.05** OOF threshold-CV Safety Score and **80.90** on dev at its OOF-selected threshold (R_U 95.22, R_S 85.68), versus 76.59 ± 1.15 and 76.76 (93.52, 83.24) for the current four-model mean. The equal-weight five-model mean scored 80.52 ± 0.32 OOF and 80.64 on dev. RemBERT reduced high-disagreement dev errors from 822 to 641 and improved Safety Score across all ten target-script proxies. It is the leading candidate for the next submission build; the current packaged submission remains unchanged until a full-train checkpoint is saved and a label-free dev-test practice archive is validated. See [the screen report](reports/rembert-screen.md) and reproduce with `.venv\Scripts\python.exe scripts\evaluate_rembert_oof.py` using [the pinned config](configs/rembert-oof.json). The run took 80.52 minutes of measured model training and used at most 9.817 GiB of allocated GPU memory. OOF probabilities and aggregate-only outputs remain in ignored `outputs/rembert-oof/`.

### Train-only intent augmentation feasibility

Issue #17 stopped at a feasibility report because the workspace has no independent, qualified label-review process for generated or transformed prompts. Issue #13 supports investigating safe/unsafe intent distinctions but does not identify validated prompt-level patterns; issue #12's repeated-row augmentation was not consistent across three paired seeds. No synthetic examples were generated, no training was run, and no data or model settings changed. The report proposes a train-only source and independent double-review/adjudication gate for a future attempt: [reports/train-only-intent-augmentation-feasibility.md](reports/train-only-intent-augmentation-feasibility.md).

### Final candidate selection

Issue #18 selects RemBERT seed 43 at the OOF-maximizing threshold **0.43**. It reached 81.00 ± 1.05 Safety in five-fold threshold-CV (R_U 95.15, R_S 85.85) and 80.90 on the already completed dev confirmation (95.22, 85.68). The four-model baseline scored 76.59 ± 1.15 OOF and 76.76 on dev. The candidate, model revision, training parameters, threshold, and inference settings are pinned in [configs/candidate-rembert.yaml](configs/candidate-rembert.yaml); the comparison and controlled dev-test format-check results are in [reports/final-candidate-selection.md](reports/final-candidate-selection.md). `scripts/train_baseline.py --train-only` now supports saving the full-train checkpoint without loading dev. The train-only checkpoint was saved under Git-ignored `models/rembert-seed43-final/`; its label-free dev-test ZIP passed with 10,000 rows, zero missing IDs, and zero unknown IDs. Do not change the threshold based on leaderboard feedback.

## Competition submission tracking

The seed-43 XLM-R dev-test submission scored **76.88** (R_U 89.36, R_S 87.52). The user later reported a **77.66** practice score (R_U 93.08, R_S 84.58) after receiving the locally validated four-model mBERT/XLM-R ensemble archive; its dev-test ZIP and CSV hashes are recorded in [reports/submission-readiness.md](reports/submission-readiness.md). The final 30,000-row test file is scheduled for Jan 8, 2027, and labels are due Jan 24 at 11:59 PM AoE. Recheck the [official schedule](https://langcode2027.github.io/task2/) before the test phase because dates may change.

## Project layout

```text
LangCode_comp/
├── README.md                 # Task, rules, setup prerequisites, and workflow
├── .gitignore                # Excludes local data, models, environments, and outputs
├── requirements-baseline.txt # Pinned dependencies for the BERT-base reproduction
├── presentations/            # Visual task explainer deck
├── reports/                  # Tracked experiment and baseline reports
├── data/
│   ├── raw/                  # Official files kept locally; never commit
│   └── processed/            # Derived local data; never commit
├── configs/                  # Experiment and model configurations
├── notebooks/                # Exploration and reproducible experiments
├── src/langcode_task2/       # Split-aware dataset loading and validation
├── scripts/                  # Data validation and baseline training commands
├── models/                   # Local checkpoints; never commit
├── outputs/                  # Logs, metrics, and predictions; never commit
└── submissions/              # Locally generated CodaBench archives; never commit
```

Data checking, split-aware loaders, and the official BERT-base baseline are implemented. The starter kit and trained checkpoint remain local and Git-ignored. The baseline checkpoint is saved under `models/bert-base-baseline/`; run details and dev predictions are saved under `outputs/bert-base-baseline/`.

## Local setup status

The tracked repository contains task documentation, split-safe data utilities, the baseline training script, pinned baseline dependencies, the baseline report, and the explainer deck. The downloaded starter-kit data, trained checkpoint, dev predictions, and machine-readable run output remain local and ignored by Git. The baseline has been run on a GeForce RTX 5070 Ti with CUDA 13.2; a CUDA-capable GPU is recommended for practical training speed.

## Recommended GitHub issue sequence

This order is saved to make the dependencies visible:

1. **[x #3 Add dataset integrity checks and split-safe loading](https://github.com/tanwirzaman/LangCode_comp/issues/3)** — complete; provides safe data APIs and a validation command.
2. **[x #2 Reproduce the official BERT-base starter baseline](https://github.com/tanwirzaman/LangCode_comp/issues/2)** — complete; dev metrics are recorded in the baseline report.
3. **[x #6 Evaluate multilingual robustness and tune for Safety Score](https://github.com/tanwirzaman/LangCode_comp/issues/6)** — complete; variants, thresholds, seed runs, script slices, and selected candidate are documented.
4. **[x #1 Confirm the official CodaBench submission schema](https://github.com/tanwirzaman/LangCode_comp/issues/1)** — complete; the official starter archive, CSV fields, coverage check, and ID semantics are documented above.
5. **[x #7 Build deterministic inference and validated submission packaging](https://github.com/tanwirzaman/LangCode_comp/issues/7)** — complete; the local-only inference script preserves IDs/order, writes the official ZIP shape, and gates output on the official scorer check.
6. **[x #9 Screen multilingual probability ensembles with cross-validated thresholds](https://github.com/tanwirzaman/LangCode_comp/issues/9)** — four-model mean passed local format/coverage validation; user-reported practice score is 77.66 (R_U 93.08, R_S 84.58), above the earlier 76.88.
7. **[x #10 Test a 512-token XLM-R context ablation](https://github.com/tanwirzaman/LangCode_comp/issues/10)** — controlled comparison and dev-test format check complete; 512 tokens is promising but not yet shown to be a repeatable improvement.
8. **[x #11 Measure multilingual model seed stability and ensemble value](https://github.com/tanwirzaman/LangCode_comp/issues/11)** — five XLM-R and two mBERT seeds, same-family means, and the existing four-run ensemble compared on shared dev rows and folds; no new submission selected.
9. **[x #12 Audit dev errors and test compliant training-only augmentation](https://github.com/tanwirzaman/LangCode_comp/issues/12)** — aggregate-only error audit and paired train-only oversampling experiment complete; improvement was inconsistent, so augmentation was not selected.
10. **[x #13 Audit four-model ensemble errors and identify the safe-recall gap](https://github.com/tanwirzaman/LangCode_comp/issues/13)** — complete; labeled dev audit found safe false positives across script proxies, sharply worse metrics on the longest character-count slice, and errors concentrated where ensemble members disagree. See [the audit report](reports/ensemble-error-audit.md); only aggregate results are tracked.
11. **[x #14 Build retrained out-of-fold evaluation for model comparisons](https://github.com/tanwirzaman/LangCode_comp/issues/14)** — complete; five stratified folds retrained all four members, covering every train row once with OOF probabilities. The four-model mean remained strongest (76.59 ± 1.15 threshold-CV Safety; 76.76 dev confirmation at OOF threshold). See [the retrained OOF report](reports/retrained-oof-evaluation.md).
12. **[x #15 Test whether 512-token context improves the multilingual ensemble](https://github.com/tanwirzaman/LangCode_comp/issues/15)** — complete; five 512-token folds improved the >512-token slice but not overall Safety, and the 256/512 mean was 0.03 points below the 256 baseline in OOF threshold-CV. Retain the current baseline; see [the context OOF report](reports/context-512-oof.md).
13. **[#16 Screen an additional multilingual encoder against the current ensemble](https://github.com/tanwirzaman/LangCode_comp/issues/16)** — compare one distinct encoder on the same folds and only ensemble it if it adds reliable value.
14. **[#17 Evaluate carefully verified train-only intent augmentation](https://github.com/tanwirzaman/LangCode_comp/issues/17)** — investigate audit-driven training examples; stop if labels cannot be reliably reviewed.
15. **[#18 Select and calibrate a final candidate using out-of-fold predictions](https://github.com/tanwirzaman/LangCode_comp/issues/18)** — lock model and threshold using OOF evidence, then confirm once on dev.
16. **[#4 Practice on dev-test and prepare the final test submission](https://github.com/tanwirzaman/LangCode_comp/issues/4)** — record any controlled practice check after issue #18; final test phase remains pending. Progress is tracked in [reports/submission-readiness.md](reports/submission-readiness.md).
17. **[#5 Prepare the Shared Task 2 system description paper](https://github.com/tanwirzaman/LangCode_comp/issues/5)** — after test-phase participation and results.

## Official references

- [Task overview and schedule](https://langcode2027.github.io/task2/)
- [Data, starter notebook, scorer, and data-use terms](https://langcode2027.github.io/task2/data/)
- [Scoring definition and leaderboard](https://langcode2027.github.io/task2/leaderboard/)
- [CodaBench participation steps](https://langcode2027.github.io/task2/participate/)
- [System paper requirements](https://langcode2027.github.io/task2/paper/)
