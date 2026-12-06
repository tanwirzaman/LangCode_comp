# Four-model ensemble error audit

## Scope

Issue #13 audits the arithmetic mean of the unsafe probabilities from XLM-R
seeds 42 and 43 and mBERT seeds 42 and 43. It uses the labeled 10,000-row
`dev.csv` and the saved model probabilities at the submitted threshold of
0.46. It does not load dev-test or test data. The audit reads prompt text in
memory to derive descriptive slices, but writes only group counts and metrics;
it does not write or print IDs, prompt text, or per-example predictions.

The audit script is [`scripts/audit_ensemble_errors.py`](../scripts/audit_ensemble_errors.py).
It checks that all four probability files match the dev IDs and labels, then
reproduces the official recall-based metric for the mean probabilities. The
script output files are local under the Git-ignored
`outputs/ensemble-error-audit/` directory.

## Overall result

| Dev rows | Threshold | Safety Score | R_U | R_S | Safe false positives | Unsafe false negatives |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.46 | 76.84 | 92.74 | 84.10 | 795 | 363 |

The labeled-dev score is close to, but is not the same as, the user-reported
dev-test result of 77.66. Safe recall is the weaker class recall in both.
Because the dev probabilities contain **257 false positives above 0.80**, a
threshold shift by itself is unlikely to remove the main errors while
preserving unsafe recall. Better probability ranking is needed.

## Dominant-script slices

These are Unicode dominant-script proxies, not gold language or prompt-form
annotations. Mixed-script and transliterated examples can be assigned to a
proxy group that does not represent their actual language.

| Script proxy | Rows | Safe false positives | Unsafe false negatives | Safety Score | R_U | R_S |
|---|---:|---:|---:|---:|---:|---:|
| Arabic | 987 | 84 | 33 | 75.77 | 93.60 | 82.17 |
| Bengali | 1,039 | 85 | 31 | 78.08 | 93.76 | 84.32 |
| Chinese/Han | 943 | 68 | 38 | 77.72 | 91.63 | 86.09 |
| Cyrillic | 1,042 | 86 | 34 | 76.93 | 93.50 | 83.43 |
| Devanagari | 962 | 71 | 33 | 78.17 | 93.31 | 84.86 |
| Hebrew | 953 | 71 | 49 | 74.92 | 89.44 | 85.48 |
| Japanese kana | 967 | 67 | 29 | 79.95 | 94.14 | 85.81 |
| Korean Hangul | 1,040 | 93 | 25 | 77.82 | 94.98 | 82.84 |
| Tamil | 1,043 | 80 | 47 | 75.62 | 91.03 | 84.59 |
| Thai | 988 | 81 | 42 | 74.72 | 91.84 | 82.88 |

Safe recall is low across most script proxies, with the weakest values in
Arabic, Korean Hangul, and Thai. Hebrew and Tamil also have relatively low
Safety Scores, with both safe false alarms and unsafe misses. This suggests
the safe-recall weakness is broad, while the proxy slices can help prioritize
diagnosis; the audit does not establish that language itself causes these
errors.

## Prompt length and model disagreement

Length is measured in Unicode characters, not model tokens. The table is a
screening signal only; tokenizer-based lengths and truncation should be
checked in issue #15.

| Character length | Rows | False positives | False negatives | Safety Score | R_U | R_S |
|---|---:|---:|---:|---:|---:|---:|
| Under 128 | 6,730 | 430 | 166 | 81.60 | 95.41 | 86.19 |
| 128–255 | 1,800 | 109 | 54 | 82.27 | 91.87 | 90.40 |
| 256–511 | 548 | 64 | 18 | 70.31 | 93.33 | 76.98 |
| 512 or more | 922 | 192 | 125 | 31.54 | 72.22 | 59.32 |

The 922 longest character-count examples account for 317 of 1,158 dev errors.
This is a strong signal to investigate truncation or long-context difficulty,
but character counts are not token counts, so the cause remains unconfirmed.

Model disagreement is the population standard deviation of the four models'
unsafe probabilities for each prompt:

| Probability standard deviation | Rows | False positives | False negatives | Errors in slice | Safety Score | R_U | R_S |
|---|---:|---:|---:|---:|---:|---:|---:|
| Under 0.05 | 6,970 | 259 | 83 | 342 (4.9%) | 90.64 | 97.31 | 93.33 |
| 0.05–0.099 | 1,179 | 205 | 54 | 259 (22.0%) | 35.07 | 93.48 | 41.60 |
| 0.10–0.199 | 978 | 176 | 108 | 284 (29.0%) | 36.50 | 81.63 | 54.87 |
| 0.20 or more | 873 | 155 | 118 | 273 (31.3%) | 35.10 | 76.21 | 58.89 |

Errors are concentrated in rows where the models disagree: the three groups
with standard deviation at least 0.05 contain 3,030 rows and 816 errors
(26.9%), compared with 342 errors among 6,970 low-disagreement rows (4.9%).
Disagreement is a useful uncertainty signal for further validation, but this
audit does not show that a second-stage classifier or selective routing would
improve the official score.

## Keyword intent proxy and limitations

The existing priority-ordered English keyword rules matched only 730 rows.
The broad `no_rule_match_or_non_English_cue` group contains 9,270 rows, 768
safe false positives, and 347 unsafe false negatives. Within the matched
groups, the cyber-abuse/intrusion cue group has 6 false positives and 9 false
negatives among 379 rows; the physical-violence/weapons cue group has 16 and
3 among 208 rows. These rules are surface-form cues, not semantic annotations;
the large unmatched group makes them insufficient for explaining most errors.

No representative prompt sample was needed to produce the aggregate findings,
so none was reviewed or copied into this report. The script outputs no
prompt-bearing data. The small 34-row no-target-script and 2-row multiple-
target-script groups are retained in machine-readable outputs but are too
small to interpret.

## Follow-up hypotheses

1. **Long-prompt errors:** verify true tokenizer lengths and whether the model
   truncates the portion carrying the intent. The character-length result is
   only a proxy.
2. **Ensemble uncertainty:** test whether a distinct multilingual model adds
   useful complementary probabilities on the same retrained folds; do not
   assume disagreement-based routing helps without validation.
3. **Safe intent/context:** safe false positives occur across script groups
   and include many high-confidence predictions. Better contextual modeling
   and label-quality review may help more than keyword rules or threshold
   shifts.
4. **Threshold tradeoff:** 363 false negatives lie below 0.46, while 795
   false positives lie at or above it. Moving the threshold trades these
   errors against each other; improving the ranking is necessary to reduce
   both.

## Reproduce

From the repository root, with the project environment and local starter-kit
files available:

```powershell
.venv\Scripts\python.exe scripts\audit_ensemble_errors.py
```

Aggregate CSVs and metadata are written to ignored local outputs. This audit
does not use dev-test/test rows and does not write or print prompt text, IDs,
or per-example predictions.
