# Train-only intent augmentation feasibility (issue #17)

## Decision

**Do not add generated or transformed prompts to training yet.** The repository
does not have an independent, qualified review process for new labels, and
the issue explicitly requires a reliable label-quality review before any such
examples enter training. I therefore stopped at this feasibility report
instead of creating uncertain labels or running an augmented-model comparison.

No prompts were generated or transformed for this issue. No synthetic CSV,
source IDs, or prompt text was written to the repository or tracked outputs.
The released `train.csv` remains the only permitted source for a future
augmentation set; dev, dev-test, test, and MALICE source prompts were not used
to create examples. No training or model-selection run was performed for this
issue.

## Evidence from completed audits

Issue #13 found safe false alarms across all target-script proxies and a
larger error rate on the current ensemble's disagreement subset. The audit's
English keyword taxonomy matched only 730 of 10,000 dev examples; most examples
were not assigned a specific intent cue. It did not manually annotate prompt
intent or identify a validated set of repeated semantic patterns. These
findings support investigating safe/unsafe intent distinctions, but they do
not specify exact prompts that can be safely paraphrased or relabeled.

Issue #12 already tested deterministic oversampling of correctly labeled
training rows from Arabic, Hebrew, Tamil, and Korean Hangul script proxies.
Across paired seeds 43, 44, and 46, only one seed improved; mean fold Safety
Score increased by 1.06 points while mean unsafe recall declined slightly.
That experiment added no new language or intent labels and was not consistent
enough to adopt. Repeating it would not meet issue #17's higher-quality
augmentation requirement.

The current evidence therefore does not justify generating examples for a
specific script or intent category. The script groups are Unicode proxies,
and the existing keyword rules are not semantic annotations.

## Feasible protocol if qualified review is arranged

1. Select source rows from `data/raw/train.csv` only. Use the audit to define a
   narrow, pre-registered safe/unsafe distinction; do not copy dev rows or use
   dev errors as augmentation examples.
2. Have two independent reviewers who are fluent in the source language or
   code-mix and trained on the task's safe/unsafe policy label each candidate
   without seeing its source label. Review whether the rewrite preserves the
   original intent; if it changes intent, assign a new label only after
   adjudication by a third reviewer. Exclude unresolved or policy-ambiguous
   items.
3. Keep a local-only provenance ledger linking each accepted rewrite to its
   train source ID, transformation, source label, both blinded judgments,
   adjudication (if any), and final label. Do not put prompt text or IDs in
   tracked files or reports.
4. Freeze the accepted set before model fitting. Compare baseline and
   augmented models on the same issue #14 train-only folds and paired seeds,
   with all other training settings held constant. Report paired fold Safety
   Score, R_U, R_S, seed/fold variation, runtime, and script-proxy effects.
5. Adopt only if the balanced score improvement repeats across seeds and
   folds without a systematic regression in either class recall. Keep
   dev-test/test out of generation, label review, training, and model
   selection.

## Review gate and status

No independent language-qualified reviewers or completed review artifacts
were available in the project workspace. Model-generated self-review would
not be an independent quality check, so it is not treated as a substitute.
The review gate is therefore **not met**; no augmentation candidates were
approved, no paired training metrics are applicable, and the current model and
submission remain unchanged. This is the stop condition explicitly allowed by
issue #17. Reopen the experiment only after arranging the independent review
described above.

## References

- [`reports/ensemble-error-audit.md`](ensemble-error-audit.md) — issue #13
  aggregate dev error findings; no prompt samples were retained.
- [`reports/dev-error-and-augmentation.md`](dev-error-and-augmentation.md) —
  issue #12 train-only oversampling and paired-seed results.
- [`reports/retrained-oof-evaluation.md`](retrained-oof-evaluation.md) —
  issue #14 fold protocol used for future matched comparisons.
