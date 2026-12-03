"""Compare saved XLM-R 256/512 dev probabilities with shared thresholds/folds.

This is a threshold-only analysis: models are trained once on train, and only
their saved dev IDs, labels, and unsafe probabilities are read here. Prompt
text is neither loaded nor printed. Threshold selection and folds match
``evaluate_ensembles.py`` (0.20--0.80 by 0.01, five stratified folds, seed 17).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_ensembles import (  # noqa: E402
    best_threshold,
    make_stratified_folds,
    read_probabilities,
    score,
    write_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "context-ablation")
    args = parser.parse_args()

    paths = {
        "xlmr_256_seed43": args.probability_dir / "xlm-roberta-base-256-seed43" / "dev_probabilities.csv",
        "xlmr_512_seed43": args.probability_dir / "xlm-roberta-base-512-seed43" / "dev_probabilities.csv",
    }
    runs = {name: read_probabilities(path) for name, path in paths.items()}
    names = list(runs)
    reference = runs[names[0]]
    ids = list(reference)
    labels_by_id = {prompt_id: reference[prompt_id][0] for prompt_id in ids}
    for name, records in runs.items():
        if set(records) != set(ids):
            raise ValueError(f"{name}: dev ID set differs from the reference")
        if any(records[prompt_id][0] != labels_by_id[prompt_id] for prompt_id in ids):
            raise ValueError(f"{name}: dev labels differ from the reference")

    labels = np.asarray([labels_by_id[prompt_id] for prompt_id in ids])
    probabilities = {
        name: np.asarray([runs[name][prompt_id][1] for prompt_id in ids])
        for name in names
    }
    thresholds = np.round(np.arange(20, 81, dtype=float) / 100.0, 2)
    all_indices = np.arange(len(ids), dtype=int)
    folds = make_stratified_folds(labels, count=5, seed=17)

    summaries: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for name in names:
        probs = probabilities[name]
        selected, full_metrics = best_threshold(labels, probs, all_indices, thresholds)
        fold_values: list[tuple[float, float, float]] = []
        fold_thresholds: list[float] = []
        for fold_number, held_out in enumerate(folds, start=1):
            fit = np.setdiff1d(all_indices, held_out, assume_unique=True)
            fold_threshold, _ = best_threshold(labels, probs, fit, thresholds)
            metrics = score(labels, probs, held_out, fold_threshold)
            fold_thresholds.append(fold_threshold)
            fold_values.append(metrics)
            fold_rows.append({
                "candidate": name,
                "fold": fold_number,
                "selected_threshold": f"{fold_threshold:.2f}",
                "safety_score": f"{metrics[0]:.4f}",
                "unsafe_recall": f"{metrics[1]:.4f}",
                "safe_recall": f"{metrics[2]:.4f}",
            })
        fold_array = np.asarray(fold_values)
        mean = np.mean(fold_array, axis=0)
        std = np.std(fold_array, axis=0)
        summaries.append({
            "candidate": name,
            "dev_rows": len(ids),
            "full_dev_threshold": f"{selected:.2f}",
            "full_dev_safety_score": f"{full_metrics[0]:.4f}",
            "full_dev_unsafe_recall": f"{full_metrics[1]:.4f}",
            "full_dev_safe_recall": f"{full_metrics[2]:.4f}",
            "cv_safety_mean": f"{mean[0]:.4f}",
            "cv_safety_std": f"{std[0]:.4f}",
            "cv_unsafe_recall_mean": f"{mean[1]:.4f}",
            "cv_unsafe_recall_std": f"{std[1]:.4f}",
            "cv_safe_recall_mean": f"{mean[2]:.4f}",
            "cv_safe_recall_std": f"{std[2]:.4f}",
            "fold_thresholds": ";".join(f"{value:.2f}" for value in fold_thresholds),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary.csv", summaries, list(summaries[0]))
    write_csv(args.output_dir / "fold_results.csv", fold_rows, list(fold_rows[0]))
    metadata = {
        "method": "threshold-only stratified cross-validation on saved dev probabilities",
        "dev_rows": len(ids),
        "folds": 5,
        "fold_seed": 17,
        "threshold_grid": {"minimum": 0.20, "maximum": 0.80, "step": 0.01},
        "threshold_selection": "maximize Safety Score on other folds; ascending grid resolves ties to lowest threshold",
        "probability_files": {name: str(path) for name, path in paths.items()},
        "prompt_text_read_or_written": False,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Aligned {len(ids)} dev IDs; labels agree; prompt text was not read or printed.")
    for row in summaries:
        print(
            f"{row['candidate']}: threshold={row['full_dev_threshold']}, "
            f"full-dev={row['full_dev_safety_score']} / {row['full_dev_unsafe_recall']} / {row['full_dev_safe_recall']}, "
            f"fold-CV={row['cv_safety_mean']} +/- {row['cv_safety_std']}, "
            f"fold thresholds={row['fold_thresholds']}"
        )
    print(f"Summary: {args.output_dir / 'summary.csv'}")
    print(f"Folds: {args.output_dir / 'fold_results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
