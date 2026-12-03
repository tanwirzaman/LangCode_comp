"""Compare original and train-only augmented XLM-R seeds on identical dev.

Reads only dev labels/prompts for coarse script proxies and saved dev
probabilities for the baseline and augmented models. It never reads dev-test
or test and writes aggregate metrics only; no prompt text or IDs are exported.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_experiments import read_probability_file, script_group  # noqa: E402
from evaluate_ensembles import best_threshold, make_stratified_folds, score, write_csv  # noqa: E402

RUNS = {
    **{
        ("baseline", seed): Path(f"xlm-roberta-base-256{'-seed' + str(seed) if seed != 42 else ''}/dev_probabilities.csv")
        for seed in (43, 44, 46)
    },
    **{
        ("augmented", seed): Path(f"xlm-roberta-base-256-script-oversample-seed{seed}/dev_probabilities.csv")
        for seed in (43, 44, 46)
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--probability-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "augmentation-evaluation")
    parser.add_argument("--common-threshold", type=float, default=0.52)
    args = parser.parse_args()

    dev = pd.read_csv(args.data_dir / "dev.csv", dtype=str, keep_default_na=False)
    ids = dev["id"].tolist()
    labels_by_id = dict(zip(dev["id"], dev["label"], strict=True))
    labels = np.asarray([labels_by_id[prompt_id] for prompt_id in ids])
    script_by_id = {row.id: script_group(row.prompt) for row in dev.itertuples(index=False)}
    probabilities: dict[tuple[str, int], np.ndarray] = {}
    for key, relative_path in RUNS.items():
        frame = read_probability_file(args.probability_dir / relative_path, labels_by_id)
        if set(frame.index) != set(ids):
            raise ValueError(f"{key}: probability IDs differ from dev")
        probabilities[key] = np.asarray([float(frame.at[prompt_id, "p_unsafe"]) for prompt_id in ids])

    thresholds = np.round(np.arange(20, 81, dtype=float) / 100.0, 2)
    all_indices = np.arange(len(ids), dtype=int)
    folds = make_stratified_folds(labels, count=5, seed=17)
    summary_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    script_rows: list[dict[str, object]] = []
    cv_cache: dict[tuple[str, int], list[tuple[float, float, float]]] = {}

    for (variant, seed), probs in probabilities.items():
        fixed = score(labels, probs, all_indices, args.common_threshold)
        tuned_threshold, tuned = best_threshold(labels, probs, all_indices, thresholds)
        heldout_metrics: list[tuple[float, float, float]] = []
        fold_thresholds: list[float] = []
        fold_prediction: dict[int, str] = {}
        for fold_number, heldout in enumerate(folds, start=1):
            fit = np.setdiff1d(all_indices, heldout, assume_unique=True)
            selected, _ = best_threshold(labels, probs, fit, thresholds)
            metrics = score(labels, probs, heldout, selected)
            heldout_metrics.append(metrics)
            fold_thresholds.append(selected)
            for idx in heldout:
                fold_prediction[int(idx)] = "U" if probs[idx] >= selected else "S"
            fold_rows.append({
                "variant": variant,
                "seed": seed,
                "fold": fold_number,
                "selected_threshold": f"{selected:.2f}",
                "safety_score": f"{metrics[0]:.4f}",
                "unsafe_recall": f"{metrics[1]:.4f}",
                "safe_recall": f"{metrics[2]:.4f}",
            })
        cv_cache[(variant, seed)] = heldout_metrics
        array = np.asarray(heldout_metrics)
        mean, std = np.mean(array, axis=0), np.std(array, axis=0)
        summary_rows.append({
            "variant": variant,
            "seed": seed,
            "dev_rows": len(ids),
            "common_threshold": f"{args.common_threshold:.2f}",
            "common_safety_score": f"{fixed[0]:.4f}",
            "common_unsafe_recall": f"{fixed[1]:.4f}",
            "common_safe_recall": f"{fixed[2]:.4f}",
            "full_dev_threshold": f"{tuned_threshold:.2f}",
            "full_dev_safety_score": f"{tuned[0]:.4f}",
            "full_dev_unsafe_recall": f"{tuned[1]:.4f}",
            "full_dev_safe_recall": f"{tuned[2]:.4f}",
            "cv_safety_mean": f"{mean[0]:.4f}",
            "cv_safety_std": f"{std[0]:.4f}",
            "cv_unsafe_recall_mean": f"{mean[1]:.4f}",
            "cv_safe_recall_mean": f"{mean[2]:.4f}",
            "fold_thresholds": ";".join(f"{value:.2f}" for value in fold_thresholds),
        })

        for group in sorted(set(script_by_id.values())):
            group_indices = np.asarray([idx for idx, prompt_id in enumerate(ids) if script_by_id[prompt_id] == group], dtype=int)
            fp = sum(labels[idx] == "S" and probs[idx] >= args.common_threshold for idx in group_indices)
            fn = sum(labels[idx] == "U" and probs[idx] < args.common_threshold for idx in group_indices)
            safe_count = int(np.count_nonzero(labels[group_indices] == "S"))
            unsafe_count = int(np.count_nonzero(labels[group_indices] == "U"))
            safe_recall = (safe_count - fp) / safe_count if safe_count else 0.0
            unsafe_recall = (unsafe_count - fn) / unsafe_count if unsafe_count else 0.0
            group_score = max(0.0, unsafe_recall + safe_recall - 1.0) * 100.0
            script_rows.append({
                "variant": variant,
                "seed": seed,
                "script_proxy": group,
                "n": len(group_indices),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "safety_score": f"{group_score:.4f}",
                "unsafe_recall": f"{unsafe_recall * 100:.4f}",
                "safe_recall": f"{safe_recall * 100:.4f}",
            })

    paired_rows: list[dict[str, object]] = []
    for seed in (43, 44, 46):
        baseline = np.asarray(cv_cache[("baseline", seed)])
        augmented = np.asarray(cv_cache[("augmented", seed)])
        for fold_number in range(5):
            delta = augmented[fold_number] - baseline[fold_number]
            paired_rows.append({
                "seed": seed,
                "fold": fold_number + 1,
                "delta_safety_score": f"{delta[0]:.4f}",
                "delta_unsafe_recall": f"{delta[1]:.4f}",
                "delta_safe_recall": f"{delta[2]:.4f}",
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary.csv", summary_rows, list(summary_rows[0]))
    write_csv(args.output_dir / "fold_results.csv", fold_rows, list(fold_rows[0]))
    write_csv(args.output_dir / "paired_fold_deltas.csv", paired_rows, list(paired_rows[0]))
    write_csv(args.output_dir / "script_slices_common_threshold.csv", script_rows, list(script_rows[0]))
    metadata = {
        "method": "paired baseline versus train-only oversampling; dev-only threshold selection/evaluation",
        "dev_rows": len(ids),
        "seeds": [43, 44, 46],
        "common_threshold": args.common_threshold,
        "threshold_grid": {"minimum": 0.20, "maximum": 0.80, "step": 0.01},
        "folds": 5,
        "fold_seed": 17,
        "prompt_text_written": False,
        "dev_examples_used_for_training": False,
        "probability_files": {f"{variant}_seed{seed}": str(path) for (variant, seed), path in RUNS.items()},
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Compared four runs over {len(ids)} aligned dev rows; prompt text was not printed or written.")
    for row in summary_rows:
        print(
            f"{row['variant']} seed {row['seed']}: common={row['common_safety_score']}/{row['common_unsafe_recall']}/{row['common_safe_recall']}; "
            f"tuned={row['full_dev_threshold']}:{row['full_dev_safety_score']}/{row['full_dev_unsafe_recall']}/{row['full_dev_safe_recall']}; "
            f"fold={row['cv_safety_mean']} +/- {row['cv_safety_std']}"
        )
    print(f"Paired fold deltas: {args.output_dir / 'paired_fold_deltas.csv'}")
    print(f"Script slices at common threshold: {args.output_dir / 'script_slices_common_threshold.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
