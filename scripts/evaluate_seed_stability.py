"""Measure multilingual seed variability and probability-ensemble value.

Reads saved dev IDs, gold labels, and unsafe probabilities only. It never loads
or prints prompt text and does not access dev-test/test. Fold thresholds are
selected on the other four stratified folds (seed 17) using the shared 0.20 to
0.80 grid.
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


def summarize(values: np.ndarray, prefix: str) -> dict[str, str]:
    return {
        f"{prefix}_mean": f"{np.mean(values):.4f}",
        f"{prefix}_std": f"{np.std(values):.4f}",
        f"{prefix}_min": f"{np.min(values):.4f}",
        f"{prefix}_max": f"{np.max(values):.4f}",
        f"{prefix}_range": f"{np.max(values) - np.min(values):.4f}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "seed-stability")
    args = parser.parse_args()

    run_paths: dict[str, Path] = {
        **{
            f"xlmr_seed{seed}": Path(
                f"xlm-roberta-base-256{'-seed' + str(seed) if seed != 42 else ''}/dev_probabilities.csv"
            )
            for seed in (42, 43, 44, 45, 46)
        },
        "mbert_seed42": Path("mbert-cased-256/dev_probabilities.csv"),
        "mbert_seed43": Path("mbert-cased-256-seed43/dev_probabilities.csv"),
    }
    run_data = {name: read_probabilities(args.probability_dir / path) for name, path in run_paths.items()}
    reference_name = "xlmr_seed43"
    ids = list(run_data[reference_name])
    id_set = set(ids)
    labels_by_id = {prompt_id: run_data[reference_name][prompt_id][0] for prompt_id in ids}
    for name, records in run_data.items():
        if set(records) != id_set:
            raise ValueError(f"{name}: dev IDs do not match {reference_name}")
        if any(records[prompt_id][0] != labels_by_id[prompt_id] for prompt_id in ids):
            raise ValueError(f"{name}: dev labels do not match {reference_name}")

    labels = np.asarray([labels_by_id[prompt_id] for prompt_id in ids])
    run_probabilities = {
        name: np.asarray([run_data[name][prompt_id][1] for prompt_id in ids])
        for name in run_paths
    }
    candidate_members = {
        **{name: (name,) for name in run_paths},
        "xlmr_mean_5_seeds": tuple(f"xlmr_seed{seed}" for seed in (42, 43, 44, 45, 46)),
        "mbert_mean_2_seeds": ("mbert_seed42", "mbert_seed43"),
        "existing_four_run_mean": ("xlmr_seed42", "xlmr_seed43", "mbert_seed42", "mbert_seed43"),
    }
    thresholds = np.round(np.arange(20, 81, dtype=float) / 100.0, 2)
    all_indices = np.arange(len(ids), dtype=int)
    folds = make_stratified_folds(labels, count=5, seed=17)
    common_threshold = 0.50
    summaries: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []

    for candidate, members in candidate_members.items():
        probabilities = np.mean([run_probabilities[member] for member in members], axis=0)
        fixed_metrics = score(labels, probabilities, all_indices, common_threshold)
        tuned_threshold, tuned_metrics = best_threshold(labels, probabilities, all_indices, thresholds)
        fold_metrics: list[tuple[float, float, float]] = []
        fold_threshold_list: list[float] = []
        for fold_number, held_out in enumerate(folds, start=1):
            fit = np.setdiff1d(all_indices, held_out, assume_unique=True)
            fold_threshold, _ = best_threshold(labels, probabilities, fit, thresholds)
            metrics = score(labels, probabilities, held_out, fold_threshold)
            fold_threshold_list.append(fold_threshold)
            fold_metrics.append(metrics)
            fold_rows.append({
                "candidate": candidate,
                "members": "+".join(members),
                "fold": fold_number,
                "selected_threshold": f"{fold_threshold:.2f}",
                "safety_score": f"{metrics[0]:.4f}",
                "unsafe_recall": f"{metrics[1]:.4f}",
                "safe_recall": f"{metrics[2]:.4f}",
            })
        fold_array = np.asarray(fold_metrics)
        row: dict[str, object] = {
            "candidate": candidate,
            "members": "+".join(members),
            "dev_rows": len(ids),
            "common_threshold": f"{common_threshold:.2f}",
            "common_safety_score": f"{fixed_metrics[0]:.4f}",
            "common_unsafe_recall": f"{fixed_metrics[1]:.4f}",
            "common_safe_recall": f"{fixed_metrics[2]:.4f}",
            "full_dev_threshold": f"{tuned_threshold:.2f}",
            "full_dev_safety_score": f"{tuned_metrics[0]:.4f}",
            "full_dev_unsafe_recall": f"{tuned_metrics[1]:.4f}",
            "full_dev_safe_recall": f"{tuned_metrics[2]:.4f}",
            "fold_thresholds": ";".join(f"{value:.2f}" for value in fold_threshold_list),
        }
        for column, index in (("cv_safety", 0), ("cv_unsafe_recall", 1), ("cv_safe_recall", 2)):
            row.update(summarize(fold_array[:, index], column))
        summaries.append(row)

    # Seed-to-seed descriptive variability at one shared operating threshold.
    seed_rows: list[dict[str, object]] = []
    for family, members in (
        ("xlmr_256", tuple(f"xlmr_seed{seed}" for seed in (42, 43, 44, 45, 46))),
        ("mbert_256", ("mbert_seed42", "mbert_seed43")),
    ):
        for seed_name in members:
            metrics = score(labels, run_probabilities[seed_name], all_indices, common_threshold)
            seed_rows.append({
                "family": family,
                "run": seed_name,
                "threshold": f"{common_threshold:.2f}",
                "safety_score": f"{metrics[0]:.4f}",
                "unsafe_recall": f"{metrics[1]:.4f}",
                "safe_recall": f"{metrics[2]:.4f}",
            })
    for family in ("xlmr_256", "mbert_256"):
        selected_rows = [row for row in seed_rows if row["family"] == family]
        for metric in ("safety_score", "unsafe_recall", "safe_recall"):
            values = np.asarray([float(row[metric]) for row in selected_rows])
            aggregate: dict[str, object] = {"family": family, "run": "seed_variability", "threshold": f"{common_threshold:.2f}", "metric": metric}
            aggregate.update(summarize(values, "value"))
            seed_rows.append(aggregate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "candidate_summary.csv", summaries, list(summaries[0]))
    write_csv(args.output_dir / "fold_results.csv", fold_rows, list(fold_rows[0]))
    seed_columns = list(dict.fromkeys(key for row in seed_rows for key in row))
    write_csv(args.output_dir / "seed_results.csv", seed_rows, seed_columns)
    metadata = {
        "method": "shared dev threshold and threshold-only stratified cross-validation",
        "dev_rows": len(ids),
        "common_threshold": common_threshold,
        "threshold_grid": {"minimum": 0.20, "maximum": 0.80, "step": 0.01},
        "folds": 5,
        "fold_seed": 17,
        "threshold_selection": "maximize Safety Score on other folds; ties select the lowest threshold",
        "training_runs": {name: str(path) for name, path in run_paths.items()},
        "prompt_text_read_or_written": False,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Aligned {len(ids)} dev IDs across {len(run_data)} runs; labels agree; prompts were not read or printed.")
    for row in summaries:
        print(
            f"{row['candidate']}: common .50={row['common_safety_score']}/{row['common_unsafe_recall']}/{row['common_safe_recall']}; "
            f"tuned={row['full_dev_threshold']}:{row['full_dev_safety_score']}; "
            f"fold Safety={row['cv_safety_mean']} +/- {row['cv_safety_std']}"
        )
    print(f"Candidates: {args.output_dir / 'candidate_summary.csv'}")
    print(f"Seeds: {args.output_dir / 'seed_results.csv'}")
    print(f"Folds: {args.output_dir / 'fold_results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
