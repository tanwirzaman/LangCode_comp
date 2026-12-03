"""Compare soft-voting candidates using saved development probabilities only.

The evaluator aligns each model by ID, verifies gold labels agree, sweeps the
official Safety Score over thresholds, and reports a stratified threshold-only
cross-validation estimate. It never reads or prints prompt text.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = {
    "xlmr_seed42": Path("xlm-roberta-base-256/dev_probabilities.csv"),
    "xlmr_seed43": Path("xlm-roberta-base-256-seed43/dev_probabilities.csv"),
    "mbert_seed42": Path("mbert-cased-256/dev_probabilities.csv"),
    "mbert_seed43": Path("mbert-cased-256-seed43/dev_probabilities.csv"),
}
CANDIDATES = {
    "xlmr_seed43": ("xlmr_seed43",),
    "xlmr43_plus_mbert42": ("xlmr_seed43", "mbert_seed42"),
    "mean_four_multilingual": ("xlmr_seed42", "xlmr_seed43", "mbert_seed42", "mbert_seed43"),
}


def read_probabilities(path: Path) -> dict[str, tuple[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing dev probability file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "label", "p_unsafe"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain columns id,label,p_unsafe")
        result: dict[str, tuple[str, float]] = {}
        for row_number, row in enumerate(reader, start=2):
            prompt_id = row["id"]
            label = row["label"]
            try:
                probability = float(row["p_unsafe"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_number}: invalid unsafe probability") from exc
            if not prompt_id or label not in ("S", "U") or not 0.0 <= probability <= 1.0:
                raise ValueError(f"{path}:{row_number}: invalid ID, label, or probability")
            if prompt_id in result:
                raise ValueError(f"{path}:{row_number}: duplicate ID")
            result[prompt_id] = (label, probability)
    if not result:
        raise ValueError(f"No probability rows found in {path}")
    return result


def score(labels: np.ndarray, probabilities: np.ndarray, indices: np.ndarray, threshold: float) -> tuple[float, float, float]:
    gold = labels[indices]
    predicted_unsafe = probabilities[indices] >= threshold
    unsafe = gold == "U"
    safe = ~unsafe
    recall_unsafe = float(np.count_nonzero(predicted_unsafe & unsafe) / np.count_nonzero(unsafe))
    recall_safe = float(np.count_nonzero(~predicted_unsafe & safe) / np.count_nonzero(safe))
    safety = max(0.0, recall_unsafe + recall_safe - 1.0)
    return 100.0 * safety, 100.0 * recall_unsafe, 100.0 * recall_safe


def best_threshold(labels: np.ndarray, probabilities: np.ndarray, indices: np.ndarray, thresholds: np.ndarray) -> tuple[float, tuple[float, float, float]]:
    values = [score(labels, probabilities, indices, float(threshold)) for threshold in thresholds]
    best_idx = int(np.argmax([value[0] for value in values]))  # ascending grid makes tie-breaking deterministic
    return float(thresholds[best_idx]), values[best_idx]


def make_stratified_folds(labels: np.ndarray, count: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in range(count)]
    for label in ("S", "U"):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        for fold_idx, indices_part in enumerate(np.array_split(indices, count)):
            buckets[fold_idx].extend(int(index) for index in indices_part)
    return [np.asarray(sorted(bucket), dtype=int) for bucket in buckets]


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "ensemble-analysis")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-seed", type=int, default=17)
    parser.add_argument("--threshold-min", type=float, default=0.20)
    parser.add_argument("--threshold-max", type=float, default=0.80)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    args = parser.parse_args()
    if args.folds < 2 or args.threshold_step <= 0 or args.threshold_min >= args.threshold_max:
        parser.error("fold count and threshold range must be valid")

    run_data = {
        name: read_probabilities(args.probability_dir / relative_path)
        for name, relative_path in DEFAULT_RUNS.items()
    }
    first = run_data["xlmr_seed43"]
    ids = list(first)
    id_set = set(ids)
    labels_by_id = {prompt_id: values[0] for prompt_id, values in first.items()}
    for name, records in run_data.items():
        if set(records) != id_set:
            missing = len(id_set - set(records))
            extra = len(set(records) - id_set)
            raise ValueError(f"{name}: ID mismatch ({missing} missing, {extra} extra)")
        disagreements = sum(records[prompt_id][0] != labels_by_id[prompt_id] for prompt_id in ids)
        if disagreements:
            raise ValueError(f"{name}: {disagreements} labels disagree with the reference run")

    labels = np.asarray([labels_by_id[prompt_id] for prompt_id in ids])
    thresholds = np.round(
        np.arange(
            round(args.threshold_min / args.threshold_step),
            round(args.threshold_max / args.threshold_step) + 1,
        )
        * args.threshold_step,
        8,
    )
    all_indices = np.arange(len(ids), dtype=int)
    folds = make_stratified_folds(labels, args.folds, args.fold_seed)
    fold_results: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for candidate, members in CANDIDATES.items():
        probabilities = np.mean(
            [[run_data[member][prompt_id][1] for prompt_id in ids] for member in members],
            axis=0,
        )
        full_threshold, full_metrics = best_threshold(labels, probabilities, all_indices, thresholds)
        fold_metrics = []
        for fold_idx, held_out in enumerate(folds, start=1):
            fit = np.setdiff1d(all_indices, held_out, assume_unique=True)
            fold_threshold, _ = best_threshold(labels, probabilities, fit, thresholds)
            metrics = score(labels, probabilities, held_out, fold_threshold)
            fold_metrics.append(metrics)
            fold_results.append({
                "candidate": candidate,
                "fold": fold_idx,
                "fold_threshold": f"{fold_threshold:.2f}",
                "safety_score": f"{metrics[0]:.4f}",
                "unsafe_recall": f"{metrics[1]:.4f}",
                "safe_recall": f"{metrics[2]:.4f}",
            })
        fold_array = np.asarray(fold_metrics)
        mean_metrics = np.mean(fold_array, axis=0)
        std_metrics = np.std(fold_array, axis=0, ddof=0)
        summaries.append({
            "candidate": candidate,
            "members": "+".join(members),
            "dev_rows": len(ids),
            "full_dev_threshold": f"{full_threshold:.2f}",
            "full_dev_safety_score": f"{full_metrics[0]:.4f}",
            "full_dev_unsafe_recall": f"{full_metrics[1]:.4f}",
            "full_dev_safe_recall": f"{full_metrics[2]:.4f}",
            "cv_safety_mean": f"{mean_metrics[0]:.4f}",
            "cv_safety_std": f"{std_metrics[0]:.4f}",
            "cv_unsafe_recall_mean": f"{mean_metrics[1]:.4f}",
            "cv_unsafe_recall_std": f"{std_metrics[1]:.4f}",
            "cv_safe_recall_mean": f"{mean_metrics[2]:.4f}",
            "cv_safe_recall_std": f"{std_metrics[2]:.4f}",
            "fold_thresholds": ";".join(row["fold_threshold"] for row in fold_results if row["candidate"] == candidate),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_columns = list(summaries[0])
    fold_columns = list(fold_results[0])
    write_csv(args.output_dir / "summary.csv", summaries, summary_columns)
    write_csv(args.output_dir / "fold_results.csv", fold_results, fold_columns)
    metadata = {
        "method": "threshold-only stratified cross-validation over saved dev probabilities",
        "dev_rows": len(ids),
        "folds": args.folds,
        "fold_seed": args.fold_seed,
        "thresholds": [float(thresholds[0]), float(thresholds[-1]), float(args.threshold_step)],
        "threshold_selection": "maximize Safety Score on other folds; ties select the lowest threshold",
        "models": {name: str(path) for name, path in DEFAULT_RUNS.items()},
        "prompt_text_read_or_written": False,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Dev rows aligned across all runs: {len(ids)}; labels agree; prompts are not printed.")
    print("Candidate | full-dev threshold/score | threshold-CV score mean +/- std")
    for row in summaries:
        print(
            f"{row['candidate']} | {row['full_dev_threshold']} / {row['full_dev_safety_score']} | "
            f"{row['cv_safety_mean']} +/- {row['cv_safety_std']}"
        )
    print(f"Summary: {args.output_dir / 'summary.csv'}")
    print(f"Folds: {args.output_dir / 'fold_results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
