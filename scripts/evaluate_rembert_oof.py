"""Screen RemBERT against the current four-model ensemble on matched folds.

RemBERT is retrained on the issue #14 train-only folds. The script measures
complementarity on matched OOF IDs, including the current ensemble's
high-disagreement subset, then fits one model on all train rows to confirm on
dev. Script-proxy and disagreement outputs are aggregate only. Dev-test/test
are never loaded.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from analyze_experiments import script_group
from evaluate_retrained_oof import (
    ROOT,
    best_threshold,
    read_labeled_csv,
    read_saved_probabilities,
    score,
    stratified_folds,
    threshold_grid,
    train_member_fold,
    validate_config,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "rembert-oof.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "rembert-oof")
    return parser.parse_args()


def config_digest(config: dict[str, Any]) -> str:
    content = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def read_oof_member(path: Path, train: pd.DataFrame, fold_ids: np.ndarray) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Issue #14 OOF member file is missing: {path}")
    frame = pd.read_csv(path, dtype={"id": str, "label": str})
    if set(frame.columns) != {"id", "label", "fold", "p_unsafe"} or frame["id"].duplicated().any():
        raise ValueError(f"{path}: expected unique id,label,fold,p_unsafe rows")
    frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
    frame["p_unsafe"] = pd.to_numeric(frame["p_unsafe"], errors="raise")
    if set(frame["id"]) != set(train["id"]) or not frame["p_unsafe"].between(0, 1).all():
        raise ValueError(f"{path}: invalid OOF IDs or probabilities")
    by_id = frame.set_index("id")
    label_by_id = dict(zip(train["id"], train["label"], strict=True))
    fold_by_id = dict(zip(train["id"], fold_ids + 1, strict=True))
    for prompt_id in train["id"]:
        if by_id.at[prompt_id, "label"] != label_by_id[prompt_id]:
            raise ValueError(f"{path}: label mismatch")
        if int(by_id.at[prompt_id, "fold"]) != int(fold_by_id[prompt_id]):
            raise ValueError(f"{path}: fold assignment mismatch")
    return np.asarray([float(by_id.at[prompt_id, "p_unsafe"]) for prompt_id in train["id"]])


def load_saved_fold(path: Path, heldout: pd.DataFrame) -> np.ndarray | None:
    if not path.is_file():
        return None
    frame = pd.read_csv(path, dtype={"id": str, "label": str})
    if set(frame.columns) != {"id", "label", "p_unsafe"} or frame["id"].duplicated().any():
        raise ValueError(f"{path}: invalid saved fold columns or duplicate IDs")
    if set(frame["id"]) != set(heldout["id"]):
        raise ValueError(f"{path}: saved predictions do not match this held-out fold")
    frame["p_unsafe"] = pd.to_numeric(frame["p_unsafe"], errors="raise")
    by_id = frame.set_index("id")
    for row in heldout.itertuples(index=False):
        if by_id.at[row.id, "label"] != row.label:
            raise ValueError(f"{path}: saved fold label mismatch")
    values = np.asarray([float(by_id.at[prompt_id, "p_unsafe"]) for prompt_id in heldout["id"]])
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"{path}: invalid probability values")
    return values


def metric_row(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted_unsafe = probabilities >= threshold
    safe = labels == "S"
    unsafe = labels == "U"
    safe_n = int(np.count_nonzero(safe))
    unsafe_n = int(np.count_nonzero(unsafe))
    false_positive = int(np.count_nonzero(safe & predicted_unsafe))
    false_negative = int(np.count_nonzero(unsafe & ~predicted_unsafe))
    ru = (unsafe_n - false_negative) / unsafe_n if unsafe_n else 0.0
    rs = (safe_n - false_positive) / safe_n if safe_n else 0.0
    return {
        "n": len(labels),
        "safe_n": safe_n,
        "unsafe_n": unsafe_n,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "safety_score": round(max(0.0, ru + rs - 1.0) * 100.0, 4),
        "unsafe_recall": round(ru * 100.0, 4),
        "safe_recall": round(rs * 100.0, 4),
    }


def threshold_cv(
    candidate: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
    fold_ids: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    rows = []
    fold_values = []
    for fold in sorted(set(int(value) for value in fold_ids)):
        heldout = np.flatnonzero(fold_ids == fold)
        fit = np.flatnonzero(fold_ids != fold)
        cutoff, _ = best_threshold(labels, probabilities, fit, thresholds)
        metrics = metric_row(labels[heldout], probabilities[heldout], cutoff)
        fixed = metric_row(labels[heldout], probabilities[heldout], 0.46)
        rows.append({
            "candidate": candidate,
            "fold": fold + 1,
            "threshold_from_other_oof_folds": f"{cutoff:.2f}",
            **metrics,
            "fixed_0.46_safety": fixed["safety_score"],
            "fixed_0.46_R_U": fixed["unsafe_recall"],
            "fixed_0.46_R_S": fixed["safe_recall"],
        })
        fold_values.append([metrics["safety_score"], metrics["unsafe_recall"], metrics["safe_recall"]])
    return rows, np.asarray(fold_values, dtype=float)


def subgroup_rows(
    split: str,
    labels: np.ndarray,
    probabilities_by_candidate: dict[str, np.ndarray],
    thresholds_by_candidate: dict[str, float],
    groups: list[str],
) -> list[dict[str, Any]]:
    result = []
    for candidate, probabilities in probabilities_by_candidate.items():
        threshold = thresholds_by_candidate[candidate]
        for group in sorted(set(groups)):
            mask = np.asarray([value == group for value in groups], dtype=bool)
            result.append({
                "split": split,
                "candidate": candidate,
                "script_proxy": group,
                "threshold": f"{threshold:.2f}",
                **metric_row(labels[mask], probabilities[mask], threshold),
            })
    return result


def disagreement_rows(
    split: str,
    labels: np.ndarray,
    base_probabilities: np.ndarray,
    base_threshold: float,
    probabilities_by_candidate: dict[str, np.ndarray],
    thresholds_by_candidate: dict[str, float],
    disagreement_sd: np.ndarray,
    cutoff: float,
) -> list[dict[str, Any]]:
    base_prediction = base_probabilities >= base_threshold
    base_errors = base_prediction != (labels == "U")
    high = disagreement_sd >= cutoff
    result = []
    for candidate, probabilities in probabilities_by_candidate.items():
        predicted = probabilities >= thresholds_by_candidate[candidate]
        errors = predicted != (labels == "U")
        for group_name, mask in (("high_disagreement", high), ("low_disagreement", ~high)):
            base_mistakes = base_errors & mask
            candidate_mistakes = errors & mask
            result.append({
                "split": split,
                "candidate": candidate,
                "disagreement_group": group_name,
                "disagreement_cutoff": cutoff,
                "baseline_disagreement_mean": float(np.mean(disagreement_sd[mask])) if np.any(mask) else 0.0,
                "baseline_error_count": int(np.count_nonzero(base_mistakes)),
                "candidate_error_count": int(np.count_nonzero(candidate_mistakes)),
                "baseline_errors_corrected": int(np.count_nonzero(base_mistakes & ~candidate_mistakes)),
                "baseline_correct_cases_broken": int(np.count_nonzero(~base_errors & candidate_mistakes & mask)),
                **metric_row(labels[mask], probabilities[mask], thresholds_by_candidate[candidate]),
            })
    return result


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config({
        "members": [config["member"]],
        "candidates": [{"name": "rembert", "members": [config["member"]["name"]]}],
        "threshold_grid": config["threshold_grid"],
        "training": config["training"],
    })
    if config["member"]["train_batch_size"] * config["member"]["gradient_accumulation_steps"] != 32:
        raise ValueError("screen protocol requires effective batch size 32")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    digest = config_digest(config)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old_manifest.get("config_sha256") != digest:
            raise SystemExit("output directory uses a different config; choose a new --output-dir")
    elif list(args.output_dir.glob("member_oof/*/fold_*.csv")):
        raise SystemExit("fold outputs exist without a matching manifest; choose a new --output-dir")

    train = read_labeled_csv(args.data_dir / "train.csv")
    labels = train["label"].to_numpy()
    fold_indices = stratified_folds(labels, int(config["folds"]), int(config["fold_seed"]))
    fold_ids = np.full(len(train), -1, dtype=np.int16)
    for fold, heldout in enumerate(fold_indices):
        fold_ids[heldout] = fold
    if np.any(fold_ids < 0):
        raise RuntimeError("train rows were not assigned to folds")

    baseline_dir = ROOT / config["baseline"]["oof_directory"]
    baseline_members = {}
    for member_name in config["baseline"]["oof_members"]:
        baseline_members[member_name] = read_oof_member(
            baseline_dir / "member_oof" / member_name / "oof_probabilities.csv", train, fold_ids
        )
    baseline_oof = np.mean(list(baseline_members.values()), axis=0)
    baseline_oof_disagreement = np.std(np.stack(list(baseline_members.values()), axis=0), axis=0, ddof=0)

    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({
            "name": config["name"],
            "config_sha256": digest,
            "status": "in_progress",
            "folds": config["folds"],
            "fold_seed": config["fold_seed"],
            "baseline_oof_directory": str(baseline_dir),
            "devtest_or_test_loaded": False,
        }, indent=2) + "\n", encoding="utf-8")

    member = config["member"]
    fold_meta_path = args.output_dir / "fold_training_metadata.json"
    fold_meta = json.loads(fold_meta_path.read_text(encoding="utf-8")) if fold_meta_path.exists() else {}
    rembert_oof = np.full(len(train), np.nan, dtype=np.float32)
    training_runs = []
    temp_root = args.output_dir / "temporary"
    temp_root.mkdir(exist_ok=True)
    for fold, heldout_indices in enumerate(fold_indices):
        heldout = train.iloc[heldout_indices].reset_index(drop=True)
        output_path = args.output_dir / "member_oof" / member["name"] / f"fold_{fold + 1:02d}.csv"
        if output_path.is_file():
            saved = load_saved_fold(output_path, heldout)
            if saved is None:
                raise RuntimeError("expected a saved fold probability array")
            rembert_oof[heldout_indices] = saved
            entry = fold_meta.get(str(fold + 1), {})
            training_runs.append({
                "fold": fold + 1,
                "training_seconds": entry.get("training_seconds", 0.0),
                "peak_gpu_memory_gib": entry.get("peak_gpu_memory_gib", ""),
                "status": "resumed",
            })
            print(f"Reused RemBERT fold {fold + 1}/{len(fold_indices)}", flush=True)
            continue

        fit_indices = np.flatnonzero(fold_ids != fold)
        fit = train.iloc[fit_indices].reset_index(drop=True)
        print(f"Training RemBERT fold {fold + 1}/{len(fold_indices)} ({len(fit):,} fit, {len(heldout):,} held out)", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory(prefix=f"rembert-fold-{fold + 1}-", dir=temp_root) as temp_dir:
            predictions, seconds = train_member_fold(member, fit, heldout, config["training"], Path(temp_dir))
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else None
        rembert_oof[heldout_indices] = predictions
        rows = [
            {"id": row.id, "label": row.label, "p_unsafe": f"{float(probability):.8f}"}
            for row, probability in zip(heldout.itertuples(index=False), predictions, strict=True)
        ]
        write_csv(output_path, rows)
        fold_meta[str(fold + 1)] = {
            "training_seconds": round(seconds, 2),
            "peak_gpu_memory_gib": round(peak_memory, 3) if peak_memory is not None else None,
        }
        fold_meta_path.write_text(json.dumps(fold_meta, indent=2) + "\n", encoding="utf-8")
        training_runs.append({
            "fold": fold + 1,
            "training_seconds": round(seconds, 2),
            "peak_gpu_memory_gib": round(peak_memory, 3) if peak_memory is not None else "",
            "status": "trained",
        })
        print(f"Finished RemBERT fold {fold + 1}/{len(fold_indices)} in {seconds / 60:.2f} min", flush=True)

    if not np.isfinite(rembert_oof).all():
        raise RuntimeError("RemBERT OOF predictions do not cover each train row exactly once")
    write_csv(args.output_dir / "training_runs.csv", training_runs)
    write_csv(args.output_dir / "rembert_oof.csv", [
        {"id": row.id, "label": row.label, "fold": int(fold_ids[index]) + 1, "p_unsafe": f"{float(rembert_oof[index]):.8f}"}
        for index, row in enumerate(train.itertuples(index=False))
    ])

    candidates = {
        "baseline_four": baseline_oof.astype(np.float64),
        "rembert": rembert_oof.astype(np.float64),
        "mean_four_plus_rembert": (baseline_oof.astype(np.float64) + rembert_oof.astype(np.float64)) / 2.0,
    }
    thresholds = threshold_grid(config)
    oof_summary = []
    threshold_cv_rows = []
    threshold_by_candidate = {}
    for candidate, probabilities in candidates.items():
        selected, in_sample = best_threshold(labels, probabilities, np.arange(len(train)), thresholds)
        threshold_by_candidate[candidate] = selected
        fixed = metric_row(labels, probabilities, 0.46)
        fold_rows, fold_matrix = threshold_cv(candidate, labels, probabilities, fold_ids, thresholds)
        threshold_cv_rows.extend(fold_rows)
        oof_summary.append({
            "candidate": candidate,
            "oof_fixed_0.46_safety": fixed["safety_score"],
            "oof_fixed_0.46_R_U": fixed["unsafe_recall"],
            "oof_fixed_0.46_R_S": fixed["safe_recall"],
            "oof_selected_threshold": f"{selected:.2f}",
            "oof_selected_safety_in_sample": round(in_sample["safety_score"], 4),
            "oof_threshold_cv_safety_mean": round(float(fold_matrix[:, 0].mean()), 4),
            "oof_threshold_cv_safety_sd": round(float(fold_matrix[:, 0].std(ddof=0)), 4),
            "oof_threshold_cv_R_U_mean": round(float(fold_matrix[:, 1].mean()), 4),
            "oof_threshold_cv_R_S_mean": round(float(fold_matrix[:, 2].mean()), 4),
            "thresholds_by_fold": ";".join(row["threshold_from_other_oof_folds"] for row in fold_rows),
        })
    write_csv(args.output_dir / "oof_summary.csv", oof_summary)
    write_csv(args.output_dir / "threshold_cv_on_oof.csv", threshold_cv_rows)

    # The dev check is post-selection: train one RemBERT model on all train
    # rows and predict dev without labels. The dev labels are loaded afterward.
    dev_prompts = pd.read_csv(args.data_dir / "dev.csv", dtype=str, keep_default_na=False)
    if list(dev_prompts.columns) != ["id", "prompt", "label"]:
        raise ValueError("dev.csv must contain exactly id,prompt,label")
    train_seconds_full = 0.0
    peak_memory_full = None
    print("Training full-train RemBERT model for final dev confirmation", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(prefix="rembert-full-dev-", dir=temp_root) as temp_dir:
        dev_probabilities, train_seconds_full = train_member_fold(
            member, train, dev_prompts, config["training"], Path(temp_dir)
        )
    if torch.cuda.is_available():
        peak_memory_full = torch.cuda.max_memory_allocated() / (1024 ** 3)
    dev_labels = dev_prompts["label"].to_numpy()
    dev_id_set = set(dev_prompts["id"])
    dev_labels_by_id = dict(zip(dev_prompts["id"], dev_labels, strict=True))
    base_dev_members = []
    for relative_path in config["baseline"]["dev_probabilities"]:
        mapping = read_saved_probabilities(ROOT / relative_path, dev_id_set, dev_labels_by_id)
        base_dev_members.append([mapping[prompt_id] for prompt_id in dev_prompts["id"]])
    baseline_dev = np.mean(base_dev_members, axis=0)
    dev_candidates = {
        "baseline_four": baseline_dev,
        "rembert": dev_probabilities,
        "mean_four_plus_rembert": (baseline_dev + dev_probabilities) / 2.0,
    }
    dev_summary = []
    for candidate, probabilities in dev_candidates.items():
        cutoff = threshold_by_candidate[candidate]
        dev_summary.append({
            "candidate": candidate,
            "threshold_selected_on_oof": f"{cutoff:.2f}",
            **{f"dev_{key}": value for key, value in metric_row(dev_labels, probabilities, cutoff).items()},
            "dev_fixed_0.46_safety": metric_row(dev_labels, probabilities, 0.46)["safety_score"],
            "dev_fixed_0.46_R_U": metric_row(dev_labels, probabilities, 0.46)["unsafe_recall"],
            "dev_fixed_0.46_R_S": metric_row(dev_labels, probabilities, 0.46)["safe_recall"],
        })
    write_csv(args.output_dir / "dev_confirmation.csv", dev_summary)

    # Aggregate script-proxy metrics on OOF train and dev; prompt text stays in
    # memory and script_group emits only the proxy category.
    train_groups = [script_group(prompt) for prompt in train["prompt"]]
    dev_groups = [script_group(prompt) for prompt in dev_prompts["prompt"]]
    oof_script_rows = subgroup_rows("train_oof", labels, candidates, threshold_by_candidate, train_groups)
    dev_script_rows = subgroup_rows("dev", dev_labels, dev_candidates, threshold_by_candidate, dev_groups)
    write_csv(args.output_dir / "script_proxy_metrics.csv", oof_script_rows + dev_script_rows)

    dev_base_std = np.std(np.asarray(base_dev_members, dtype=float), axis=0, ddof=0)
    cutoff = float(config["disagreement_threshold"])
    disagreement_results = disagreement_rows(
        "train_oof", labels, baseline_oof, threshold_by_candidate["baseline_four"],
        candidates, threshold_by_candidate, baseline_oof_disagreement, cutoff,
    )
    disagreement_results.extend(disagreement_rows(
        "dev", dev_labels, baseline_dev, threshold_by_candidate["baseline_four"],
        dev_candidates, threshold_by_candidate, dev_base_std, cutoff,
    ))
    write_csv(args.output_dir / "disagreement_metrics.csv", disagreement_results)

    fold_summary = []
    for fold, heldout in enumerate(fold_indices):
        fold_summary.append({
            "fold": fold + 1,
            "train_rows": len(train) - len(heldout),
            "heldout_rows": len(heldout),
            "heldout_safe": int(np.count_nonzero(labels[heldout] == "S")),
            "heldout_unsafe": int(np.count_nonzero(labels[heldout] == "U")),
        })
    write_csv(args.output_dir / "fold_summary.csv", fold_summary)

    all_times = [float(row["training_seconds"]) for row in training_runs]
    all_memory = [float(row["peak_gpu_memory_gib"]) for row in training_runs if row.get("peak_gpu_memory_gib") not in (None, "")]
    manifest = {
        "name": config["name"],
        "config_sha256": digest,
        "status": "complete",
        "model_id": member["model_id"],
        "revision": member["revision"],
        "folds": config["folds"],
        "fold_seed": config["fold_seed"],
        "folds_verified_against_issue_14": True,
        "train_rows": len(train),
        "dev_rows": len(dev_prompts),
        "training_folds": len(training_runs),
        "oof_training_seconds": round(sum(all_times), 2),
        "full_train_dev_confirmation_seconds": round(train_seconds_full, 2),
        "total_training_seconds": round(sum(all_times) + train_seconds_full, 2),
        "max_peak_gpu_memory_gib": round(float(np.max(all_memory + ([peak_memory_full] if peak_memory_full is not None else []))), 3) if all_memory or peak_memory_full is not None else None,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "effective_batch_size": member["train_batch_size"] * member["gradient_accumulation_steps"],
        "gradient_checkpointing": bool(config["training"].get("gradient_checkpointing", False)),
        "devtest_or_test_loaded": False,
        "dev_per_example_predictions_written": False,
        "prompt_text_written_or_printed": False,
        "threshold_cv_caveat": "OOF threshold CV is not fully nested with model training; see report",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        temp_root.rmdir()
    except OSError:
        pass

    print(f"Completed RemBERT OOF training on {len(train):,} rows and dev confirmation on {len(dev_prompts):,} rows.")
    print(f"OOF minutes: {sum(all_times) / 60:.2f}; full-train dev-fit minutes: {train_seconds_full / 60:.2f}; peak GPU memory: {manifest['max_peak_gpu_memory_gib']} GiB")
    print("Candidate | OOF threshold-CV Safety +/- SD | dev Safety at OOF-selected threshold")
    for oof, dev_row in zip(oof_summary, dev_summary, strict=True):
        print(f"{oof['candidate']} | {oof['oof_threshold_cv_safety_mean']:.2f} +/- {oof['oof_threshold_cv_safety_sd']:.2f} | {dev_row['dev_safety_score']:.2f} (R_U {dev_row['dev_unsafe_recall']:.2f}, R_S {dev_row['dev_safe_recall']:.2f})")
    print("Script-proxy and disagreement outputs are aggregate only; dev-test/test were not read.")
    print(f"Report outputs: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
