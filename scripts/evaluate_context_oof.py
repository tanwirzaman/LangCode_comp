"""Compare the current 256-token ensemble with retrained XLM-R at 512 tokens.

The 512-token candidate is retrained on the same five train-only folds used by
issue #14. Existing 256-token OOF probabilities are reused after exact ID,
label, and fold checks. Dev token lengths are measured with the pinned XLM-R
tokenizer without truncation; only aggregate slice metrics are written.
Dev-test and test files are never loaded.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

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
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "context-512-oof.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "context-retrained-oof")
    return parser.parse_args()


def digest_config(config: dict[str, Any]) -> str:
    serialized = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def read_oof_predictions(path: Path, train: pd.DataFrame, expected_folds: np.ndarray) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Required issue #14 OOF predictions are missing: {path}")
    frame = pd.read_csv(path, dtype={"id": str, "label": str})
    if set(frame.columns) != {"id", "label", "fold", "p_unsafe"} or frame["id"].duplicated().any():
        raise ValueError(f"{path}: expected unique id,label,fold,p_unsafe rows")
    frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
    frame["p_unsafe"] = pd.to_numeric(frame["p_unsafe"], errors="raise")
    if set(frame["id"]) != set(train["id"]) or not frame["p_unsafe"].between(0, 1).all():
        raise ValueError(f"{path}: IDs or probabilities are invalid")
    by_id = frame.set_index("id")
    expected_labels = dict(zip(train["id"], train["label"], strict=True))
    expected_fold_by_id = dict(zip(train["id"], expected_folds + 1, strict=True))
    for prompt_id in train["id"]:
        if by_id.at[prompt_id, "label"] != expected_labels[prompt_id]:
            raise ValueError(f"{path}: label mismatch for an OOF ID")
        if int(by_id.at[prompt_id, "fold"]) != int(expected_fold_by_id[prompt_id]):
            raise ValueError(f"{path}: fold assignment differs from the issue #14 folds")
    return np.asarray([float(by_id.at[prompt_id, "p_unsafe"]) for prompt_id in train["id"]])


def load_saved_fold(path: Path, heldout: pd.DataFrame) -> np.ndarray | None:
    if not path.is_file():
        return None
    frame = pd.read_csv(path, dtype={"id": str, "label": str})
    if set(frame.columns) != {"id", "label", "p_unsafe"} or frame["id"].duplicated().any():
        raise ValueError(f"{path}: saved predictions have invalid columns or duplicate IDs")
    if set(frame["id"]) != set(heldout["id"]):
        raise ValueError(f"{path}: saved predictions do not match the held-out fold")
    frame["p_unsafe"] = pd.to_numeric(frame["p_unsafe"], errors="raise")
    by_id = frame.set_index("id")
    for row in heldout.itertuples(index=False):
        if by_id.at[row.id, "label"] != row.label:
            raise ValueError(f"{path}: held-out label mismatch")
    values = np.asarray([float(by_id.at[prompt_id, "p_unsafe"]) for prompt_id in heldout["id"]])
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"{path}: invalid probability value")
    return values


def evaluate_threshold_cv(
    name: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
    fold_ids: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    fold_metrics = []
    for fold in sorted(set(int(value) for value in fold_ids)):
        heldout = np.flatnonzero(fold_ids == fold)
        fitting = np.flatnonzero(fold_ids != fold)
        threshold, fitted_metrics = best_threshold(labels, probabilities, fitting, thresholds)
        heldout_metrics = score(labels[heldout], probabilities[heldout], threshold)
        fixed_metrics = score(labels[heldout], probabilities[heldout], 0.46)
        rows.append({
            "candidate": name,
            "fold": fold + 1,
            "threshold_from_other_oof_folds": f"{threshold:.2f}",
            **{key: round(value, 4) for key, value in heldout_metrics.items()},
            "fixed_0.46_safety": round(fixed_metrics["safety_score"], 4),
            "fixed_0.46_R_U": round(fixed_metrics["unsafe_recall"], 4),
            "fixed_0.46_R_S": round(fixed_metrics["safe_recall"], 4),
        })
        fold_metrics.append(heldout_metrics)
    return rows, fold_metrics


def metrics_for_group(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    if len(labels) == 0:
        return {"n": 0, "safe_n": 0, "unsafe_n": 0, "false_positive": 0, "false_negative": 0,
                "safety_score": 0.0, "unsafe_recall": 0.0, "safe_recall": 0.0}
    safe = labels == "S"
    unsafe = labels == "U"
    predicted_unsafe = probabilities >= threshold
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
        "safety_score": round(max(0.0, ru + rs - 1.0) * 100, 4),
        "unsafe_recall": round(ru * 100, 4),
        "safe_recall": round(rs * 100, 4),
    }


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config({
        "members": [config["member"]],
        "candidates": [{"name": "512", "members": [config["member"]["name"]]}],
        "threshold_grid": config["threshold_grid"],
        "training": config["training"],
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_hash = digest_config(config)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest.get("config_sha256") != config_hash:
            raise SystemExit("output directory uses a different config; select a new --output-dir")
    elif list(args.output_dir.glob("member_oof/*/fold_*.csv")):
        raise SystemExit("saved fold files exist without a matching manifest; select a new --output-dir")

    # The train-only fold IDs are recreated with issue #14's exact algorithm
    # and then verified against its saved four-model OOF predictions.
    train = read_labeled_csv(args.data_dir / "train.csv")
    labels = train["label"].to_numpy()
    fold_indices = stratified_folds(labels, int(config["folds"]), int(config["fold_seed"]))
    fold_ids = np.full(len(train), -1, dtype=np.int16)
    for fold_number, heldout_indices in enumerate(fold_indices):
        fold_ids[heldout_indices] = fold_number
    if np.any(fold_ids < 0):
        raise RuntimeError("some train rows were not assigned to a fold")
    baseline_path = ROOT / config["baseline"]["oof_probabilities"]
    baseline_oof = read_oof_predictions(baseline_path, train, fold_ids)

    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({
            "name": config["name"],
            "config_sha256": config_hash,
            "status": "in_progress",
            "folds": config["folds"],
            "fold_seed": config["fold_seed"],
            "baseline_oof_source": str(baseline_path),
            "devtest_or_test_loaded": False,
        }, indent=2) + "\n", encoding="utf-8")

    member = config["member"]
    fold_meta_path = args.output_dir / "fold_training_metadata.json"
    fold_meta = json.loads(fold_meta_path.read_text(encoding="utf-8")) if fold_meta_path.exists() else {}
    new_probabilities = np.full(len(train), np.nan, dtype=np.float32)
    training_runs: list[dict[str, Any]] = []
    temp_root = args.output_dir / "temporary"
    temp_root.mkdir(exist_ok=True)
    for fold_number, heldout_indices in enumerate(fold_indices):
        heldout = train.iloc[heldout_indices].reset_index(drop=True)
        output_path = args.output_dir / "member_oof" / member["name"] / f"fold_{fold_number + 1:02d}.csv"
        saved = load_saved_fold(output_path, heldout)
        if saved is not None:
            new_probabilities[heldout_indices] = saved
            saved_metadata = fold_meta.get(str(fold_number + 1), {})
            training_runs.append({
                "fold": fold_number + 1,
                "training_seconds": saved_metadata.get("training_seconds", 0.0),
                "peak_gpu_memory_gib": saved_metadata.get("peak_gpu_memory_gib", ""),
                "status": "resumed",
            })
            print(f"Reused saved 512-token probabilities for fold {fold_number + 1}/{len(fold_indices)}", flush=True)
            continue

        fit_indices = np.flatnonzero(fold_ids != fold_number)
        fit = train.iloc[fit_indices].reset_index(drop=True)
        print(f"Training 512-token XLM-R fold {fold_number + 1}/{len(fold_indices)} ({len(fit):,} fit, {len(heldout):,} held out)", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory(prefix=f"xlmr512-fold-{fold_number + 1}-", dir=temp_root) as temp_dir:
            predictions, seconds = train_member_fold(member, fit, heldout, config["training"], Path(temp_dir))
        if torch.cuda.is_available():
            peak_memory_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        else:
            peak_memory_gib = None
        new_probabilities[heldout_indices] = predictions
        rows = [
            {"id": row.id, "label": row.label, "p_unsafe": f"{float(probability):.8f}"}
            for row, probability in zip(heldout.itertuples(index=False), predictions, strict=True)
        ]
        write_csv(output_path, rows)
        fold_meta[str(fold_number + 1)] = {"training_seconds": round(seconds, 2), "peak_gpu_memory_gib": peak_memory_gib}
        fold_meta_path.write_text(json.dumps(fold_meta, indent=2) + "\n", encoding="utf-8")
        training_runs.append({
            "fold": fold_number + 1,
            "training_seconds": round(seconds, 2),
            "peak_gpu_memory_gib": round(peak_memory_gib, 3) if peak_memory_gib is not None else "",
            "status": "trained",
        })
        print(f"Finished fold {fold_number + 1}/{len(fold_indices)} in {seconds / 60:.2f} min", flush=True)

    if not np.isfinite(new_probabilities).all():
        raise RuntimeError("512-token OOF probabilities do not cover every training row")
    write_csv(args.output_dir / "training_runs.csv", training_runs)
    new_oof_rows = [
        {"id": row.id, "label": row.label, "fold": int(fold_ids[index]) + 1, "p_unsafe": f"{float(new_probabilities[index]):.8f}"}
        for index, row in enumerate(train.itertuples(index=False))
    ]
    write_csv(args.output_dir / "xlmr512_oof.csv", new_oof_rows)

    oof_candidates = {
        "baseline_four_256": baseline_oof,
        "xlmr_512": new_probabilities.astype(np.float64),
        "mean_four_plus_xlmr512": (baseline_oof + new_probabilities.astype(np.float64)) / 2.0,
    }
    threshold_values = threshold_grid(config)
    oof_summary: list[dict[str, Any]] = []
    threshold_cv_rows: list[dict[str, Any]] = []
    fold_metric_map: dict[str, list[dict[str, float]]] = {}
    for candidate_name, probabilities in oof_candidates.items():
        all_indices = np.arange(len(train), dtype=np.int64)
        selected_threshold, selected_metrics = best_threshold(labels, probabilities, all_indices, threshold_values)
        fixed_metrics = score(labels, probabilities, 0.46)
        fold_rows, fold_metrics = evaluate_threshold_cv(candidate_name, labels, probabilities, fold_ids, threshold_values)
        threshold_cv_rows.extend(fold_rows)
        fold_metric_map[candidate_name] = fold_metrics
        matrix = np.asarray([[row["safety_score"], row["unsafe_recall"], row["safe_recall"]] for row in fold_metrics])
        oof_summary.append({
            "candidate": candidate_name,
            "oof_fixed_0.46_safety": round(fixed_metrics["safety_score"], 4),
            "oof_fixed_0.46_R_U": round(fixed_metrics["unsafe_recall"], 4),
            "oof_fixed_0.46_R_S": round(fixed_metrics["safe_recall"], 4),
            "oof_selected_threshold": round(selected_threshold, 2),
            "oof_selected_safety_in_sample": round(selected_metrics["safety_score"], 4),
            "oof_selected_R_U_in_sample": round(selected_metrics["unsafe_recall"], 4),
            "oof_selected_R_S_in_sample": round(selected_metrics["safe_recall"], 4),
            "oof_threshold_cv_safety_mean": round(float(matrix[:, 0].mean()), 4),
            "oof_threshold_cv_safety_sd": round(float(matrix[:, 0].std(ddof=0)), 4),
            "oof_threshold_cv_R_U_mean": round(float(matrix[:, 1].mean()), 4),
            "oof_threshold_cv_R_S_mean": round(float(matrix[:, 2].mean()), 4),
            "oof_threshold_cv_thresholds": ";".join(row["threshold_from_other_oof_folds"] for row in fold_rows),
        })
    write_csv(args.output_dir / "oof_summary.csv", oof_summary)
    write_csv(args.output_dir / "threshold_cv_on_oof.csv", threshold_cv_rows)

    # Load dev only for the final confirmation, after all training is complete.
    dev = read_labeled_csv(args.data_dir / "dev.csv")
    dev_ids = set(dev["id"])
    dev_gold = dict(zip(dev["id"], dev["label"], strict=True))
    baseline_dev_member_probs = []
    for member_path in config["baseline"]["members"]:
        saved = read_saved_probabilities(ROOT / member_path, dev_ids, dev_gold)
        baseline_dev_member_probs.append([saved[prompt_id] for prompt_id in dev["id"]])
    baseline_dev = np.mean(baseline_dev_member_probs, axis=0)
    context_dev_map = read_saved_probabilities(ROOT / member["dev_probabilities"], dev_ids, dev_gold)
    context_dev = np.asarray([context_dev_map[prompt_id] for prompt_id in dev["id"]])
    dev_candidates = {
        "baseline_four_256": baseline_dev,
        "xlmr_512": context_dev,
        "mean_four_plus_xlmr512": (baseline_dev + context_dev) / 2.0,
    }
    thresholds_by_candidate = {row["candidate"]: row["oof_selected_threshold"] for row in oof_summary}
    dev_summary: list[dict[str, Any]] = []
    for candidate_name, probabilities in dev_candidates.items():
        chosen = float(thresholds_by_candidate[candidate_name])
        selected_metrics = score(dev["label"].to_numpy(), probabilities, chosen)
        fixed_metrics = score(dev["label"].to_numpy(), probabilities, 0.46)
        dev_summary.append({
            "candidate": candidate_name,
            "threshold_selected_on_oof": f"{chosen:.2f}",
            **{f"dev_{key}": round(value, 4) for key, value in selected_metrics.items()},
            "dev_fixed_0.46_safety": round(fixed_metrics["safety_score"], 4),
            "dev_fixed_0.46_R_U": round(fixed_metrics["unsafe_recall"], 4),
            "dev_fixed_0.46_R_S": round(fixed_metrics["safe_recall"], 4),
        })
    write_csv(args.output_dir / "dev_confirmation.csv", dev_summary)

    tokenizer = AutoTokenizer.from_pretrained(member["model_id"], revision=member["revision"])
    # Length counting intentionally includes sequences beyond the model's
    # normal context limit; this does not change any model input or training.
    tokenizer.model_max_length = 1_000_000_000
    lengths: list[int] = []
    prompts = dev["prompt"].tolist()
    for start in range(0, len(prompts), 256):
        encoded = tokenizer(prompts[start:start + 256], add_special_tokens=True, truncation=False, padding=False)
        lengths.extend(len(input_ids) for input_ids in encoded["input_ids"])
    if len(lengths) != len(dev):
        raise RuntimeError("tokenizer length count does not match dev rows")
    lengths_array = np.asarray(lengths, dtype=np.int64)
    length_bins = np.where(lengths_array <= 256, "<=256 tokens", np.where(lengths_array <= 512, "257-512 tokens", ">512 tokens"))
    labels_dev = dev["label"].to_numpy()

    length_summary_rows: list[dict[str, Any]] = []
    for bin_name in ("<=256 tokens", "257-512 tokens", ">512 tokens"):
        mask = length_bins == bin_name
        slice_labels = labels_dev[mask]
        length_summary_rows.append({
            "token_length_slice": bin_name,
            "n": int(mask.sum()),
            "safe_n": int(np.count_nonzero(slice_labels == "S")),
            "unsafe_n": int(np.count_nonzero(slice_labels == "U")),
            "would_truncate_at_256": int(np.count_nonzero(lengths_array[mask] > 256)),
            "would_truncate_at_512": int(np.count_nonzero(lengths_array[mask] > 512)),
        })
    write_csv(args.output_dir / "token_length_summary.csv", length_summary_rows)

    length_metric_rows: list[dict[str, Any]] = []
    truncation_metric_rows: list[dict[str, Any]] = []
    for candidate_name, probabilities in dev_candidates.items():
        threshold = float(thresholds_by_candidate[candidate_name])
        for bin_name in ("<=256 tokens", "257-512 tokens", ">512 tokens"):
            mask = length_bins == bin_name
            values = metrics_for_group(labels_dev[mask], probabilities[mask], threshold)
            length_metric_rows.append({
                "candidate": candidate_name,
                "token_length_slice": bin_name,
                "threshold": f"{threshold:.2f}",
                **values,
            })
        for group_name, mask in (
            ("not truncated at 256", lengths_array <= 256),
            ("truncated at 256", lengths_array > 256),
            ("not truncated at 512", lengths_array <= 512),
            ("truncated at 512", lengths_array > 512),
        ):
            values = metrics_for_group(labels_dev[mask], probabilities[mask], threshold)
            truncation_metric_rows.append({
                "candidate": candidate_name,
                "tokenizer_truncation_slice": group_name,
                "threshold": f"{threshold:.2f}",
                **values,
            })
    write_csv(args.output_dir / "dev_length_slices.csv", length_metric_rows)
    write_csv(args.output_dir / "dev_truncation_slices.csv", truncation_metric_rows)

    training_seconds = sum(float(row["training_seconds"]) for row in training_runs)
    memory_values = [float(row["peak_gpu_memory_gib"]) for row in training_runs if row.get("peak_gpu_memory_gib") not in (None, "")]
    manifest = {
        "name": config["name"],
        "config_sha256": config_hash,
        "folds": config["folds"],
        "fold_seed": config["fold_seed"],
        "folds_match_issue_14": True,
        "baseline_oof_source": str(baseline_path),
        "train_rows": len(train),
        "dev_rows": len(dev),
        "fold_fits": len(fold_indices),
        "training_seconds": round(training_seconds, 2),
        "training_minutes": round(training_seconds / 60, 2),
        "mean_peak_gpu_memory_gib": round(float(np.mean(memory_values)), 3) if memory_values else None,
        "max_peak_gpu_memory_gib": round(float(np.max(memory_values)), 3) if memory_values else None,
        "environment": {
            "python": platform.python_version(),
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "dev_tokenizer": "pinned XLM-R tokenizer; add special tokens; truncation disabled for length measurement",
        "dev_prompt_ids_or_text_written": False,
        "dev_per_example_predictions_written": False,
        "devtest_or_test_loaded": False,
        "threshold_cv_note": "threshold CV runs over OOF probabilities but is not fully nested with model training; see report",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        temp_root.rmdir()
    except OSError:
        pass

    print(f"Reused issue #14 OOF baseline; trained 512-token model on {len(fold_indices)} identical folds.")
    print(f"512-token training minutes: {manifest['training_minutes']:.2f}; peak GPU memory max: {manifest['max_peak_gpu_memory_gib']} GiB")
    print("Candidate | OOF threshold-CV Safety +/- SD | dev Safety at OOF threshold")
    for oof, confirmed in zip(oof_summary, dev_summary, strict=True):
        print(
            f"{oof['candidate']} | {oof['oof_threshold_cv_safety_mean']:.2f} +/- "
            f"{oof['oof_threshold_cv_safety_sd']:.2f} | {confirmed['dev_safety_score']:.2f} "
            f"(R_U {confirmed['dev_unsafe_recall']:.2f}, R_S {confirmed['dev_safe_recall']:.2f})"
        )
    print("Dev token-length outputs are aggregate only; dev-test/test were not read.")
    print(f"Aggregate reports: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
