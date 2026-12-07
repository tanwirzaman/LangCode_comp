"""Retrain multilingual classifiers in stratified folds and evaluate OOF predictions.

Only train.csv is used to create folds and fit models. Each row's probability
comes from model(s) trained without that row's fold. Existing dev predictions
are read after all OOF training to provide a final confirmation at OOF-selected
thresholds. Dev-test and test files are never loaded.

Example:
    .venv\\Scripts\\python.exe scripts\\evaluate_retrained_oof.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from train_baseline import unsafe_probabilities  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "retrained-oof-multilingual-four.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "retrained-oof-multilingual-four",
    )
    return parser.parse_args()


def read_labeled_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != ["id", "prompt", "label"]:
        raise ValueError(f"{path}: expected exactly id,prompt,label")
    if frame["id"].eq("").any() or frame["id"].duplicated().any():
        raise ValueError(f"{path}: IDs must be non-empty and unique")
    if not frame["label"].isin(["S", "U"]).all():
        raise ValueError(f"{path}: labels must be S or U")
    if frame["prompt"].str.strip().eq("").any():
        raise ValueError(f"{path}: prompts must be non-empty")
    return frame


def stratified_folds(labels: np.ndarray, fold_count: int, seed: int) -> list[np.ndarray]:
    if fold_count < 2 or fold_count > len(labels):
        raise ValueError("fold count must be at least 2 and no greater than row count")
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in range(fold_count)]
    for label in ("S", "U"):
        class_indices = np.flatnonzero(labels == label)
        if len(class_indices) < fold_count:
            raise ValueError(f"not enough {label} rows for {fold_count} folds")
        rng.shuffle(class_indices)
        for fold, piece in enumerate(np.array_split(class_indices, fold_count)):
            buckets[fold].extend(int(index) for index in piece)
    return [np.asarray(sorted(bucket), dtype=np.int64) for bucket in buckets]


def validate_config(config: dict[str, Any]) -> None:
    member_names = [member["name"] for member in config["members"]]
    if len(member_names) != len(set(member_names)):
        raise ValueError("member names must be unique")
    known = set(member_names)
    candidate_names = [candidate["name"] for candidate in config["candidates"]]
    if len(candidate_names) != len(set(candidate_names)):
        raise ValueError("candidate names must be unique")
    for candidate in config["candidates"]:
        if not candidate["members"] or not set(candidate["members"]).issubset(known):
            raise ValueError(f"{candidate['name']}: members must reference configured models")
    grid = config["threshold_grid"]
    if not (0 <= grid["minimum"] < grid["maximum"] <= 1 and grid["step"] > 0):
        raise ValueError("invalid threshold grid")
    training = config["training"]
    if training["epochs"] <= 0 or training["learning_rate"] <= 0:
        raise ValueError("epochs and learning rate must be positive")
    for member in config["members"]:
        if member["max_length"] <= 0 or member["train_batch_size"] <= 0:
            raise ValueError(f"{member['name']}: invalid length or batch size")
        if member["gradient_accumulation_steps"] <= 0:
            raise ValueError(f"{member['name']}: invalid gradient accumulation")


def make_dataset(frame: pd.DataFrame, tokenizer, max_length: int, with_labels: bool) -> Dataset:
    values: dict[str, list[Any]] = {"text": frame["prompt"].tolist()}
    if with_labels:
        values["labels"] = (frame["label"].to_numpy() == "U").astype(int).tolist()
    dataset = Dataset.from_dict(values)
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing fold data",
    )


def score(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    gold_unsafe = labels == "U"
    predicted_unsafe = probabilities >= threshold
    ru = float(np.count_nonzero(predicted_unsafe & gold_unsafe) / np.count_nonzero(gold_unsafe))
    rs = float(np.count_nonzero(~predicted_unsafe & ~gold_unsafe) / np.count_nonzero(~gold_unsafe))
    return {
        "safety_score": max(0.0, ru + rs - 1.0) * 100.0,
        "unsafe_recall": ru * 100.0,
        "safe_recall": rs * 100.0,
    }


def threshold_grid(config: dict[str, Any]) -> np.ndarray:
    grid = config["threshold_grid"]
    count = round((grid["maximum"] - grid["minimum"]) / grid["step"])
    return np.round(grid["minimum"] + np.arange(count + 1) * grid["step"], 8)


def best_threshold(labels: np.ndarray, probabilities: np.ndarray, indices: np.ndarray, thresholds: np.ndarray):
    metrics = [score(labels[indices], probabilities[indices], float(value)) for value in thresholds]
    best = int(np.argmax([row["safety_score"] for row in metrics]))
    return float(thresholds[best]), metrics[best]


def read_saved_probabilities(path: Path, expected_ids: set[str], expected_labels: dict[str, str]) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Required full-training dev probabilities missing: {path}")
    frame = pd.read_csv(path, dtype={"id": str, "label": str})
    if set(frame.columns) != {"id", "label", "p_unsafe"} or frame["id"].duplicated().any():
        raise ValueError(f"{path}: expected unique id,label,p_unsafe rows")
    frame["p_unsafe"] = pd.to_numeric(frame["p_unsafe"], errors="raise")
    if set(frame["id"]) != expected_ids or not frame["p_unsafe"].between(0, 1).all():
        raise ValueError(f"{path}: IDs or probabilities are invalid")
    by_id = frame.set_index("id")
    mismatches = sum(by_id.at[prompt_id, "label"] != label for prompt_id, label in expected_labels.items())
    if mismatches:
        raise ValueError(f"{path}: {mismatches} labels disagree with dev.csv")
    return {prompt_id: float(by_id.at[prompt_id, "p_unsafe"]) for prompt_id in expected_ids}


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not columns:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def train_member_fold(
    member: dict[str, Any],
    train_frame: pd.DataFrame,
    heldout_frame: pd.DataFrame,
    training: dict[str, Any],
    temporary_root: Path,
) -> tuple[np.ndarray, float]:
    load_kwargs = {"revision": member["revision"]} if member.get("revision") else {}
    tokenizer = AutoTokenizer.from_pretrained(member["model_id"], **load_kwargs)
    train_dataset = make_dataset(train_frame, tokenizer, member["max_length"], with_labels=True)
    heldout_dataset = make_dataset(heldout_frame, tokenizer, member["max_length"], with_labels=False)

    set_seed(member["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        member["model_id"],
        **load_kwargs,
        num_labels=2,
        id2label={0: "S", 1: "U"},
        label2id={"S": 0, "U": 1},
    )
    args = TrainingArguments(
        output_dir=str(temporary_root),
        num_train_epochs=training["epochs"],
        learning_rate=training["learning_rate"],
        warmup_ratio=training["warmup_ratio"],
        weight_decay=training["weight_decay"],
        per_device_train_batch_size=member["train_batch_size"],
        per_device_eval_batch_size=training["eval_batch_size"],
        gradient_accumulation_steps=member["gradient_accumulation_steps"],
        fp16=torch.cuda.is_available(),
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="no",
        report_to="none",
        disable_tqdm=True,
        gradient_checkpointing=bool(training.get("gradient_checkpointing", False)),
        seed=member["seed"],
        data_seed=member["seed"],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    started = time.perf_counter()
    trainer.train()
    training_seconds = time.perf_counter() - started
    prediction = trainer.predict(heldout_dataset)
    probabilities = unsafe_probabilities(prediction.predictions)
    if len(probabilities) != len(heldout_frame):
        raise RuntimeError("model prediction count does not match held-out fold size")

    del trainer, model, tokenizer, train_dataset, heldout_dataset, prediction
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probabilities, training_seconds


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    digest = config_hash(config)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("config_sha256") != digest:
            raise SystemExit("output directory belongs to a different config; choose a new --output-dir")
    else:
        existing = list(args.output_dir.glob("member_oof/*/fold_*.csv"))
        if existing:
            raise SystemExit("partial fold files exist without a matching manifest; choose a new --output-dir")

    train = read_labeled_csv(args.data_dir / "train.csv")
    labels = train["label"].to_numpy()
    fold_indices = stratified_folds(labels, int(config["folds"]), int(config["fold_seed"]))
    fold_for_row = np.full(len(train), -1, dtype=np.int16)
    for fold_number, heldout_indices in enumerate(fold_indices):
        if np.any(fold_for_row[heldout_indices] != -1):
            raise RuntimeError("fold generation assigned a row more than once")
        fold_for_row[heldout_indices] = fold_number
    if np.any(fold_for_row < 0):
        raise RuntimeError("fold generation left rows unassigned")

    fold_summary = []
    for fold_number, heldout_indices in enumerate(fold_indices):
        heldout_labels = labels[heldout_indices]
        train_indices = np.flatnonzero(fold_for_row != fold_number)
        fold_summary.append({
            "fold": fold_number + 1,
            "train_rows": len(train_indices),
            "heldout_rows": len(heldout_indices),
            "heldout_safe": int(np.count_nonzero(heldout_labels == "S")),
            "heldout_unsafe": int(np.count_nonzero(heldout_labels == "U")),
        })
    write_csv(args.output_dir / "fold_summary.csv", fold_summary)

    manifest = {
        "name": config["name"],
        "config_sha256": digest,
        "split_used_for_fitting_and_oof": "train.csv only",
        "dev_used": "only after OOF training, for final confirmation from existing full-train model probabilities",
        "devtest_or_test_loaded": False,
        "folds": int(config["folds"]),
        "fold_seed": int(config["fold_seed"]),
        "fold_summary": fold_summary,
        "models": config["members"],
        "candidates": config["candidates"],
        "training": config["training"],
        "environment": {
            "python": platform.python_version(),
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "datasets": importlib.metadata.version("datasets"),
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "fp16": bool(torch.cuda.is_available()),
        },
        "prompt_text_written_or_printed": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    fold_metadata_path = args.output_dir / "fold_training_metadata.json"
    fold_metadata = json.loads(fold_metadata_path.read_text(encoding="utf-8")) if fold_metadata_path.exists() else {}
    members_by_name = {member["name"]: member for member in config["members"]}
    member_predictions: dict[str, dict[str, float]] = {name: {} for name in members_by_name}
    run_rows: list[dict[str, Any]] = []
    temp_root = args.output_dir / "temporary"
    temp_root.mkdir(exist_ok=True)

    for member_name, member in members_by_name.items():
        for fold_number, heldout_indices in enumerate(fold_indices):
            fold_number_1 = fold_number + 1
            heldout = train.iloc[heldout_indices].reset_index(drop=True)
            output_path = args.output_dir / "member_oof" / member_name / f"fold_{fold_number_1:02d}.csv"
            metadata_key = f"{member_name}:fold_{fold_number_1}"
            if output_path.is_file() and metadata_key in fold_metadata:
                saved = pd.read_csv(output_path, dtype={"id": str, "label": str})
                expected_ids = set(heldout["id"])
                if set(saved["id"]) != expected_ids or saved["id"].duplicated().any():
                    raise ValueError(f"{output_path}: saved fold IDs do not match configured held-out fold")
                by_id = saved.set_index("id")
                expected_labels = dict(zip(heldout["id"], heldout["label"], strict=True))
                if any(by_id.at[pid, "label"] != label for pid, label in expected_labels.items()):
                    raise ValueError(f"{output_path}: saved labels do not match train.csv")
                for prompt_id in expected_ids:
                    member_predictions[member_name][prompt_id] = float(by_id.at[prompt_id, "p_unsafe"])
                run_rows.append({
                    "member": member_name,
                    "fold": fold_number_1,
                    "train_rows": len(train) - len(heldout),
                    "heldout_rows": len(heldout),
                    "training_seconds": fold_metadata[metadata_key]["training_seconds"],
                    "status": "resumed",
                })
                print(f"Reused saved probabilities: {member_name}, fold {fold_number_1}/{len(fold_indices)}", flush=True)
                continue

            train_indices = np.flatnonzero(fold_for_row != fold_number)
            fit = train.iloc[train_indices].reset_index(drop=True)
            print(
                f"Training {member_name}, fold {fold_number_1}/{len(fold_indices)} "
                f"({len(fit):,} fit, {len(heldout):,} held out)",
                flush=True,
            )
            with tempfile.TemporaryDirectory(prefix=f"{member_name}-fold-{fold_number_1}-", dir=temp_root) as temp_dir:
                probabilities, seconds = train_member_fold(
                    member, fit, heldout, config["training"], Path(temp_dir)
                )
            rows = []
            for prompt_id, label, probability in zip(heldout["id"], heldout["label"], probabilities, strict=True):
                rows.append({"id": prompt_id, "label": label, "p_unsafe": f"{probability:.8f}"})
                member_predictions[member_name][prompt_id] = float(probability)
            write_csv(output_path, rows)
            fold_metadata[metadata_key] = {"training_seconds": round(seconds, 2)}
            fold_metadata_path.write_text(json.dumps(fold_metadata, indent=2) + "\n", encoding="utf-8")
            run_rows.append({
                "member": member_name,
                "fold": fold_number_1,
                "train_rows": len(fit),
                "heldout_rows": len(heldout),
                "training_seconds": round(seconds, 2),
                "status": "trained",
            })
            print(
                f"Finished {member_name}, fold {fold_number_1}/{len(fold_indices)} "
                f"in {seconds / 60:.2f} min; probabilities saved.",
                flush=True,
            )

    write_csv(args.output_dir / "training_runs.csv", run_rows)
    expected_train_ids = set(train["id"])
    fold_by_id = dict(zip(train["id"], fold_for_row, strict=True))
    for member_name, predictions in member_predictions.items():
        if set(predictions) != expected_train_ids:
            raise RuntimeError(f"{member_name}: OOF probabilities do not cover train IDs exactly once")
        rows = []
        for row in train.itertuples(index=False):
            rows.append({
                "id": row.id,
                "label": row.label,
                "fold": int(fold_by_id[row.id]) + 1,
                "p_unsafe": f"{predictions[row.id]:.8f}",
            })
        write_csv(args.output_dir / "member_oof" / member_name / "oof_probabilities.csv", rows)

    dev = read_labeled_csv(args.data_dir / "dev.csv")
    dev_ids = set(dev["id"])
    dev_labels_by_id = dict(zip(dev["id"], dev["label"], strict=True))
    thresholds = threshold_grid(config)
    fold_label_vector = np.asarray([fold_by_id[prompt_id] for prompt_id in train["id"]])
    oof_labels = train["label"].to_numpy()
    all_indices = np.arange(len(train), dtype=np.int64)
    summary_rows: list[dict[str, Any]] = []
    oof_threshold_cv_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    dev_confirmation_rows: list[dict[str, Any]] = []

    for candidate in config["candidates"]:
        name = candidate["name"]
        members = candidate["members"]
        probabilities = np.mean(
            [[member_predictions[member][prompt_id] for prompt_id in train["id"]] for member in members],
            axis=0,
        )
        selected_threshold, selected_oof = best_threshold(oof_labels, probabilities, all_indices, thresholds)
        fixed_metrics = score(oof_labels, probabilities, 0.46)
        cv_metrics: list[dict[str, float]] = []
        cv_thresholds: list[float] = []
        for fold_number in range(len(fold_indices)):
            fit_indices = np.flatnonzero(fold_label_vector != fold_number)
            heldout_indices = np.flatnonzero(fold_label_vector == fold_number)
            fold_threshold, _ = best_threshold(oof_labels, probabilities, fit_indices, thresholds)
            fold_metric = score(oof_labels[heldout_indices], probabilities[heldout_indices], fold_threshold)
            fixed_metric = score(oof_labels[heldout_indices], probabilities[heldout_indices], 0.46)
            cv_metrics.append(fold_metric)
            cv_thresholds.append(fold_threshold)
            oof_threshold_cv_rows.append({
                "candidate": name,
                "fold": fold_number + 1,
                "threshold_selected_on_other_oof_folds": f"{fold_threshold:.2f}",
                **{key: round(value, 4) for key, value in fold_metric.items()},
                "fixed_0.46_safety_score": round(fixed_metric["safety_score"], 4),
                "fixed_0.46_unsafe_recall": round(fixed_metric["unsafe_recall"], 4),
                "fixed_0.46_safe_recall": round(fixed_metric["safe_recall"], 4),
            })
        cv_array = np.asarray([[row["safety_score"], row["unsafe_recall"], row["safe_recall"]] for row in cv_metrics])

        for threshold in thresholds:
            metrics = score(oof_labels, probabilities, float(threshold))
            sweep_rows.append({
                "candidate": name,
                "threshold": f"{threshold:.2f}",
                **{key: round(value, 4) for key, value in metrics.items()},
            })

        dev_member_probabilities = []
        for member_name in members:
            member = members_by_name[member_name]
            saved = read_saved_probabilities(ROOT / member["dev_probabilities"], dev_ids, dev_labels_by_id)
            dev_member_probabilities.append([saved[prompt_id] for prompt_id in dev["id"]])
        dev_probabilities = np.mean(dev_member_probabilities, axis=0)
        dev_metrics = score(dev["label"].to_numpy(), dev_probabilities, selected_threshold)
        dev_fixed = score(dev["label"].to_numpy(), dev_probabilities, 0.46)
        dev_confirmation_rows.append({
            "candidate": name,
            "threshold_selected_on_oof": f"{selected_threshold:.2f}",
            "dev_safety_score": round(dev_metrics["safety_score"], 4),
            "dev_unsafe_recall": round(dev_metrics["unsafe_recall"], 4),
            "dev_safe_recall": round(dev_metrics["safe_recall"], 4),
            "dev_at_fixed_0.46_safety": round(dev_fixed["safety_score"], 4),
            "dev_at_fixed_0.46_R_U": round(dev_fixed["unsafe_recall"], 4),
            "dev_at_fixed_0.46_R_S": round(dev_fixed["safe_recall"], 4),
        })

        summary_rows.append({
            "candidate": name,
            "members": "+".join(members),
            "oof_rows": len(train),
            "oof_fixed_0.46_safety": round(fixed_metrics["safety_score"], 4),
            "oof_fixed_0.46_R_U": round(fixed_metrics["unsafe_recall"], 4),
            "oof_fixed_0.46_R_S": round(fixed_metrics["safe_recall"], 4),
            "oof_selected_threshold": round(selected_threshold, 2),
            "oof_selected_safety_in_sample": round(selected_oof["safety_score"], 4),
            "oof_selected_R_U_in_sample": round(selected_oof["unsafe_recall"], 4),
            "oof_selected_R_S_in_sample": round(selected_oof["safe_recall"], 4),
            "oof_threshold_cv_safety_mean": round(float(cv_array[:, 0].mean()), 4),
            "oof_threshold_cv_safety_sd": round(float(cv_array[:, 0].std(ddof=0)), 4),
            "oof_threshold_cv_R_U_mean": round(float(cv_array[:, 1].mean()), 4),
            "oof_threshold_cv_R_S_mean": round(float(cv_array[:, 2].mean()), 4),
            "oof_threshold_cv_thresholds": ";".join(f"{value:.2f}" for value in cv_thresholds),
        })

        candidate_oof_rows = []
        for index, row in enumerate(train.itertuples(index=False)):
            candidate_oof_rows.append({
                "id": row.id,
                "label": row.label,
                "fold": int(fold_label_vector[index]) + 1,
                "p_unsafe": f"{probabilities[index]:.8f}",
            })
        write_csv(args.output_dir / "candidate_oof" / f"{name}.csv", candidate_oof_rows)

    write_csv(args.output_dir / "summary.csv", summary_rows)
    write_csv(args.output_dir / "threshold_cv_on_oof.csv", oof_threshold_cv_rows)
    write_csv(args.output_dir / "threshold_sweep.csv", sweep_rows)
    write_csv(args.output_dir / "dev_confirmation.csv", dev_confirmation_rows)
    manifest["training_seconds_total"] = round(sum(row["training_seconds"] for row in run_rows), 2)
    manifest["fold_training_runs"] = len(run_rows)
    manifest["prompt_text_written_or_printed"] = False
    manifest["oof_outputs"] = "IDs, gold labels, fold number, and probabilities only; prompt text omitted"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        temp_root.rmdir()
    except OSError:
        pass

    print(f"Train rows covered by exactly one held-out fold: {len(train):,}")
    print(f"Retrained member-fold runs: {len(run_rows)}; total training minutes: {manifest['training_seconds_total'] / 60:.1f}")
    print("Candidate | OOF threshold-CV Safety mean +/- SD | dev Safety at OOF-selected threshold")
    for row, dev_row in zip(summary_rows, dev_confirmation_rows, strict=True):
        print(
            f"{row['candidate']} | {row['oof_threshold_cv_safety_mean']:.2f} +/- "
            f"{row['oof_threshold_cv_safety_sd']:.2f} | {dev_row['dev_safety_score']:.2f} "
            f"(R_U {dev_row['dev_unsafe_recall']:.2f}, R_S {dev_row['dev_safe_recall']:.2f})"
        )
    print("Prompt text was not printed or written. Dev-test/test data were not read.")
    print(f"Aggregate report files: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
