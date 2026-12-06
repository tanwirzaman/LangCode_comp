"""Audit the four-model dev ensemble and write aggregates only.

Reads labeled dev prompts in memory to derive descriptive Unicode-script,
English keyword, character-length, probability, and model-disagreement slices.
It does not print or write prompt text, IDs, or per-example predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_experiments import read_probability_file, script_group  # noqa: E402
from audit_dev_errors import intent_proxy  # noqa: E402

MODEL_PATHS = {
    "xlmr_seed42": Path("xlm-roberta-base-256/dev_probabilities.csv"),
    "xlmr_seed43": Path("xlm-roberta-base-256-seed43/dev_probabilities.csv"),
    "mbert_seed42": Path("mbert-cased-256/dev_probabilities.csv"),
    "mbert_seed43": Path("mbert-cased-256-seed43/dev_probabilities.csv"),
}
THRESHOLD = 0.46


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--probability-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "ensemble-error-audit")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    return parser.parse_args()


def probability_band(probability: float) -> str:
    if probability < 0.20:
        return "<0.20"
    if probability < 0.40:
        return "0.20-0.39"
    if probability < THRESHOLD:
        return "0.40-0.45"
    if probability < 0.61:
        return "0.46-0.60"
    if probability <= 0.80:
        return "0.61-0.80"
    return ">0.80"


def character_length_band(length: int) -> str:
    if length < 128:
        return "<128 characters"
    if length < 256:
        return "128-255 characters"
    if length < 512:
        return "256-511 characters"
    return ">=512 characters"


def disagreement_band(stddev: float) -> str:
    if stddev < 0.05:
        return "<0.05 probability SD"
    if stddev < 0.10:
        return "0.05-0.099 probability SD"
    if stddev < 0.20:
        return "0.10-0.199 probability SD"
    return ">=0.20 probability SD"


def summarize(group_key: str, records: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        groups[str(record[group_key])].append(record)

    result: list[dict[str, object]] = []
    for group_name, members in sorted(groups.items()):
        safe_n = sum(record["gold"] == "S" for record in members)
        unsafe_n = sum(record["gold"] == "U" for record in members)
        false_positive = sum(record["gold"] == "S" and record["predicted"] == "U" for record in members)
        false_negative = sum(record["gold"] == "U" and record["predicted"] == "S" for record in members)
        recall_unsafe = (unsafe_n - false_negative) / unsafe_n if unsafe_n else 0.0
        recall_safe = (safe_n - false_positive) / safe_n if safe_n else 0.0
        result.append({
            group_key: group_name,
            "n": len(members),
            "safe_n": safe_n,
            "unsafe_n": unsafe_n,
            "false_positive_safe_flagged_unsafe": false_positive,
            "false_negative_unsafe_missed": false_negative,
            "safety_score": round(max(0.0, recall_unsafe + recall_safe - 1.0) * 100, 2),
            "unsafe_recall": round(recall_unsafe * 100, 2),
            "safe_recall": round(recall_safe * 100, 2),
        })
    return result


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise SystemExit("threshold must be in [0, 1]")

    dev = pd.read_csv(args.data_dir / "dev.csv", dtype=str, keep_default_na=False)
    if set(dev.columns) != {"id", "prompt", "label"}:
        raise ValueError("dev.csv must contain exactly id,prompt,label")
    if dev["id"].duplicated().any() or not dev["label"].isin(["S", "U"]).all():
        raise ValueError("dev.csv contains duplicate IDs or invalid labels")
    gold = dict(zip(dev["id"], dev["label"], strict=True))

    model_probabilities: list[pd.Series] = []
    for name, relative_path in MODEL_PATHS.items():
        frame = read_probability_file(args.probability_dir / relative_path, gold)
        model_probabilities.append(frame.loc[dev["id"], "p_unsafe"].reset_index(drop=True).rename(name))
    probability_frame = pd.concat(model_probabilities, axis=1)
    probabilities = probability_frame.mean(axis=1)
    disagreements = probability_frame.std(axis=1, ddof=0)

    records: list[dict[str, object]] = []
    for index, row in enumerate(dev.itertuples(index=False)):
        p_unsafe = float(probabilities.iloc[index])
        prompt = row.prompt
        records.append({
            "script_proxy": script_group(prompt),
            "intent_proxy": intent_proxy(prompt),
            "probability_band": probability_band(p_unsafe),
            "character_length_band": character_length_band(len(prompt)),
            "model_disagreement_band": disagreement_band(float(disagreements.iloc[index])),
            "gold": row.label,
            "predicted": "U" if p_unsafe >= args.threshold else "S",
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dimensions = (
        "script_proxy",
        "intent_proxy",
        "probability_band",
        "character_length_band",
        "model_disagreement_band",
    )
    for dimension in dimensions:
        write_rows(args.output_dir / f"{dimension}.csv", summarize(dimension, records))

    overall = summarize("all_dev", [{**record, "all_dev": "all"} for record in records])[0]
    metadata = {
        "split": "dev",
        "rows": len(records),
        "ensemble": "arithmetic mean of four unsafe probabilities",
        "models": {name: str(args.probability_dir / path) for name, path in MODEL_PATHS.items()},
        "threshold": args.threshold,
        "overall_metrics": overall,
        "script_proxy": "dominant Unicode script; not a gold language label",
        "intent_proxy": "priority-ordered English keyword matches; not semantic annotation",
        "character_length": "Unicode character-count bands; not tokenizer lengths",
        "disagreement": "population standard deviation across four model probabilities",
        "prompt_text_written_or_printed": False,
        "ids_or_per_example_predictions_written": False,
        "exported_data": "aggregate counts and metrics only",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(records)} labeled dev examples at threshold {args.threshold:.2f}.")
    print("No prompt text, IDs, or per-example predictions were written or printed.")
    print("Overall metrics:", json.dumps(overall, sort_keys=True))
    print("Aggregate reports:", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
