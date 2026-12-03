"""Create a small train-only, label-preserving script-proxy oversample.

The augmentation repeats selected original train rows; it does not transform
or generate prompt content. The dev analysis motivates the selected proxies,
but this script reads only train.csv. It writes prompt-bearing data only under
the Git-ignored outputs/ folder and writes a local ID/label provenance manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_experiments import script_group  # noqa: E402

TARGET_GROUPS = ("Arabic", "Hebrew", "Tamil", "Korean Hangul")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=ROOT / "data" / "raw" / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "training-augmentation")
    parser.add_argument("--fraction", type=float, default=0.10, help="extra rows per selected script and class")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.train_csv.name.casefold() != "train.csv":
        parser.error("the input must be train.csv; dev/dev-test/test may not be used")
    if not 0.0 < args.fraction <= 0.5:
        parser.error("fraction must be in (0, 0.5]")

    train = pd.read_csv(args.train_csv, dtype=str, keep_default_na=False)
    if list(train.columns) != ["id", "prompt", "label"]:
        raise ValueError("train.csv must have columns id,prompt,label")
    if train["id"].duplicated().any() or not train["label"].isin(["S", "U"]).all():
        raise ValueError("train.csv must have unique IDs and labels S/U before augmentation")
    train = train.copy()
    train["script_proxy"] = train["prompt"].map(script_group)
    if not set(TARGET_GROUPS).issubset(set(train["script_proxy"])):
        raise ValueError("one or more selected script proxies are absent from train.csv")

    rng = random.Random(args.seed)
    duplicate_indices: list[int] = []
    manifest: list[dict[str, object]] = []
    strata_counts: dict[str, dict[str, int]] = {}
    for group in TARGET_GROUPS:
        strata_counts[group] = {}
        for label in ("S", "U"):
            indices = train.index[(train["script_proxy"] == group) & (train["label"] == label)].tolist()
            count = max(1, int(len(indices) * args.fraction)) if indices else 0
            selected = sorted(rng.sample(indices, count)) if count else []
            strata_counts[group][label] = len(indices)
            duplicate_indices.extend(selected)
            for index in selected:
                manifest.append({
                    "source_split": "train",
                    "source_id": train.at[index, "id"],
                    "script_proxy": group,
                    "label": label,
                    "operation": "repeat_original_row_once",
                })

    augmented = pd.concat([train[["id", "prompt", "label"]], train.loc[duplicate_indices, ["id", "prompt", "label"]]], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    augmented_path = args.output_dir / "train_augmented.csv"
    augmented.to_csv(augmented_path, index=False, encoding="utf-8", lineterminator="\n")
    manifest_path = args.output_dir / "augmentation_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_split", "source_id", "script_proxy", "label", "operation"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)
    metadata = {
        "source_split": "train",
        "source_file": str(args.train_csv),
        "original_rows": len(train),
        "added_rows": len(duplicate_indices),
        "augmented_rows": len(augmented),
        "fraction_per_selected_script_and_label": args.fraction,
        "selection_seed": args.seed,
        "selected_script_proxies": list(TARGET_GROUPS),
        "group_label_source_counts": strata_counts,
        "operation": "repeat a deterministic random subset of existing labeled train rows once; prompt and label unchanged",
        "external_sources_used": False,
        "dev_examples_used_for_training": False,
        "prompt_text_exported": False,
        "prompt_bearing_file_is_git_ignored": True,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    added_counts = Counter(row["script_proxy"] for row in manifest)
    print(f"Train rows: {len(train)}; added repeats: {len(duplicate_indices)}; total: {len(augmented)}")
    print("Added by script proxy:", dict(added_counts))
    print(f"Augmented train file: {augmented_path}")
    print(f"Provenance manifest (IDs/labels only): {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
