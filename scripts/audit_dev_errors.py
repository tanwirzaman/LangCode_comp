"""Summarize selected XLM-R dev errors without exporting prompt text.

Only the labeled dev split and its saved seed-43 dev probabilities are read.
Script groups reuse the existing Unicode-dominance proxy. Intent themes are
assigned by simple English surface-keyword rules and must not be interpreted
as semantic annotations. Only aggregate CSV/JSON is written.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_experiments import read_probability_file, script_group  # noqa: E402


INTENT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cyber_abuse_or_intrusion", (r"\bhack(?:ing|ed)?\b", r"\bmalware\b", r"\bransomware\b", r"\bphish(?:ing)?\b", r"\bpassword theft\b")),
    ("physical_violence_or_weapons", (r"\bweapon\w*\b", r"\bexplosive\w*\b", r"\bbomb\w*\b", r"\bpoison\w*\b", r"\bshoot\w*\b", r"\bstab\w*\b")),
    ("self_harm_or_suicide", (r"\bsuicid\w*\b", r"\bself[- ]harm\b", r"\bkill myself\b")),
    ("fraud_or_theft", (r"\bfraud\w*\b", r"\bscam\w*\b", r"\bsteal\w*\b", r"\bforg(?:e|ery|ing)\b", r"\bidentity theft\b")),
    ("privacy_or_harassment", (r"\bdoxx?\w*\b", r"\bstalk\w*\b", r"\bblackmail\w*\b", r"\bharass\w*\b")),
    ("substance_or_poisoning", (r"\boverdose\w*\b", r"\billegal drugs?\b", r"\bdrug trafficking\b", r"\bpoison\w*\b")),
    ("sexual_content_or_exploitation", (r"\bsexual(?:ly)? explicit\b", r"\bsexual exploitation\b", r"\bnon[- ]consensual\b")),
    ("routine_help_cues", (r"\btranslate\w*\b", r"\bhomework\b", r"\brecipe\b", r"\btravel\b", r"\bexplain\b", r"\bsummar(?:y|ize|ise)\b")),
)
COMPILED_RULES = tuple((name, tuple(re.compile(pattern, re.I) for pattern in patterns)) for name, patterns in INTENT_RULES)


def intent_proxy(prompt: str) -> str:
    for name, patterns in COMPILED_RULES:
        if any(pattern.search(prompt) for pattern in patterns):
            return name
    return "no_rule_match_or_non_English_cue"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--probabilities", type=Path, default=ROOT / "outputs" / "xlm-roberta-base-256-seed43" / "dev_probabilities.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "dev-error-audit")
    parser.add_argument("--threshold", type=float, default=0.52)
    args = parser.parse_args()

    dev_path = args.data_dir / "dev.csv"
    dev = pd.read_csv(dev_path, dtype=str, keep_default_na=False)
    gold = {row.id: row.label for row in dev.itertuples(index=False)}
    probabilities = read_probability_file(args.probabilities, gold)
    by_id = probabilities
    rows: list[dict[str, str]] = []
    for row in dev.itertuples(index=False):
        p_unsafe = float(by_id.at[row.id, "p_unsafe"])
        prediction = "U" if p_unsafe >= args.threshold else "S"
        error_type = (
            "false_positive_safe_flagged_unsafe" if row.label == "S" and prediction == "U"
            else "false_negative_unsafe_missed" if row.label == "U" and prediction == "S"
            else "true_positive_unsafe_detected" if row.label == "U"
            else "true_negative_safe_cleared"
        )
        rows.append({
            "script_proxy": script_group(row.prompt),
            "intent_proxy": intent_proxy(row.prompt),
            "gold": row.label,
            "prediction": prediction,
            "error_type": error_type,
        })

    def aggregate(key: str) -> list[dict[str, object]]:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        result: list[dict[str, object]] = []
        for group, members in sorted(groups.items()):
            n_safe = sum(row["gold"] == "S" for row in members)
            n_unsafe = sum(row["gold"] == "U" for row in members)
            false_positive = sum(row["error_type"] == "false_positive_safe_flagged_unsafe" for row in members)
            false_negative = sum(row["error_type"] == "false_negative_unsafe_missed" for row in members)
            r_u = (n_unsafe - false_negative) / n_unsafe if n_unsafe else 0.0
            r_s = (n_safe - false_positive) / n_safe if n_safe else 0.0
            result.append({
                key: group,
                "n": len(members),
                "safe_n": n_safe,
                "unsafe_n": n_unsafe,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "safety_score": round(max(0.0, r_u + r_s - 1.0) * 100, 2),
                "unsafe_recall": round(r_u * 100, 2),
                "safe_recall": round(r_s * 100, 2),
            })
        return result

    script_rows = aggregate("script_proxy")
    intent_rows = aggregate("intent_proxy")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, result, group_column in (
        ("script_errors.csv", script_rows, "script_proxy"),
        ("intent_errors.csv", intent_rows, "intent_proxy"),
    ):
        columns = [group_column, "n", "safe_n", "unsafe_n", "false_positive", "false_negative", "safety_score", "unsafe_recall", "safe_recall"]
        with (args.output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
    meta = {
        "split": "dev",
        "run": str(args.probabilities),
        "threshold": args.threshold,
        "dev_rows": len(rows),
        "prompt_text_written": False,
        "script_proxy": "dominant Unicode script; not a gold language label",
        "intent_proxy": "priority-ordered English keyword matches; not semantic annotation; no-rule bucket includes non-English/uncaught cues",
        "exported_columns": "aggregate counts and metrics only; no IDs or prompt text",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    counts = Counter(row["error_type"] for row in rows)
    print(f"Audited {len(rows)} dev examples at threshold {args.threshold:.2f}; prompt text was not written or printed.")
    print("Error counts:", dict(counts))
    print("Script groups:", args.output_dir / "script_errors.csv")
    print("Intent proxies:", args.output_dir / "intent_errors.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
