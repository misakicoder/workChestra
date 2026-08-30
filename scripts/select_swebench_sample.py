from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


SAFE_FIELDS = (
    "instance_id",
    "repo",
    "base_commit",
    "version",
    "difficulty",
    "environment_setup_commit",
    "image",
    "problem_statement",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
)


def _json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a reproducible random SWE-bench sample without gold patches."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260824)
    args = parser.parse_args()

    frame = pd.read_parquet(args.dataset)
    if args.count < 1 or args.count > len(frame):
        raise SystemExit(f"count must be between 1 and {len(frame)}")
    sample = frame.sample(n=args.count, random_state=args.seed)
    records = [
        {field: _json_value(row[field]) for field in SAFE_FIELDS}
        for _, row in sample.iterrows()
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"seed": args.seed, "count": args.count, "tasks": records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    tasks_output = args.output.with_name("tasks.json")
    tasks_output.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Selected {args.count} tasks with seed {args.seed}: {args.output}")
    print(f"Gold-free runner input: {tasks_output}")


if __name__ == "__main__":
    main()
