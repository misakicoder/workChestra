from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd


SAFE_FIELDS = (
    "instance_id",
    "repo",
    "base_commit",
    "version",
    "difficulty",
    "environment_setup_commit",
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
        description="Prepare clean worktrees and gold-free task metadata for SWE-bench."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instance", action="append", required=True)
    args = parser.parse_args()

    frame = pd.read_parquet(args.dataset).set_index("instance_id", drop=False)
    unknown = [value for value in args.instance if value not in frame.index]
    if unknown:
        raise SystemExit(f"Unknown instance IDs: {', '.join(unknown)}")

    args.output = args.output.resolve()
    args.source_repo = args.source_repo.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    repos = args.output / "repos"
    repos.mkdir(exist_ok=True)
    tasks = []
    for instance_id in args.instance:
        row = frame.loc[instance_id]
        target = repos / instance_id
        if target.exists():
            raise SystemExit(f"Target already exists: {target}")
        subprocess.run(
            [
                "git", "-C", str(args.source_repo), "worktree", "add", "--detach",
                str(target), str(row["base_commit"]),
            ],
            check=True,
        )
        tasks.append({field: _json_value(row[field]) for field in SAFE_FIELDS})

    (args.output / "tasks.json").write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(tasks)} tasks in {args.output}")


if __name__ == "__main__":
    main()
