from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a local SWE-bench run.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--agent-results", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    runs = {
        item["instance_id"]: item
        for item in json.loads(args.agent_results.read_text(encoding="utf-8"))
    }
    evaluations = {
        item["instance_id"]: item
        for item in json.loads(args.evaluation.read_text(encoding="utf-8"))
    }
    rows = []
    for task in tasks:
        run = runs[task["instance_id"]]
        evaluation = evaluations[task["instance_id"]]
        rows.append({
            "instance_id": task["instance_id"],
            "repo": task["repo"],
            "difficulty": task["difficulty"],
            "resolved": evaluation["resolved"],
            "infra_failure": evaluation.get("infra_failure", False),
            "agent_status": run["agent_status"],
            "patch_characters": len(run["model_patch"]),
            "elapsed_seconds": run["elapsed_seconds"],
        })

    resolved = sum(row["resolved"] for row in rows)
    infrastructure_failures = sum(row["infra_failure"] for row in rows)
    scorable = len(rows) - infrastructure_failures
    summary = {
        "total": len(rows),
        "resolved": resolved,
        "score_percent": round(100 * resolved / len(rows), 1),
        "infrastructure_failures": infrastructure_failures,
        "scorable_total": scorable,
        "scorable_score_percent": round(100 * resolved / scorable, 1) if scorable else None,
        "empty_patches": sum(row["patch_characters"] == 0 for row in rows),
        "agent_errors": sum(row["agent_status"] != "completed" for row in rows),
        "by_repo": dict(Counter(
            row["repo"] for row in rows if row["resolved"]
        )),
        "rows": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output / "failed_tasks.json").write_text(
        json.dumps(
            [task for task in tasks if not evaluations[task["instance_id"]]["resolved"]],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({key: summary[key] for key in (
        "total", "resolved", "score_percent", "infrastructure_failures",
        "scorable_total", "scorable_score_percent", "empty_patches", "agent_errors"
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
