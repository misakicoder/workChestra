from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_swebench_docker import classify_infrastructure_failure


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit an existing SWE-bench report for pre-test infrastructure failures."
    )
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads(args.evaluation.read_text(encoding="utf-8"))
    audited = []
    for row in rows:
        item = dict(row)
        log_path = args.logs / item["instance_id"] / "test_output.txt"
        output = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
        reason = classify_infrastructure_failure(output, 0)
        if reason:
            item["infra_failure"] = True
            item["infra_failure_reason"] = reason
            item["resolved"] = False
        audited.append(item)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audited, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "total": len(audited),
        "resolved": sum(bool(item["resolved"]) for item in audited),
        "infrastructure_failures": sum(
            bool(item.get("infra_failure")) for item in audited
        ),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
