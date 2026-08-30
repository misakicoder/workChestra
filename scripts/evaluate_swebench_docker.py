from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


def classify_infrastructure_failure(output: str, container_exit_code: int) -> str | None:
    """Return a reason when the harness failed before it could score repository tests."""
    if container_exit_code != 0 and ">>>>> Test Exit Code:" not in output:
        return f"evaluation container exited {container_exit_code} before test reporting"
    setup_markers = (
        "Getting requirements to build editable did not run successfully",
        "No module named 'setuptools.dep_util'",
    )
    collection_markers = (
        "ImportError while loading conftest",
        "astropy.logger.LoggingError",
    )
    if (
        ">>>>> Test Exit Code: 4" in output
        and any(marker in output for marker in setup_markers)
        and any(marker in output for marker in collection_markers)
    ):
        return "dependency installation corrupted the environment before test collection"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate prepared SWE-bench patches with official scripts and grading."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source-repo", type=Path)
    source_group.add_argument(
        "--repos", type=Path,
        help="Directory containing one prepared worktree per instance.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--swebench-root", type=Path, required=True)
    parser.add_argument("--image-override")
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.source_repo:
        args.source_repo = args.source_repo.resolve()
    if args.repos:
        args.repos = args.repos.resolve()

    sys.path.insert(0, str(args.swebench_root.resolve()))
    from swebench.harness.grading import get_eval_report
    from swebench.harness.utils import make_test_spec

    frame = pd.read_parquet(args.dataset).set_index("instance_id", drop=False)
    predictions = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for prediction in predictions:
        instance_id = prediction["instance_id"]
        row = frame.loc[instance_id].to_dict()
        spec = make_test_spec(row)
        image = args.image_override or spec.image
        case_dir = args.output / instance_id
        case_dir.mkdir(exist_ok=True)
        eval_script = case_dir / "eval.sh"
        test_log = case_dir / "test_output.txt"
        eval_script.write_text(spec.eval_script, encoding="utf-8")

        if not prediction.get("model_patch"):
            report = {
                instance_id: {
                    "patch_is_None": False,
                    "patch_exists": False,
                    "patch_successfully_applied": False,
                    "resolved": False,
                    "infra_failure": False,
                }
            }
            elapsed = 0.0
        else:
            repo = case_dir / "repo"
            if not repo.exists():
                source_repo = (
                    args.source_repo
                    if args.source_repo
                    else args.repos / instance_id
                )
                subprocess.run(
                    [
                        "git", "clone", "--no-local", "--no-checkout",
                        str(source_repo), str(repo),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                subprocess.run(
                    ["git", "checkout", "--detach", str(row["base_commit"])],
                    cwd=repo,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                subprocess.run(
                    ["git", "apply", "--binary", "-"],
                    cwd=repo,
                    input=prediction["model_patch"],
                    text=True,
                    check=True,
                )
            repo = repo.resolve()
            started = time.monotonic()
            try:
                completed = subprocess.run(
                    [
                        "docker", "run", "--rm", "--network", "none",
                        "-v", f"{repo}:/testbed",
                        "-v", f"{eval_script.resolve()}:/eval.sh:ro",
                        image, "/bin/bash", "/eval.sh",
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                )
                output = completed.stdout
                container_exit_code = completed.returncode
            except subprocess.TimeoutExpired as error:
                output = error.stdout or ""
                if isinstance(output, bytes):
                    output = output.decode("utf-8", errors="replace")
                output += "\nEvaluation timed out."
                container_exit_code = 124
            elapsed = round(time.monotonic() - started, 3)
            test_log.write_text(output, encoding="utf-8")
            report = get_eval_report(spec, prediction, str(test_log), True)
            infra_reason = classify_infrastructure_failure(
                output, container_exit_code
            )
            if infra_reason:
                report[instance_id]["infra_failure"] = True
                report[instance_id]["resolved"] = False
                report[instance_id]["infra_failure_reason"] = infra_reason

        item = {
            "instance_id": instance_id,
            "image": image,
            "elapsed_seconds": elapsed,
            **report[instance_id],
        }
        results.append(item)
        (args.output / "report.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"{instance_id}: resolved={item['resolved']} "
            f"infra_failure={item['infra_failure']} ({elapsed}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
