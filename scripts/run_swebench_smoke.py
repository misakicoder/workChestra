from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

from workchestra.agents.profiles import builtin_profiles
from workchestra.agents.runtime import AgentRuntime
from workchestra.core.models import Task
from workchestra.llm.openai_compatible import OpenAICompatibleProvider
from workchestra.sandbox import DockerCommandSandbox, LocalSandbox, SandboxPolicy
from workchestra.skills import LoadSkillTool, SkillRegistry, SkillRuntime
from workchestra.tools.local import local_tools
from workchestra.tools.registry import ToolRegistry


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_SKILLS = PROJECT_ROOT / "skills"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


async def _run_task(
    instance: dict,
    repo: Path,
    *,
    max_iterations: int,
    max_total_tool_calls: int,
    repair_passes: int,
    containerized_tests: bool,
) -> dict:
    expected_commit = instance["base_commit"]
    actual_commit = _git(repo, "rev-parse", "HEAD").strip()
    if actual_commit != expected_commit:
        raise RuntimeError(
            f"{instance['instance_id']}: expected {expected_commit}, got {actual_commit}"
        )
    if _git(repo, "status", "--porcelain").strip():
        raise RuntimeError(f"{instance['instance_id']}: benchmark checkout is not clean")

    skill_runtime = SkillRuntime(SkillRegistry.discover(BUILTIN_SKILLS))
    policy = SandboxPolicy(
        root=repo,
        allowed_commands=["python", "python3", "pytest", "git", "go", "npm"],
        timeout=60,
        max_output_bytes=1_000_000,
    )
    sandbox = (
        DockerCommandSandbox(policy, instance["image"])
        if containerized_tests
        else LocalSandbox(policy)
    )
    tools = ToolRegistry([LoadSkillTool(skill_runtime), *local_tools(sandbox)])
    def make_runtime() -> AgentRuntime:
        return AgentRuntime(
            OpenAICompatibleProvider.from_deepseek_env(),
            builtin_profiles(),
            tools,
            skills=skill_runtime,
            max_iterations=max_iterations,
            max_total_tool_calls=max_total_tool_calls,
            completion_required_tool_groups={
                "production change": {"apply_patch", "write_file"},
                "successful validation": {"run_command"},
            },
            zero_exit_required_tools={"run_command"},
            completion_invalidation_tools={"apply_patch", "write_file"},
            completion_reserve_tool_calls=min(6, max_total_tool_calls),
        )

    primary_objective = (
        "Resolve this SWE-bench issue in the repository at its checked-out base commit. "
        "Work through four explicit stages: (1) state a concrete root-cause hypothesis "
        "grounded in the implementation and one caller or analogous path; (2) identify "
        "the behavioral invariants and boundary cases the fix must preserve; (3) make "
        "the smallest production-code fix; (4) run a focused test or direct reproduction "
        "and re-read the final diff. Completion requires a non-empty production change "
        "and at least one validation command with exit code 0. Do not edit tests and do "
        "not use or search for the reference patch.\n\nIssue:\n"
        + instance["problem_statement"]
    )
    async def execute_pass(objective: str, pass_number: int) -> dict:
        task = Task(
            id=f"fix-{pass_number}",
            run_id=instance["instance_id"],
            title=f"Resolve {instance['instance_id']} (pass {pass_number})",
            objective=objective,
            assignee="coding",
            workspace_path=".",
            expected_output="A concise summary of the patch and test evidence.",
        )
        try:
            result = await make_runtime().execute(task, pass_number)
            return {
                "status": "completed",
                "summary": result.output,
                "metadata": result.metadata,
                "error": None,
            }
        except Exception as exc:
            return {
                "status": "agent_error",
                "summary": "",
                "metadata": {},
                "error": f"{type(exc).__name__}: {exc}",
            }

    started = time.monotonic()
    attempts = [await execute_pass(primary_objective, 1)]
    for repair_index in range(repair_passes):
        current_patch = _git(repo, "diff", "--binary")
        prior_summary = attempts[-1]["summary"]
        repair_objective = (
            "Perform an independent repair review of the current workspace for this "
            "SWE-bench issue. Do not assume the earlier attempt is correct. Re-read the "
            "changed function in context, inspect relevant callers and analogous code, "
            "look for missing branches and regressions, then modify the production code "
            "as needed. Run focused tests or direct reproductions when possible. If the "
            "current diff is empty, implement the smallest justified fix now. Do not edit "
            "tests and do not use or search for the reference patch.\n\nIssue:\n"
            + instance["problem_statement"]
            + "\n\nEarlier summary:\n"
            + (prior_summary or "The earlier attempt did not return a usable summary.")[:6000]
            + "\n\nCurrent production diff:\n"
            + (current_patch or "(empty)")[:12000]
        )
        attempts.append(await execute_pass(repair_objective, repair_index + 2))

    final_attempt = attempts[-1]
    status = final_attempt["status"]
    summary = final_attempt["summary"]
    result_metadata = final_attempt["metadata"]
    error = final_attempt["error"]
    patch = _git(repo, "diff", "--binary")
    requirements = result_metadata.get("completion_requirements", {})
    completion_gate = {
        "non_empty_patch": bool(patch.strip()),
        "production_change_tool": requirements.get("production change", False),
        "successful_validation": requirements.get("successful validation", False),
    }
    if status == "completed" and not all(completion_gate.values()):
        status = "incomplete"
        error = "Completion gate rejected the result: " + ", ".join(
            name for name, passed in completion_gate.items() if not passed
        )
    return {
        "instance_id": instance["instance_id"],
        "model_name_or_path": "deepseek-chat+workchestra-coding-agent",
        "model_patch": patch,
        "agent_status": status,
        "agent_summary": summary,
        "agent_metadata": result_metadata,
        "error": error,
        "completion_gate": completion_gate,
        "attempts": attempts,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "changed_files": [
            line for line in _git(repo, "diff", "--name-only").splitlines() if line
        ],
    }


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the current Workchestra Coding Agent on prepared SWE-bench checkouts."
    )
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--repos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-iterations", type=int, default=16)
    parser.add_argument("--max-total-tool-calls", type=int, default=24)
    parser.add_argument(
        "--repair-passes", type=int, default=0,
        help="Run independent patch-review passes after the primary attempt.",
    )
    parser.add_argument(
        "--containerized-tests", action="store_true",
        help="Execute run_command in each instance's official Docker image.",
    )
    parser.add_argument(
        "--instance", action="append",
        help="Run only the selected instance ID; may be repeated.",
    )
    args = parser.parse_args()

    instances = json.loads(args.tasks.read_text(encoding="utf-8"))
    if args.instance:
        selected = set(args.instance)
        instances = [
            item for item in instances if item["instance_id"] in selected
        ]
        missing = selected - {item["instance_id"] for item in instances}
        if missing:
            raise SystemExit(f"Unknown instance IDs: {', '.join(sorted(missing))}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for instance in instances:
        repo = args.repos / instance["instance_id"]
        print(f"Running {instance['instance_id']}...", flush=True)
        result = await _run_task(
            instance,
            repo,
            max_iterations=args.max_iterations,
            max_total_tool_calls=args.max_total_tool_calls,
            repair_passes=args.repair_passes,
            containerized_tests=args.containerized_tests,
        )
        results.append(result)
        print(
            f"  {result['agent_status']} · {result['elapsed_seconds']}s · "
            f"{len(result['model_patch'])} patch chars",
            flush=True,
        )
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    predictions = args.output.with_suffix(".jsonl")
    predictions.write_text(
        "".join(json.dumps({
            "instance_id": item["instance_id"],
            "model_name_or_path": item["model_name_or_path"],
            "model_patch": item["model_patch"],
        }, ensure_ascii=False) + "\n" for item in results),
        encoding="utf-8",
    )
    print(f"Predictions: {predictions}")


if __name__ == "__main__":
    asyncio.run(main())
