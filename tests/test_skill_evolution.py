from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from workchestra.agents.profiles import builtin_profiles
from workchestra.agents.runtime import AgentRuntime
from workchestra.core.models import (
    Artifact,
    Plan,
    SkillInvocationStatus,
    SkillReviewDecision,
    SkillReviewStatus,
    TaskPlan,
    ToolExecutionContext,
)
from workchestra.llm.mock import MockLLMProvider
from workchestra.llm.models import LLMResponse, ToolCall
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.runtime.dispatcher import Dispatcher
from workchestra.skills import (
    LoadSkillTool,
    SkillEvolutionManager,
    SkillEvolutionReviewer,
    SkillRegistry,
    SkillRuntime,
    SkillVersionStore,
)
from workchestra.tools import ToolRegistry


BASE_RESEARCH = """---
name: research
description: Research with evidence.
---

# Research

1. Find relevant evidence.
2. Return a concise synthesis.
"""

BASE_CODE = """---
name: code-review
description: Review and validate code.
---

# Code Review

1. Inspect code.
2. Run tests.
"""

UPDATED_RESEARCH = """---
name: research
description: Research with evidence.
---

# Research

1. Find relevant evidence.
2. Cross-check important claims with a second independent source.
3. Return a concise synthesis.
"""


def review_json(
    decision: str = "KEEP", *, candidate: str | None = None,
    evidence: list[int] | None = None,
) -> str:
    changes = []
    if decision == "UPDATE":
        changes = [{
            "reason": "Repeated samples lacked source cross-checking.",
            "old_instruction": "Find relevant evidence.",
            "new_instruction": "Cross-check important claims.",
            "evidence_invocations": evidence or [2, 4, 7, 9],
        }]
    return json.dumps({
        "decision": decision,
        "summary": "The workflow is stable." if decision == "KEEP" else "Cross-checking is missing.",
        "successful_patterns": ["Concise synthesis"],
        "failure_patterns": ([] if decision == "KEEP" else [{
            "pattern": "Claims were not cross-checked.",
            "evidence_invocations": evidence or [2, 4, 7, 9],
            "root_cause": "The workflow does not ask for cross-checking.",
        }]),
        "proposed_changes": changes,
        "confidence": 0.9,
        "candidate_skill": candidate,
    })


def setup_evolution(
    tmp_path: Path,
    responses: list[str] | None = None,
    *,
    batch_size: int = 10,
):
    skills_root = tmp_path / "skills"
    for folder, content in (("research", BASE_RESEARCH), ("code_review", BASE_CODE)):
        path = skills_root / folder / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(content, encoding="utf-8")
    repository = SQLiteTaskRepository(tmp_path / "state.db")
    runtime = SkillRuntime(SkillRegistry.discover(skills_root))
    provider = MockLLMProvider(responses or [])
    manager = SkillEvolutionManager(
        repository,
        runtime,
        SkillEvolutionReviewer(provider, builtin_profiles()),
        version_store=SkillVersionStore(tmp_path / "evolution"),
        batch_size=batch_size,
    )
    tool = LoadSkillTool(runtime, manager)
    return repository, runtime, provider, manager, tool


def create_attempt(
    repository: SQLiteTaskRepository,
    number: int,
    *,
    agent: str = "research",
):
    run_id = f"run_{number}"
    task_id = f"task_{number}"
    repository.create_run(run_id, f"Goal {number}", Plan(tasks=[TaskPlan(
        id=task_id,
        title=f"Task {number}",
        objective=f"Investigate reusable topic number {number}",
        assignee=agent,
    )]))
    assert repository.set_ready(run_id, task_id)
    task_run = repository.claim(run_id, task_id, worker_id="test", lease_seconds=60)
    assert task_run is not None
    task = repository.get_task(run_id, task_id).model_copy(
        update={"status": "RUNNING"}
    )
    return task, task_run


async def invoke_and_finish(
    repository,
    tool,
    manager,
    number: int,
    *,
    skill_name: str = "research",
    repeat_load: bool = False,
    failure: BaseException | None = None,
    add_artifact: bool = False,
):
    task, task_run = create_attempt(repository, number)
    context = ToolExecutionContext(
        run_id=task.run_id,
        task_id=task.id,
        attempt=task_run.attempt,
        workspace_path=task.workspace_path,
        allowed_skills=[skill_name],
        agent_name=task.assignee,
        task_objective=task.objective,
        input_context={
            "task_objective": task.objective,
            "agent_name": task.assignee,
            "handoff_context": "prior evidence",
            "stage_summary": task.title,
            "relevant_artifacts": [],
        },
    )
    await tool.execute({"name": skill_name}, context)
    if repeat_load:
        await tool.execute({"name": skill_name}, context)
    if add_artifact:
        repository.add_artifact(Artifact(
            id=f"artifact_{number}", run_id=task.run_id, task_id=task.id,
            name="report", type="markdown", path="report.md",
            summary="Cross-checked research report",
        ))
    if failure is None:
        output = f"Final result {number}"
        repository.succeed(task_run, output)
        await manager.on_task_finished(
            task, task_run, status=SkillInvocationStatus.SUCCEEDED, output=output
        )
    else:
        repository.fail(task_run, failure)
        await manager.on_task_finished(
            task, task_run, status=SkillInvocationStatus.FAILED, error=failure
        )


def test_invocation_is_created_only_by_successful_load_and_is_idempotent(tmp_path) -> None:
    repository, runtime, _, manager, tool = setup_evolution(tmp_path)
    task, task_run = create_attempt(repository, 1)
    assert repository.list_skill_invocations() == []

    context = ToolExecutionContext(
        run_id=task.run_id, task_id=task.id, attempt=task_run.attempt,
        workspace_path=task.workspace_path, allowed_skills=["research"],
        agent_name="research", task_objective=task.objective,
    )
    asyncio.run(tool.execute({"name": "research"}, context))
    asyncio.run(tool.execute({"name": "research"}, context))

    calls = repository.list_skill_invocations("research")
    assert len(calls) == 1
    assert calls[0].sequence_no == 1
    assert calls[0].skill_content_hash == hashlib.sha256(
        BASE_RESEARCH.encode("utf-8")
    ).hexdigest()
    assert calls[0].status is SkillInvocationStatus.PENDING


def test_success_and_failure_finalize_output_error_and_summary(tmp_path) -> None:
    repository, _, _, manager, tool = setup_evolution(tmp_path)
    asyncio.run(invoke_and_finish(
        repository, tool, manager, 1, add_artifact=True
    ))
    asyncio.run(invoke_and_finish(
        repository, tool, manager, 2, failure=RuntimeError("provider unavailable")
    ))

    first, second = repository.list_skill_invocations("research")
    assert first.output == "Final result 1"
    assert first.status is SkillInvocationStatus.SUCCEEDED
    assert first.completed_at is not None
    assert first.execution_summary["final_status"] == "SUCCEEDED"
    assert first.execution_summary["artifacts"] == [{
        "name": "report",
        "path": "report.md",
        "summary": "Cross-checked research report",
    }]
    assert second.status is SkillInvocationStatus.FAILED
    assert second.error_type == "RuntimeError"
    assert second.error_message == "provider unavailable"


def test_each_skill_has_an_independent_monotonic_counter(tmp_path) -> None:
    repository, _, _, manager, tool = setup_evolution(tmp_path)
    asyncio.run(invoke_and_finish(repository, tool, manager, 1, skill_name="research"))
    asyncio.run(invoke_and_finish(repository, tool, manager, 2, skill_name="code-review"))
    asyncio.run(invoke_and_finish(repository, tool, manager, 3, skill_name="research"))

    assert [x.sequence_no for x in repository.list_skill_invocations("research")] == [1, 2]
    assert [x.sequence_no for x in repository.list_skill_invocations("code-review")] == [1]


def test_exact_ten_call_batches_trigger_once_and_survive_restart(tmp_path) -> None:
    repository, runtime, provider, manager, tool = setup_evolution(
        tmp_path, [review_json(), review_json()]
    )
    for number in range(1, 10):
        asyncio.run(invoke_and_finish(repository, tool, manager, number))
    assert repository.list_skill_reviews("research") == []

    asyncio.run(invoke_and_finish(repository, tool, manager, 10))
    reviews = repository.list_skill_reviews("research")
    assert len(reviews) == 1
    assert (reviews[0].from_sequence, reviews[0].to_sequence) == (1, 10)
    assert reviews[0].decision is SkillReviewDecision.KEEP
    assert len(provider.calls) == 1

    asyncio.run(invoke_and_finish(repository, tool, manager, 11))
    assert len(repository.list_skill_reviews("research")) == 1
    assert len(provider.calls) == 1

    restarted = SkillEvolutionManager(
        SQLiteTaskRepository(tmp_path / "state.db"), runtime,
        SkillEvolutionReviewer(provider, builtin_profiles()),
        version_store=SkillVersionStore(tmp_path / "evolution"),
    )
    asyncio.run(restarted.review_now("research"))
    assert len(repository.list_skill_reviews("research")) == 1
    assert len(provider.calls) == 1

    for number in range(12, 21):
        asyncio.run(invoke_and_finish(repository, tool, manager, number))
    reviews = repository.list_skill_reviews("research")
    assert [(item.batch_no, item.from_sequence, item.to_sequence) for item in reviews] == [
        (1, 1, 10), (2, 11, 20)
    ]
    assert len(provider.calls) == 2


def test_different_skills_each_trigger_their_own_tenth_call_review(tmp_path) -> None:
    repository, _, provider, manager, tool = setup_evolution(
        tmp_path, [review_json(), review_json()]
    )
    for number in range(1, 11):
        asyncio.run(invoke_and_finish(repository, tool, manager, number, skill_name="research"))
    for number in range(11, 21):
        asyncio.run(invoke_and_finish(repository, tool, manager, number, skill_name="code-review"))
    assert len(repository.list_skill_reviews("research")) == 1
    assert len(repository.list_skill_reviews("code-review")) == 1
    assert len(provider.calls) == 2


def test_concurrent_finalization_cannot_duplicate_a_review(tmp_path) -> None:
    repository, _, provider, manager, tool = setup_evolution(
        tmp_path, [review_json()]
    )

    async def scenario():
        pending = []
        for number in range(1, 11):
            task, task_run = create_attempt(repository, number)
            context = ToolExecutionContext(
                run_id=task.run_id, task_id=task.id, attempt=task_run.attempt,
                workspace_path=task.workspace_path, allowed_skills=["research"],
                agent_name="research", task_objective=task.objective,
            )
            await tool.execute({"name": "research"}, context)
            repository.succeed(task_run, f"result {number}")
            pending.append(manager.on_task_finished(
                task, task_run, status=SkillInvocationStatus.SUCCEEDED,
                output=f"result {number}",
            ))
        await asyncio.gather(*pending)

    asyncio.run(scenario())
    assert len(repository.list_skill_reviews("research")) == 1
    assert len(provider.calls) == 1


def test_keep_does_not_change_skill_and_update_is_archived_and_applied(tmp_path) -> None:
    repository, runtime, _, manager, tool = setup_evolution(
        tmp_path,
        [review_json(), review_json(
            "UPDATE", candidate=UPDATED_RESEARCH, evidence=[1, 2]
        )],
        batch_size=2,
    )
    skill_path = runtime.registry.metadata("research").path
    for number in range(1, 3):
        asyncio.run(invoke_and_finish(repository, tool, manager, number))
    assert skill_path.read_text(encoding="utf-8") == BASE_RESEARCH

    for number in range(3, 5):
        asyncio.run(invoke_and_finish(repository, tool, manager, number))
    assert skill_path.read_text(encoding="utf-8") == UPDATED_RESEARCH
    update = repository.list_skill_reviews("research")[-1]
    assert update.status is SkillReviewStatus.ACCEPTED
    assert update.decision is SkillReviewDecision.UPDATE
    assert update.applied_at is not None
    old_hash = hashlib.sha256(BASE_RESEARCH.encode("utf-8")).hexdigest()
    assert (tmp_path / "evolution/research/versions" / f"{old_hash}.md").exists()
    assert (tmp_path / "evolution/research/reviews/batch_0002.json").exists()


def test_candidate_without_repeated_evidence_is_rejected(tmp_path) -> None:
    repository, runtime, _, manager, tool = setup_evolution(
        tmp_path,
        [review_json("UPDATE", candidate=UPDATED_RESEARCH, evidence=[1])],
        batch_size=2,
    )
    for number in range(1, 3):
        asyncio.run(invoke_and_finish(repository, tool, manager, number))
    review = repository.list_skill_reviews("research")[0]
    assert review.status is SkillReviewStatus.REJECTED
    assert runtime.registry.metadata("research").path.read_text() == BASE_RESEARCH


def test_candidate_with_invalid_frontmatter_is_rejected(tmp_path) -> None:
    invalid = "# Research\n\nCross-check sources.\n"
    repository, runtime, _, manager, tool = setup_evolution(
        tmp_path,
        [review_json("UPDATE", candidate=invalid, evidence=[1, 2])],
        batch_size=2,
    )
    for number in range(1, 3):
        asyncio.run(invoke_and_finish(repository, tool, manager, number))
    review = repository.list_skill_reviews("research")[0]
    assert review.status is SkillReviewStatus.REJECTED
    assert "cannot be loaded" in (review.error_message or "")
    assert runtime.registry.metadata("research").path.read_text() == BASE_RESEARCH


def test_registry_reload_failure_rolls_back_the_original_skill(tmp_path, monkeypatch) -> None:
    repository, runtime, _, manager, tool = setup_evolution(
        tmp_path,
        [review_json(
            "UPDATE", candidate=UPDATED_RESEARCH, evidence=[1, 2]
        )],
        batch_size=2,
    )
    original_discover = SkillRegistry.discover
    calls = 0

    def fail_second_discovery(root="skills"):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("reload failed")
        return original_discover(root)

    monkeypatch.setattr(SkillRegistry, "discover", fail_second_discovery)
    for number in range(1, 3):
        asyncio.run(invoke_and_finish(repository, tool, manager, number))
    review = repository.list_skill_reviews("research")[0]
    assert review.status is SkillReviewStatus.FAILED
    assert runtime.registry.metadata("research").path.read_text() == BASE_RESEARCH


def test_reviewer_failure_is_side_channel_and_task_stays_succeeded(tmp_path) -> None:
    repository, runtime, _, manager, tool = setup_evolution(tmp_path, batch_size=1)
    worker_provider = MockLLMProvider([
        LLMResponse(tool_calls=[ToolCall(
            id="skill", name="load_skill", arguments={"name": "research"}
        )]),
        LLMResponse(content="Task completed normally."),
    ])
    profiles = builtin_profiles()
    worker = AgentRuntime(
        worker_provider,
        profiles,
        ToolRegistry([tool], trace_recorder=repository),
        skills=runtime,
        trace_recorder=repository,
        skill_evolution=manager,
    )
    repository.create_run("run_live", "goal", Plan(tasks=[TaskPlan(
        id="research_task", title="Research", objective="Research a stable topic",
        assignee="research",
    )]))
    status = asyncio.run(Dispatcher(repository, worker).run(
        "run_live", repository.load_plan("run_live")
    ))

    assert str(status) == "SUCCEEDED"
    assert str(repository.get_task("run_live", "research_task").status) == "SUCCEEDED"
    review = repository.list_skill_reviews("research")[0]
    assert review.status is SkillReviewStatus.FAILED
    assert "MockLLMProvider has no scripted response" in (review.error_message or "")
