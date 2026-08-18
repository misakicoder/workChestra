import asyncio
import json

import pytest

from workchestra.agents.lead import LeadAgent
from workchestra.agents.profiles import builtin_profiles
from workchestra.core.models import Plan, RunStatus, TaskPlan, TaskStatus
from workchestra.llm.mock import MockLLMProvider
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.runtime.dispatcher import Dispatcher
from workchestra.runtime.replan import (
    AddDependency,
    AddTask,
    ReplanManager,
    ReplanPatch,
    UpdateObjective,
)
from workchestra.runtime.worker import MockWorker
from workchestra.service import WorkchestraService


def base_plan() -> Plan:
    return Plan(tasks=[
        TaskPlan(id="A", title="Prepare", objective="prepare"),
        TaskPlan(id="B", title="Process", objective="process", dependencies=["A"]),
    ])


def fail_b(repository: SQLiteTaskRepository) -> None:
    repository.set_run_status("run_1", RunStatus.RUNNING)
    repository.set_ready("run_1", "A")
    a_run = repository.claim("run_1", "A")
    repository.succeed(a_run, "prepared")
    repository.set_ready("run_1", "B")
    b_run = repository.claim("run_1", "B")
    repository.fail(b_run, RuntimeError("missing input data"))


def test_incremental_replan_adds_prerequisite_and_never_repeats_success(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repository = SQLiteTaskRepository(tmp_path / "state.db")
    repository.create_run("run_1", "process data", base_plan())
    fail_b(repository)
    patch = ReplanPatch(operations=[
        AddTask(type="add_task", task=TaskPlan(
            id="X", title="Fetch data", objective="fetch missing input",
            dependencies=["A"],
        )),
        AddDependency(type="add_dependency", task_id="B", dependency_id="X"),
    ])

    plan = ReplanManager(repository).apply("run_1", patch)
    worker = MockWorker()
    status = asyncio.run(Dispatcher(repository, worker).run("run_1", plan))

    assert status is RunStatus.SUCCEEDED
    assert repository.get_task("run_1", "A").status is TaskStatus.SUCCEEDED
    assert worker.calls["A"] == 0
    assert worker.calls["X"] == 1
    assert worker.calls["B"] == 1
    assert repository.get_task("run_1", "B").dependencies == ["A", "X"]
    assert any(event.event_type == "REPLAN_APPLIED" for event in repository.list_trace("run_1"))


def test_cycle_replan_is_rejected_without_database_mutation(tmp_path) -> None:
    repository = SQLiteTaskRepository(tmp_path / "state.db")
    repository.create_run("run_1", "test", base_plan())
    before = repository.load_plan("run_1")
    patch = ReplanPatch(operations=[
        AddDependency(type="add_dependency", task_id="A", dependency_id="B")
    ])

    with pytest.raises(ValueError, match="cycle detected"):
        ReplanManager(repository).apply("run_1", patch)

    assert repository.load_plan("run_1") == before
    assert not any(event.event_type == "REPLAN_APPLIED" for event in repository.list_trace("run_1"))


def test_succeeded_task_cannot_be_modified_by_replan(tmp_path) -> None:
    repository = SQLiteTaskRepository(tmp_path / "state.db")
    repository.create_run("run_1", "test", base_plan())
    fail_b(repository)
    patch = ReplanPatch(operations=[UpdateObjective(
        type="update_objective", task_id="A", objective="rewrite success"
    )])
    with pytest.raises(ValueError, match="succeeded task"):
        ReplanManager(repository).apply("run_1", patch)


def test_service_uses_lead_replan_then_continues_same_dag(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    plan = base_plan()
    decision = {
        "action": "REPLAN",
        "reason": "Fetch missing data first",
        "patch": {"operations": [
            {
                "type": "add_task",
                "task": {
                    "id": "X", "title": "Fetch data", "objective": "fetch data",
                    "assignee": "general", "dependencies": ["A"], "max_retries": 0,
                },
            },
            {"type": "add_dependency", "task_id": "B", "dependency_id": "X"},
        ]},
    }
    provider = MockLLMProvider([plan.model_dump_json(), json.dumps(decision)])
    lead = LeadAgent(provider, builtin_profiles())
    worker = MockWorker(failures_before_success={"B": 1})
    repository = SQLiteTaskRepository(tmp_path / "state.db")

    run_id, status, final_plan = asyncio.run(
        WorkchestraService(repository).plan_and_execute(
            "process data", lead, worker
        )
    )

    assert status is RunStatus.SUCCEEDED
    assert {task.id for task in final_plan.tasks} == {"A", "B", "X"}
    assert worker.calls == {"A": 1, "B": 2, "X": 1}
    metadata = json.loads(
        (tmp_path / ".workchestra" / "runs" / run_id / "metadata.json").read_text()
    )
    assert {task["id"] for task in metadata["plan"]["tasks"]} == {"A", "B", "X"}
    assert [call.call_type for call in repository.list_llm_calls(run_id)] == [
        "structured_plan", "replan"
    ]
