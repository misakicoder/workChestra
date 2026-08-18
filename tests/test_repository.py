from concurrent.futures import ThreadPoolExecutor

from workchestra.core.models import Plan, RunStatus, TaskPlan, TaskStatus
from workchestra.persistence.sqlite import SQLiteTaskRepository


def simple_plan(max_retries: int = 0) -> Plan:
    return Plan(tasks=[TaskPlan(
        id="A", title="A", objective="A", max_retries=max_retries
    )])


def test_persistence_survives_repository_recreation(tmp_path) -> None:
    path = tmp_path / "state.db"
    repository = SQLiteTaskRepository(path)
    repository.create_run("run_1", "demo", simple_plan())
    repository.set_run_status("run_1", RunStatus.RUNNING)
    assert repository.set_ready("run_1", "A")
    task_run = repository.claim("run_1", "A")
    assert task_run is not None
    repository.succeed(task_run, "done")

    reloaded = SQLiteTaskRepository(path)
    assert reloaded.get_task("run_1", "A").status is TaskStatus.SUCCEEDED
    assert [event.event_type for event in reloaded.list_trace("run_1")] == [
        "PLAN_CREATED", "RUN_STATUS", "TASK_READY", "TASK_RUNNING", "TASK_SUCCEEDED"
    ]


def test_atomic_claim_has_exactly_one_winner(tmp_path) -> None:
    repository = SQLiteTaskRepository(tmp_path / "claim.db")
    repository.create_run("run_1", "demo", simple_plan())
    repository.set_ready("run_1", "A")

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: repository.claim("run_1", "A"), range(8)))

    assert sum(result is not None for result in results) == 1
    assert repository.get_task("run_1", "A").status is TaskStatus.RUNNING
    assert sum(event.event_type == "TASK_RUNNING" for event in repository.list_trace("run_1")) == 1


def test_invalid_state_transition_is_conditional(tmp_path) -> None:
    repository = SQLiteTaskRepository(tmp_path / "transition.db")
    repository.create_run("run_1", "demo", simple_plan())
    assert repository.claim("run_1", "A") is None
    assert repository.get_task("run_1", "A").status is TaskStatus.TODO
