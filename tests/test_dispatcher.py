import asyncio
import time

from workchestra.core.models import Plan, RunStatus, TaskPlan, TaskStatus
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.runtime.dispatcher import Dispatcher
from workchestra.runtime.worker import MockWorker


def make_plan(*tasks: TaskPlan) -> Plan:
    return Plan(tasks=list(tasks))


def item(task_id: str, dependencies=None, max_retries: int = 0) -> TaskPlan:
    return TaskPlan(
        id=task_id,
        title=task_id,
        objective=task_id,
        dependencies=dependencies or [],
        max_retries=max_retries,
    )


def prepare(tmp_path, plan: Plan):
    repository = SQLiteTaskRepository(tmp_path / "runtime.db")
    repository.create_run("run_1", "test", plan)
    return repository


def test_independent_tasks_run_in_parallel(tmp_path) -> None:
    plan = make_plan(item("A"), item("B"), item("C"))
    repository = prepare(tmp_path, plan)
    worker = MockWorker(delays={"A": 0.15, "B": 0.15, "C": 0.15})

    started = time.monotonic()
    result = asyncio.run(Dispatcher(repository, worker).run("run_1", plan))
    elapsed = time.monotonic() - started

    assert result is RunStatus.SUCCEEDED
    assert elapsed < 0.35
    assert all(task.status is TaskStatus.SUCCEEDED for task in repository.list_tasks("run_1"))


def test_completion_unlocks_task_without_waiting_for_other_branch(tmp_path) -> None:
    # A is a short root that unlocks D; B is an unrelated long root.
    plan = make_plan(item("A"), item("B"), item("D", ["A"]))
    events: list[tuple[str, str, float]] = []
    worker = MockWorker(
        delays={"A": 0.03, "B": 0.20, "D": 0.03},
        on_event=lambda kind, task_id: events.append((kind, task_id, time.monotonic())),
    )
    repository = prepare(tmp_path, plan)

    asyncio.run(Dispatcher(repository, worker).run("run_1", plan))

    event_index = {(kind, task_id): timestamp for kind, task_id, timestamp in events}
    assert event_index[("start", "D")] < event_index[("end", "B")]


def test_failure_is_retried_then_succeeds(tmp_path) -> None:
    plan = make_plan(item("A", max_retries=2))
    repository = prepare(tmp_path, plan)
    worker = MockWorker(failures_before_success={"A": 2})

    result = asyncio.run(Dispatcher(repository, worker).run("run_1", plan))

    task = repository.get_task("run_1", "A")
    assert result is RunStatus.SUCCEEDED
    assert task.status is TaskStatus.SUCCEEDED
    assert task.retry_count == 2
    assert worker.calls["A"] == 3
    assert sum(e.event_type == "TASK_RETRY" for e in repository.list_trace("run_1")) == 2


def test_retry_exhaustion_fails_run_and_blocks_dependent(tmp_path) -> None:
    plan = make_plan(
        item("A", max_retries=1), item("B", ["A"]), item("C", ["B"])
    )
    repository = prepare(tmp_path, plan)
    worker = MockWorker(failures_before_success={"A": 5})

    result = asyncio.run(Dispatcher(repository, worker).run("run_1", plan))

    statuses = {task.id: task.status for task in repository.list_tasks("run_1")}
    assert result is RunStatus.FAILED
    assert statuses == {
        "A": TaskStatus.FAILED,
        "B": TaskStatus.BLOCKED,
        "C": TaskStatus.BLOCKED,
    }
    assert worker.calls["A"] == 2
    assert worker.calls["B"] == 0
    assert worker.calls["C"] == 0


def test_invalid_dag_executes_nothing(tmp_path) -> None:
    plan = make_plan(item("A", ["B"]), item("B", ["A"]))
    repository = prepare(tmp_path, plan)
    worker = MockWorker()

    from workchestra.runtime.dag.graph import CycleDetectedError

    try:
        asyncio.run(Dispatcher(repository, worker).run("run_1", plan))
    except CycleDetectedError:
        pass
    else:
        raise AssertionError("cyclic plan was accepted")

    assert worker.calls == {}
    assert all(task.status is TaskStatus.TODO for task in repository.list_tasks("run_1"))
