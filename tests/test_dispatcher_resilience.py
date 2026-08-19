import asyncio
import time

import pytest

from workchestra.core.models import (
    Plan, RunStatus, TaskPlan, TaskStatus, WorkerResult,
)
from workchestra.persistence.sqlite import SQLiteTaskRepository, StaleExecutionError
from workchestra.runtime.dispatcher import Dispatcher, DispatcherConfig


def plan(max_retries: int = 0) -> Plan:
    return Plan(tasks=[TaskPlan(
        id="A", title="A", objective="A", max_retries=max_retries
    )])


def repository(tmp_path, max_retries: int = 0) -> SQLiteTaskRepository:
    repo = SQLiteTaskRepository(tmp_path / "state.db")
    repo.create_run("run_1", "resilience", plan(max_retries))
    repo.set_ready("run_1", "A")
    return repo


def test_expired_attempt_is_abandoned_and_fenced(tmp_path) -> None:
    repo = repository(tmp_path, max_retries=1)
    repo.register_worker("worker-a")
    old = repo.claim("run_1", "A", worker_id="worker-a", lease_seconds=0.01)
    assert old is not None
    time.sleep(0.02)

    assert repo.reap_stale_executions(
        "run_1", worker_timeout_seconds=60, progress_timeout_seconds=60
    ) == ["A"]
    repo.register_worker("worker-b")
    current = repo.claim("run_1", "A", worker_id="worker-b")
    assert current is not None

    with pytest.raises(StaleExecutionError):
        repo.succeed(old, "stale output")
    with pytest.raises(StaleExecutionError):
        repo.assert_can_publish(old)

    repo.succeed(current, "current output")
    runs = repo.list_task_runs("run_1", "A")
    assert runs[0].status is TaskStatus.ABANDONED
    assert runs[1].status is TaskStatus.SUCCEEDED


def test_permanent_error_bypasses_retry_budget(tmp_path) -> None:
    class InvalidWorker:
        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, task, attempt):
            self.calls += 1
            raise ValueError("invalid arguments")

    repo = SQLiteTaskRepository(tmp_path / "state.db")
    repo.create_run("run_1", "permanent", plan(max_retries=5))
    worker = InvalidWorker()

    result = asyncio.run(Dispatcher(repo, worker).run("run_1", plan(5)))

    assert result is RunStatus.FAILED
    assert worker.calls == 1
    assert repo.get_task("run_1", "A").retry_count == 0


def test_progress_watchdog_retries_a_live_but_stalled_worker(tmp_path) -> None:
    class StallOnceWorker:
        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, task, attempt, context):
            self.calls += 1
            if self.calls == 1:
                await asyncio.Event().wait()
            return WorkerResult(output="recovered")

    config = DispatcherConfig(
        lease_seconds=0.2,
        heartbeat_interval=0.01,
        worker_timeout=0.1,
        progress_timeout=0.03,
        watchdog_interval=0.01,
        retry_backoff_base=0,
    )
    repo = SQLiteTaskRepository(tmp_path / "state.db")
    repo.create_run("run_1", "stall", plan(max_retries=1))
    worker = StallOnceWorker()

    result = asyncio.run(
        Dispatcher(repo, worker, config=config).run("run_1", plan(1))
    )

    assert result is RunStatus.SUCCEEDED
    assert worker.calls == 2
    assert repo.list_task_runs("run_1", "A")[0].error_type == "AGENT_STALLED"


def test_operation_deadline_protects_legitimate_long_operation(tmp_path) -> None:
    class LongOperationWorker:
        async def execute(self, task, attempt, context):
            context.progress("compile", timeout_seconds=0.2)
            await asyncio.sleep(0.07)
            return WorkerResult(output="compiled")

    config = DispatcherConfig(
        lease_seconds=0.2,
        heartbeat_interval=0.01,
        worker_timeout=0.1,
        progress_timeout=0.03,
        watchdog_interval=0.01,
    )
    repo = SQLiteTaskRepository(tmp_path / "state.db")
    repo.create_run("run_1", "long operation", plan())

    result = asyncio.run(
        Dispatcher(repo, LongOperationWorker(), config=config).run("run_1", plan())
    )

    assert result is RunStatus.SUCCEEDED
    assert len(repo.list_task_runs("run_1", "A")) == 1
