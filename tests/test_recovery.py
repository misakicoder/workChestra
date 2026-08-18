import asyncio

from workchestra.core.models import Plan, RunStatus, TaskPlan, TaskStatus
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.runtime.dispatcher import Dispatcher
from workchestra.runtime.worker import MockWorker
from workchestra.service import WorkchestraService
from workchestra.workspace import WorkspaceManager


def recovery_plan() -> Plan:
    return Plan(tasks=[
        TaskPlan(id="A", title="A", objective="A"),
        TaskPlan(id="B", title="B", objective="B", dependencies=["A"]),
    ])


def create_crashed_run(tmp_path) -> SQLiteTaskRepository:
    repository = SQLiteTaskRepository(tmp_path / ".workchestra" / "state.db")
    plan = recovery_plan()
    repository.create_run("run_crash", "recovery test", plan)
    WorkspaceManager().create_run("run_crash", "recovery test", plan)
    repository.set_run_status("run_crash", RunStatus.RUNNING)
    repository.set_ready("run_crash", "A")
    first = repository.claim("run_crash", "A")
    assert first is not None
    repository.succeed(first, "A already completed")
    repository.set_ready("run_crash", "B")
    assert repository.claim("run_crash", "B") is not None
    return repository


def test_resume_skips_success_and_reexecutes_abandoned_task(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    create_crashed_run(tmp_path)

    reloaded = SQLiteTaskRepository(tmp_path / ".workchestra" / "state.db")
    worker = MockWorker()
    status, report = asyncio.run(
        WorkchestraService(reloaded).resume("run_crash", worker)
    )

    assert status is RunStatus.SUCCEEDED
    assert report.abandoned_tasks == ["B"]
    assert worker.calls["A"] == 0
    assert worker.calls["B"] == 1
    runs = reloaded.list_task_runs("run_crash", "B")
    assert [run.attempt for run in runs] == [1, 2]
    assert runs[0].error_type == "AbandonedExecution"
    assert runs[1].status is TaskStatus.SUCCEEDED
    assert reloaded.get_task("run_crash", "B").retry_count == 0
    assert any(
        checkpoint.reason == "ABANDONED_EXECUTION_RECOVERED"
        for checkpoint in reloaded.list_checkpoints("run_crash")
    )


def test_resuming_completed_run_does_not_execute_worker(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repository = SQLiteTaskRepository(tmp_path / ".workchestra" / "state.db")
    service = WorkchestraService(repository)
    run_id, status = asyncio.run(service.execute("done", recovery_plan(), MockWorker()))
    assert status is RunStatus.SUCCEEDED
    replacement = MockWorker()

    resumed, report = asyncio.run(service.resume(run_id, replacement))

    assert resumed is RunStatus.SUCCEEDED
    assert report.abandoned_tasks == []
    assert replacement.calls == {}


def test_cooperative_abandon_returns_ready_without_retry_charge(tmp_path) -> None:
    repository = SQLiteTaskRepository(tmp_path / "state.db")
    plan = Plan(tasks=[TaskPlan(id="A", title="A", objective="A")])
    repository.create_run("run_1", "cancel", plan)
    repository.set_ready("run_1", "A")
    first = repository.claim("run_1", "A")
    assert first is not None

    repository.abandon(first, "Ctrl+C")
    second = repository.claim("run_1", "A")

    assert second is not None
    assert second.attempt == 2
    assert repository.get_task("run_1", "A").retry_count == 0


def test_dispatcher_cancellation_persists_resumable_state(tmp_path) -> None:
    class SlowWorker:
        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def execute(self, task, attempt):
            self.started.set()
            await asyncio.Event().wait()

    async def cancel_running_dispatcher(repository, plan, worker) -> None:
        execution = asyncio.create_task(
            Dispatcher(repository, worker).run("run_cancel", plan)
        )
        await worker.started.wait()
        execution.cancel()
        try:
            await execution
        except asyncio.CancelledError:
            pass

    repository = SQLiteTaskRepository(tmp_path / "state.db")
    plan = Plan(tasks=[TaskPlan(id="A", title="A", objective="A")])
    repository.create_run("run_cancel", "cancel", plan)
    asyncio.run(cancel_running_dispatcher(repository, plan, SlowWorker()))

    assert repository.get_run_status("run_cancel") is RunStatus.CANCELLED
    assert repository.get_task("run_cancel", "A").status is TaskStatus.READY
    run = repository.list_task_runs("run_cancel", "A")[0]
    assert run.error_type == "CancelledExecution"
    assert repository.get_task("run_cancel", "A").retry_count == 0
