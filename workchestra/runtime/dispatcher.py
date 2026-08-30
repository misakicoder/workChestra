from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, Protocol
from uuid import uuid4

from workchestra.core.models import (
    ErrorClassification,
    Plan,
    RunStatus,
    SkillInvocationStatus,
    Task,
    TaskRun,
    TaskStatus,
    WorkerResult,
    utc_now,
)
from workchestra.persistence.repository import TaskRepository
from workchestra.persistence.sqlite import StaleExecutionError
from workchestra.runtime.dag import TaskDAG
from workchestra.runtime.worker import Worker


class TaskResultRecorder(Protocol):
    def record_result(
        self, task: Task, result: WorkerResult, dependent_ids: list[str],
        task_run: TaskRun,
    ): ...


@dataclass(frozen=True)
class DispatcherConfig:
    lease_seconds: float = 30.0
    heartbeat_interval: float = 10.0
    worker_timeout: float = 35.0
    progress_timeout: float = 300.0
    watchdog_interval: float = 0.1
    retry_backoff_base: float = 0.05
    retry_backoff_max: float = 10.0


class ExecutionContext:
    """Capability passed to context-aware workers for reporting real progress."""

    def __init__(self, repository: TaskRepository, task_run: TaskRun) -> None:
        self._repository = repository
        self.task_run = task_run

    def progress(
        self, operation: str | None = None, *, timeout_seconds: float | None = None
    ) -> bool:
        deadline = (
            utc_now() + timedelta(seconds=timeout_seconds)
            if timeout_seconds is not None else None
        )
        return self._repository.report_progress(
            self.task_run, operation=operation, operation_deadline=deadline
        )

    def operation_finished(self) -> bool:
        return self._repository.report_progress(self.task_run)


@dataclass
class _Execution:
    task: Task
    task_run: TaskRun


class Dispatcher:
    """Lease-based deterministic control plane for a persisted task DAG."""

    def __init__(
        self,
        repository: TaskRepository,
        worker: Worker,
        result_recorder: TaskResultRecorder | None = None,
        *,
        config: DispatcherConfig | None = None,
        worker_id: str | None = None,
        error_classifier: Callable[[BaseException], ErrorClassification] | None = None,
    ) -> None:
        self.repository = repository
        self.worker = worker
        self.result_recorder = result_recorder
        self.config = config or DispatcherConfig()
        self.worker_id = worker_id or f"worker_{uuid4().hex}"
        self.error_classifier = error_classifier or self._classify_error
        self._worker_accepts_context = len(
            inspect.signature(self.worker.execute).parameters
        ) >= 3

    async def run(self, run_id: str, plan: Plan) -> RunStatus:
        TaskDAG(plan).validate()
        self.repository.register_worker(self.worker_id)
        self.repository.set_run_status(run_id, RunStatus.RUNNING)
        running: dict[asyncio.Task[None], _Execution] = {}
        dependents: dict[str, list[str]] = {task.id: [] for task in plan.tasks}
        for task in plan.tasks:
            for dependency in task.dependencies:
                dependents[dependency].append(task.id)

        try:
            return await self._dispatch_loop(run_id, running, dependents)
        except asyncio.CancelledError:
            for future in running:
                future.cancel()
            if running:
                await asyncio.gather(*running, return_exceptions=True)
            self.repository.set_run_status(run_id, RunStatus.CANCELLED)
            raise

    async def _dispatch_loop(
        self,
        run_id: str,
        running: dict[asyncio.Task[None], _Execution],
        dependents: dict[str, list[str]],
    ) -> RunStatus:
        last_heartbeat = 0.0
        loop = asyncio.get_running_loop()
        while True:
            monotonic_now = loop.time()
            if monotonic_now - last_heartbeat >= self.config.heartbeat_interval:
                self.repository.heartbeat_worker(self.worker_id)
                for execution in list(running.values()):
                    if not self.repository.renew_lease(
                        execution.task_run, self.config.lease_seconds
                    ):
                        self._cancel_execution(running, execution.task_run.id)
                last_heartbeat = monotonic_now

            stale_ids = set(self.repository.reap_stale_executions(
                run_id,
                worker_timeout_seconds=self.config.worker_timeout,
                progress_timeout_seconds=self.config.progress_timeout,
            ))
            for execution in list(running.values()):
                if execution.task.id in stale_ids:
                    self._cancel_execution(running, execution.task_run.id)

            tasks = self.repository.list_tasks(run_id)
            self._update_blocked(run_id, tasks)
            self._update_ready(run_id, tasks)

            local_task_ids = {execution.task.id for execution in running.values()}
            for task in tasks:
                if task.status is TaskStatus.READY and task.id not in local_task_ids:
                    task_run = self.repository.claim(
                        run_id, task.id, worker_id=self.worker_id,
                        lease_seconds=self.config.lease_seconds,
                    )
                    if task_run is not None:
                        claimed = task.model_copy(update={"status": TaskStatus.RUNNING})
                        future = asyncio.create_task(
                            self._execute(claimed, task_run, dependents[task.id])
                        )
                        running[future] = _Execution(claimed, task_run)

            if running:
                completed, _ = await asyncio.wait(
                    running,
                    timeout=self.config.watchdog_interval,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for future in completed:
                    running.pop(future, None)
                    await future
                continue

            tasks = self.repository.list_tasks(run_id)
            if all(task.status is TaskStatus.SUCCEEDED for task in tasks):
                final = RunStatus.SUCCEEDED
            elif any(task.status is TaskStatus.RUNNING for task in tasks):
                # Another Dispatcher owns a valid execution. Keep observing it.
                await asyncio.sleep(self.config.watchdog_interval)
                continue
            elif any(
                task.status is TaskStatus.READY and task.next_attempt_at is not None
                and task.next_attempt_at > utc_now()
                for task in tasks
            ):
                # A transient failure is inside its exponential-backoff window.
                await asyncio.sleep(self.config.watchdog_interval)
                continue
            elif any(task.status in {TaskStatus.FAILED, TaskStatus.BLOCKED} for task in tasks):
                final = RunStatus.FAILED
            elif any(task.status is TaskStatus.CANCELLED for task in tasks):
                final = RunStatus.CANCELLED
            else:
                raise RuntimeError("dispatcher made no progress with non-terminal tasks")
            self.repository.set_run_status(run_id, final)
            return final

    async def _execute(
        self, task: Task, task_run: TaskRun, dependent_ids: list[str]
    ) -> None:
        context = ExecutionContext(self.repository, task_run)
        try:
            if self._worker_accepts_context:
                context.progress("worker.execute")
                result = await self.worker.execute(task, task_run.attempt, context)  # type: ignore[call-arg]
            else:
                result = await self.worker.execute(task, task_run.attempt)
            if self._worker_accepts_context:
                context.operation_finished()
            # Commit logical completion first. A stale attempt is fenced before it
            # can publish artifacts or handoffs.
            self.repository.succeed(task_run, result.output)
            if self.result_recorder is not None:
                self.result_recorder.record_result(
                    task, result, dependent_ids, task_run
                )
            await self._notify_task_finished(
                task, task_run, status=SkillInvocationStatus.SUCCEEDED,
                output=result.output,
            )
        except asyncio.CancelledError:
            self.repository.abandon(task_run, "execution cancelled")
            await self._notify_task_finished(
                task, task_run, status=SkillInvocationStatus.CANCELLED,
                error=asyncio.CancelledError("execution cancelled"),
            )
            return
        except StaleExecutionError:
            # The watchdog already revoked this attempt; stale output is discarded.
            return
        except Exception as error:
            classification = self.error_classifier(error)
            retry_delay = min(
                self.config.retry_backoff_max,
                self.config.retry_backoff_base * (2 ** task.retry_count),
            )
            try:
                self.repository.fail(
                    task_run, error, classification=classification,
                    retry_delay_seconds=retry_delay,
                )
                await self._notify_task_finished(
                    task, task_run, status=SkillInvocationStatus.FAILED,
                    error=error,
                )
            except StaleExecutionError:
                return

    async def _notify_task_finished(
        self,
        task: Task,
        task_run: TaskRun,
        *,
        status: SkillInvocationStatus,
        output: str | None = None,
        error: BaseException | None = None,
    ) -> None:
        callback = getattr(self.worker, "task_finished", None)
        if callback is None:
            return
        try:
            result = callback(
                task, task_run, status=status, output=output, error=error
            )
            if inspect.isawaitable(result):
                await result
        except Exception:
            # Skill evolution and other observers are side-channel capabilities.
            pass

    @staticmethod
    def _cancel_execution(
        running: dict[asyncio.Task[None], _Execution], task_run_id: int | None
    ) -> None:
        for future, execution in running.items():
            if execution.task_run.id == task_run_id:
                future.cancel()
                return

    @staticmethod
    def _classify_error(error: BaseException) -> ErrorClassification:
        if isinstance(error, (
            ValueError, TypeError, PermissionError, FileNotFoundError,
            SyntaxError, AssertionError, KeyError, NotImplementedError,
        )):
            return ErrorClassification.PERMANENT
        return ErrorClassification.TRANSIENT

    def _update_ready(self, run_id: str, tasks: list[Task]) -> None:
        status = {task.id: task.status for task in tasks}
        for task in tasks:
            if task.status is TaskStatus.TODO and all(
                status[dependency] is TaskStatus.SUCCEEDED
                for dependency in task.dependencies
            ):
                if self.repository.set_ready(run_id, task.id):
                    task.status = TaskStatus.READY

    def _update_blocked(self, run_id: str, tasks: list[Task]) -> None:
        terminal_failure = {TaskStatus.FAILED, TaskStatus.BLOCKED, TaskStatus.CANCELLED}
        status = {task.id: task.status for task in tasks}
        changed = True
        while changed:
            changed = False
            for task in tasks:
                failed_dependencies = [
                    dependency for dependency in task.dependencies
                    if status[dependency] in terminal_failure
                ]
                if failed_dependencies and status[task.id] in {TaskStatus.TODO, TaskStatus.READY}:
                    dependencies = ", ".join(failed_dependencies)
                    if self.repository.block(
                        run_id, task.id, f"Blocked by failed dependencies: {dependencies}"
                    ):
                        status[task.id] = TaskStatus.BLOCKED
                        changed = True
