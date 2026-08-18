from __future__ import annotations

import asyncio
from typing import Protocol

from workchestra.core.models import Plan, RunStatus, Task, TaskStatus, WorkerResult
from workchestra.persistence.repository import TaskRepository
from workchestra.runtime.dag import TaskDAG
from workchestra.runtime.worker import Worker


class TaskResultRecorder(Protocol):
    def record_result(
        self, task: Task, result: WorkerResult, dependent_ids: list[str]
    ): ...


class Dispatcher:
    """Event-driven DAG scheduler; completion immediately unlocks dependents."""

    def __init__(
        self,
        repository: TaskRepository,
        worker: Worker,
        result_recorder: TaskResultRecorder | None = None,
    ) -> None:
        self.repository = repository
        self.worker = worker
        self.result_recorder = result_recorder

    async def run(self, run_id: str, plan: Plan) -> RunStatus:
        # This gate intentionally happens before changing run/task state.
        TaskDAG(plan).validate()
        self.repository.set_run_status(run_id, RunStatus.RUNNING)
        running: dict[asyncio.Task[None], str] = {}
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
        running: dict[asyncio.Task[None], str],
        dependents: dict[str, list[str]],
    ) -> RunStatus:
        while True:
            tasks = self.repository.list_tasks(run_id)
            self._update_blocked(run_id, tasks)
            tasks = self.repository.list_tasks(run_id)
            self._update_ready(run_id, tasks)
            tasks = self.repository.list_tasks(run_id)

            for task in tasks:
                if task.status is TaskStatus.READY and task.id not in running.values():
                    task_run = self.repository.claim(run_id, task.id)
                    if task_run is not None:
                        claimed = self.repository.get_task(run_id, task.id)
                        future = asyncio.create_task(
                            self._execute(claimed, task_run, dependents[task.id])
                        )
                        running[future] = task.id

            if running:
                completed, _ = await asyncio.wait(
                    running, return_when=asyncio.FIRST_COMPLETED
                )
                for future in completed:
                    running.pop(future)
                    # _execute persists worker errors. Any exception here is a runtime bug.
                    await future
                continue

            tasks = self.repository.list_tasks(run_id)
            if all(task.status is TaskStatus.SUCCEEDED for task in tasks):
                final = RunStatus.SUCCEEDED
            elif any(task.status in {TaskStatus.FAILED, TaskStatus.BLOCKED} for task in tasks):
                final = RunStatus.FAILED
            elif any(task.status is TaskStatus.CANCELLED for task in tasks):
                final = RunStatus.CANCELLED
            else:
                raise RuntimeError("dispatcher made no progress with non-terminal tasks")
            self.repository.set_run_status(run_id, final)
            return final

    async def _execute(
        self, task: Task, task_run, dependent_ids: list[str]
    ) -> None:
        try:
            result = await self.worker.execute(task, task_run.attempt)
            if self.result_recorder is not None:
                self.result_recorder.record_result(task, result, dependent_ids)
        except asyncio.CancelledError:
            self.repository.abandon(task_run, "execution cancelled")
            raise
        except Exception as error:
            self.repository.fail(task_run, error)
        else:
            self.repository.succeed(task_run, result.output)

    def _update_ready(self, run_id: str, tasks: list[Task]) -> None:
        status = {task.id: task.status for task in tasks}
        for task in tasks:
            if task.status is TaskStatus.TODO and all(
                status[dependency] is TaskStatus.SUCCEEDED
                for dependency in task.dependencies
            ):
                self.repository.set_ready(run_id, task.id)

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
