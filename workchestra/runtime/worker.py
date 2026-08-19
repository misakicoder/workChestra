from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from typing import Protocol

from workchestra.core.models import Task, WorkerResult


class WorkerExecutionContext(Protocol):
    def progress(
        self, operation: str | None = None, *, timeout_seconds: float | None = None
    ) -> bool: ...

    def operation_finished(self) -> bool: ...


class Worker(Protocol):
    async def execute(
        self,
        task: Task,
        attempt: int,
        context: WorkerExecutionContext | None = None,
    ) -> WorkerResult: ...


class MockWorker:
    """Deterministic worker used by the demo and runtime tests."""

    def __init__(
        self,
        *,
        delays: dict[str, float] | None = None,
        failures_before_success: dict[str, int] | None = None,
        on_event: Callable[[str, str], None] | None = None,
    ) -> None:
        self.delays = delays or {}
        self.failures_before_success = failures_before_success or {}
        self.on_event = on_event
        self.calls: dict[str, int] = defaultdict(int)

    async def execute(self, task: Task, attempt: int) -> WorkerResult:
        self.calls[task.id] += 1
        if self.on_event:
            self.on_event("start", task.id)
        try:
            await asyncio.sleep(self.delays.get(task.id, 0))
            if self.calls[task.id] <= self.failures_before_success.get(task.id, 0):
                raise RuntimeError(f"planned failure for task {task.id}")
            return WorkerResult(output=f"{task.id} completed on attempt {attempt}")
        finally:
            if self.on_event:
                self.on_event("end", task.id)
