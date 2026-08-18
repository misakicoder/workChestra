from __future__ import annotations

from collections import defaultdict, deque
from typing import Protocol

from workchestra.core.models import Plan, TaskStatus
from workchestra.runtime.dag import TaskDAG
from workchestra.runtime.replan.models import (
    AddDependency,
    AddTask,
    CancelTask,
    ChangeAssignee,
    ReplanPatch,
    UpdateObjective,
)
from workchestra.workspace import WorkspaceManager


class ReplanRepository(Protocol):
    def load_plan(self, run_id: str) -> Plan: ...
    def list_tasks(self, run_id: str): ...
    def apply_replan(
        self, run_id: str, plan: Plan, *, new_ids: set[str],
        cancel_ids: set[str], reset_ids: set[str]
    ) -> None: ...


class ReplanManager:
    def __init__(
        self, repository: ReplanRepository, workspace: WorkspaceManager | None = None
    ) -> None:
        self.repository = repository
        self.workspace = workspace or WorkspaceManager()

    def apply(self, run_id: str, patch: ReplanPatch) -> Plan:
        current = self.repository.load_plan(run_id)
        persisted = {task.id: task for task in self.repository.list_tasks(run_id)}
        tasks = {task.id: task.model_copy(deep=True) for task in current.tasks}
        new_ids: set[str] = set()
        cancel_ids: set[str] = set()
        reset_ids: set[str] = set()

        for operation in patch.operations:
            if isinstance(operation, AddTask):
                if operation.task.id in tasks:
                    raise ValueError(f"task {operation.task.id!r} already exists")
                tasks[operation.task.id] = operation.task.model_copy(deep=True)
                new_ids.add(operation.task.id)
                continue
            task_id = operation.task_id
            if task_id not in tasks:
                raise ValueError(f"unknown task {task_id!r}")
            if task_id in persisted and persisted[task_id].status is TaskStatus.SUCCEEDED:
                raise ValueError(f"cannot modify succeeded task {task_id!r}")
            if task_id in persisted and persisted[task_id].status is TaskStatus.RUNNING:
                raise ValueError(f"cannot modify running task {task_id!r}")
            if isinstance(operation, AddDependency):
                if operation.dependency_id not in tasks:
                    raise ValueError(f"unknown dependency {operation.dependency_id!r}")
                tasks[task_id].dependencies.append(operation.dependency_id)
                reset_ids.add(task_id)
            elif isinstance(operation, ChangeAssignee):
                tasks[task_id].assignee = operation.assignee
                reset_ids.add(task_id)
            elif isinstance(operation, UpdateObjective):
                tasks[task_id].objective = operation.objective
                reset_ids.add(task_id)
            elif isinstance(operation, CancelTask):
                cancel_ids.add(task_id)

        candidate = Plan(tasks=list(tasks.values()))
        TaskDAG(candidate).validate()
        reset_ids |= self._blocked_descendants(candidate, persisted, reset_ids)
        self.repository.apply_replan(
            run_id, candidate, new_ids=new_ids,
            cancel_ids=cancel_ids, reset_ids=reset_ids - cancel_ids,
        )
        for task_id in new_ids:
            self.workspace.task_path(run_id, task_id).mkdir(parents=True, exist_ok=True)
        self.workspace.update_plan(run_id, candidate)
        return candidate

    @staticmethod
    def _blocked_descendants(plan, persisted, roots):
        dependents = defaultdict(list)
        for task in plan.tasks:
            for dependency in task.dependencies:
                dependents[dependency].append(task.id)
        found = set()
        queue = deque(roots)
        while queue:
            current = queue.popleft()
            for child in dependents[current]:
                if child not in found and child in persisted and persisted[child].status is TaskStatus.BLOCKED:
                    found.add(child)
                    queue.append(child)
        return found
