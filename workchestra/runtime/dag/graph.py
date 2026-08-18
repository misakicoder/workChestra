from __future__ import annotations

from collections import defaultdict, deque

from workchestra.core.models import Plan, TaskPlan


class DAGValidationError(ValueError):
    """Base error raised before any task is allowed to execute."""


class UnknownTaskReferenceError(DAGValidationError):
    pass


class CycleDetectedError(DAGValidationError):
    pass


class InvalidDependencyError(DAGValidationError):
    pass


class TaskDAG:
    def __init__(self, plan: Plan) -> None:
        self._tasks = {task.id: task for task in plan.tasks}

    @property
    def tasks(self) -> dict[str, TaskPlan]:
        return dict(self._tasks)

    def validate(self) -> list[str]:
        self.validate_task_references()
        order = self.topological_order()
        self.validate_dependencies()
        return order

    def validate_task_references(self) -> None:
        known = set(self._tasks)
        for task in self._tasks.values():
            missing = set(task.dependencies) - known
            if missing:
                refs = ", ".join(sorted(missing))
                raise UnknownTaskReferenceError(
                    f"task {task.id!r} references unknown dependencies: {refs}"
                )

    def validate_dependencies(self) -> None:
        for task in self._tasks.values():
            if len(task.dependencies) != len(set(task.dependencies)):
                raise InvalidDependencyError(
                    f"task {task.id!r} contains duplicate dependencies"
                )

    def topological_order(self) -> list[str]:
        indegree = {task_id: 0 for task_id in self._tasks}
        dependents: dict[str, list[str]] = defaultdict(list)
        for task in self._tasks.values():
            for dependency in task.dependencies:
                if dependency not in self._tasks:
                    continue
                indegree[task.id] += 1
                dependents[dependency].append(task.id)

        queue = deque(task_id for task_id, degree in indegree.items() if degree == 0)
        order: list[str] = []
        while queue:
            task_id = queue.popleft()
            order.append(task_id)
            for dependent in dependents[task_id]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    queue.append(dependent)

        if len(order) != len(self._tasks):
            cyclic = sorted(task_id for task_id, degree in indegree.items() if degree > 0)
            raise CycleDetectedError(f"cycle detected involving: {', '.join(cyclic)}")
        return order

    def with_dependency(self, task_id: str, dependency_id: str) -> TaskDAG:
        """Return a validated copy after an incremental edge addition."""
        if task_id not in self._tasks or dependency_id not in self._tasks:
            raise UnknownTaskReferenceError("both edge endpoints must exist")
        tasks = [task.model_copy(deep=True) for task in self._tasks.values()]
        target = next(task for task in tasks if task.id == task_id)
        target.dependencies.append(dependency_id)
        candidate = TaskDAG(Plan(tasks=tasks))
        candidate.validate()
        return candidate
