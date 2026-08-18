import pytest

from workchestra.core.models import Plan, TaskPlan
from workchestra.runtime.dag.graph import (
    CycleDetectedError,
    InvalidDependencyError,
    TaskDAG,
    UnknownTaskReferenceError,
)


def plan(*tasks: TaskPlan) -> Plan:
    return Plan(tasks=list(tasks))


def task(task_id: str, dependencies: list[str] | None = None) -> TaskPlan:
    return TaskPlan(
        id=task_id,
        title=task_id,
        objective=f"Execute {task_id}",
        dependencies=dependencies or [],
    )


@pytest.mark.parametrize(
    "candidate",
    [
        plan(task("A")),
        plan(task("A"), task("B")),
        plan(task("A"), task("B", ["A"]), task("C", ["A"])),
        plan(
            task("A"),
            task("B", ["A"]),
            task("C", ["A"]),
            task("D", ["B", "C"]),
        ),
    ],
    ids=["single-node", "multiple-roots", "ordinary", "diamond"],
)
def test_valid_dag(candidate: Plan) -> None:
    order = TaskDAG(candidate).validate()
    assert set(order) == {item.id for item in candidate.tasks}


@pytest.mark.parametrize(
    "candidate",
    [
        plan(task("A", ["A"])),
        plan(task("A", ["B"]), task("B", ["A"])),
        plan(task("A", ["C"]), task("B", ["A"]), task("C", ["B"])),
    ],
    ids=["self-cycle", "two-node-cycle", "multi-node-cycle"],
)
def test_cycle_is_rejected(candidate: Plan) -> None:
    with pytest.raises(CycleDetectedError):
        TaskDAG(candidate).validate()


def test_unknown_reference_is_rejected_first() -> None:
    with pytest.raises(UnknownTaskReferenceError):
        TaskDAG(plan(task("A", ["missing"]))).validate()


def test_duplicate_dependency_is_rejected() -> None:
    with pytest.raises(InvalidDependencyError):
        TaskDAG(plan(task("A"), task("B", ["A", "A"]))).validate()


def test_dynamic_edge_that_creates_cycle_is_rejected() -> None:
    graph = TaskDAG(plan(task("A"), task("B", ["A"]), task("C", ["B"])))
    with pytest.raises(CycleDetectedError):
        graph.with_dependency("A", "C")
