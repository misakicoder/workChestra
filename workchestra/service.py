from __future__ import annotations

from collections.abc import Callable
from uuid import uuid4

from workchestra.agents.lead import LeadAgent
from workchestra.artifacts import ArtifactManager
from workchestra.core.models import Plan, RunStatus
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.runtime.dag import TaskDAG
from workchestra.runtime.dispatcher import Dispatcher
from workchestra.runtime.recovery import RecoveryManager, RecoveryReport
from workchestra.runtime.replan import (
    ReplanAction,
    ReplanManager,
    ReplanPatch,
    UpdateObjective,
)
from workchestra.runtime.worker import Worker
from workchestra.workspace import WorkspaceManager


class WorkchestraService:
    def __init__(
        self,
        repository: SQLiteTaskRepository,
        workspace: WorkspaceManager | None = None,
    ) -> None:
        self.repository = repository
        self.workspace = workspace or WorkspaceManager()
        self.artifacts = ArtifactManager(repository, self.workspace)

    async def execute(
        self,
        objective: str,
        plan: Plan,
        worker: Worker,
        on_run_created: Callable[[str], None] | None = None,
    ) -> tuple[str, RunStatus]:
        # Validate before persistence so an invalid plan has zero executable state.
        TaskDAG(plan).validate()
        run_id = f"run_{uuid4().hex[:10]}"
        self.repository.create_run(run_id, objective, plan)
        self.workspace.create_run(run_id, objective, plan)
        if on_run_created is not None:
            on_run_created(run_id)
        status = await Dispatcher(
            self.repository, worker, self.artifacts
        ).run(run_id, plan)
        return run_id, status

    async def plan_and_execute(
        self,
        objective: str,
        lead: LeadAgent,
        worker: Worker,
        on_run_created: Callable[[str], None] | None = None,
        max_replans: int = 2,
    ) -> tuple[str, RunStatus, Plan]:
        plan = await lead.plan(objective)

        def persist_planner_trace(run_id: str) -> None:
            for trace in lead.drain_traces(run_id):
                self.repository.record_llm_call(trace)
            if on_run_created is not None:
                on_run_created(run_id)

        run_id, status = await self.execute(
            objective, plan, worker, on_run_created=persist_planner_trace
        )
        replans = 0
        while status is RunStatus.FAILED and replans < max_replans:
            failed = next(
                (task for task in self.repository.list_tasks(run_id)
                 if task.status.value == "FAILED"),
                None,
            )
            if failed is None:
                break
            runs = self.repository.list_task_runs(run_id, failed.id)
            error = runs[-1].error_message or runs[-1].error_type or "unknown failure"
            decision = await lead.replan(objective, plan, failed.id, error)
            for trace in lead.drain_traces(run_id):
                self.repository.record_llm_call(trace)
            if decision.action is ReplanAction.REPLAN:
                plan = ReplanManager(self.repository, self.workspace).apply(
                    run_id, decision.patch
                )
            elif decision.action is ReplanAction.RETRY:
                plan = ReplanManager(self.repository, self.workspace).apply(
                    run_id,
                    ReplanPatch(operations=[UpdateObjective(
                        type="update_objective", task_id=failed.id,
                        objective=failed.objective,
                    )]),
                )
            else:
                break
            replans += 1
            status = await Dispatcher(
                self.repository, worker, self.artifacts
            ).run(run_id, plan)
        return run_id, status, plan

    async def resume(
        self, run_id: str, worker: Worker
    ) -> tuple[RunStatus, RecoveryReport]:
        report = RecoveryManager(self.repository).prepare(run_id)
        if self.repository.get_run_status(run_id) is RunStatus.SUCCEEDED:
            return RunStatus.SUCCEEDED, report
        status = await Dispatcher(
            self.repository, worker, self.artifacts
        ).run(run_id, report.plan)
        return status, report


def demo_plan() -> Plan:
    from workchestra.core.models import TaskPlan

    return Plan(tasks=[
        TaskPlan(
            id="A", title="Understand request", objective="Analyze the demo request",
            assignee="general",
        ),
        TaskPlan(
            id="B", title="Research", objective="Research relevant facts",
            assignee="research", dependencies=["A"],
        ),
        TaskPlan(
            id="C", title="Draft", objective="Draft the result",
            assignee="document", dependencies=["A"],
        ),
        TaskPlan(
            id="D", title="Review", objective="Review and finalize",
            assignee="reviewer", dependencies=["B", "C"],
        ),
    ])
