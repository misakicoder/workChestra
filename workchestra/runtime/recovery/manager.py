from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from workchestra.core.models import Plan
from workchestra.persistence.repository import TaskRepository
from workchestra.runtime.dag import TaskDAG


class RecoveryReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    abandoned_tasks: list[str]
    plan: Plan


class RecoveryManager:
    def __init__(self, repository: TaskRepository) -> None:
        self.repository = repository

    def prepare(self, run_id: str) -> RecoveryReport:
        plan = self.repository.load_plan(run_id)
        TaskDAG(plan).validate()
        abandoned = self.repository.recover_abandoned(run_id)
        return RecoveryReport(
            run_id=run_id, abandoned_tasks=abandoned, plan=plan
        )
