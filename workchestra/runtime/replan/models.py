from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from workchestra.core.models import TaskPlan


class AddTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["add_task"]
    task: TaskPlan


class AddDependency(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["add_dependency"]
    task_id: str
    dependency_id: str


class ChangeAssignee(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["change_assignee"]
    task_id: str
    assignee: str


class UpdateObjective(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["update_objective"]
    task_id: str
    objective: str


class CancelTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["cancel_task"]
    task_id: str


ReplanOperation = Annotated[
    AddTask | AddDependency | ChangeAssignee | UpdateObjective | CancelTask,
    Field(discriminator="type"),
]


class ReplanPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operations: list[ReplanOperation] = Field(min_length=1)


class ReplanAction(StrEnum):
    RETRY = "RETRY"
    REPLAN = "REPLAN"
    BLOCKED = "BLOCKED"
    ABORT = "ABORT"


class ReplanDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: ReplanAction
    reason: str
    patch: ReplanPatch | None = None
