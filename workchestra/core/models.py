from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TaskStatus(StrEnum):
    TODO = "TODO"
    READY = "READY"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"
    # Only TaskRun instances use ABANDONED. It lives here for API compatibility
    # with earlier releases where logical and execution states shared one enum.
    ABANDONED = "ABANDONED"


class TaskRunStatus(StrEnum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    ABANDONED = "ABANDONED"


class ErrorClassification(StrEnum):
    TRANSIENT = "TRANSIENT"
    PERMANENT = "PERMANENT"


class RunStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class MemoryType(StrEnum):
    PROFILE = "PROFILE"
    EPISODIC = "EPISODIC"


class SkillInvocationStatus(StrEnum):
    PENDING = "PENDING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SkillReviewDecision(StrEnum):
    KEEP = "KEEP"
    UPDATE = "UPDATE"


class SkillReviewStatus(StrEnum):
    PENDING = "PENDING"
    REVIEWING = "REVIEWING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


class TaskPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    title: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    assignee: str = Field(default="general", min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    max_retries: int = Field(default=0, ge=0)
    expected_output: str | None = None


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[TaskPlan] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_task_ids(self) -> Plan:
        ids = [task.id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("task ids must be unique")
        return self


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    run_id: str
    title: str
    objective: str
    assignee: str
    dependencies: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.TODO
    retry_count: int = 0
    max_retries: int = 0
    expected_output: str | None = None
    workspace_path: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    next_attempt_at: datetime | None = None


class TaskRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    run_id: str
    task_id: str
    attempt: int
    status: TaskStatus
    started_at: datetime
    ended_at: datetime | None = None
    output: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    tool_output: str | None = None
    stack_trace: str | None = None
    worker_id: str
    lease_token: str
    lease_expires_at: datetime
    last_heartbeat_at: datetime
    last_progress_at: datetime
    current_operation: str | None = None
    operation_deadline: datetime | None = None
    error_classification: ErrorClassification | None = None


class WorkerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    last_heartbeat_at: datetime


class WorkerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    objective: str
    status: RunStatus
    created_at: datetime
    updated_at: datetime


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    run_id: str
    task_id: str
    name: str
    type: str
    path: str
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class Handoff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    run_id: str
    from_task: str
    to_task: str
    summary: str
    artifact_refs: list[str] = Field(default_factory=list)
    important_facts: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    run_id: str
    task_id: str | None = None
    status: str
    reason: str
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class ToolExecutionContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    task_id: str
    attempt: int
    workspace_path: str
    allowed_skills: list[str] = Field(default_factory=list)
    agent_name: str = ""
    task_objective: str = ""
    input_context: dict[str, Any] = Field(default_factory=dict)


class ToolCallTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    run_id: str
    task_id: str
    attempt: int
    tool_name: str
    arguments: dict[str, Any]
    started_at: datetime
    ended_at: datetime
    result: Any = None
    error_type: str | None = None
    error_message: str | None = None


class LLMCallTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    run_id: str
    task_id: str | None = None
    agent_name: str
    call_type: str
    request_summary: str
    response_summary: str
    model: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime
    ended_at: datetime
    error: str | None = None


class MemoryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    type: MemoryType
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class UserInstruction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    content: str
    created_at: datetime = Field(default_factory=utc_now)


class SkillInvocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    skill_name: str
    skill_version: str
    skill_content_hash: str
    sequence_no: int = Field(ge=1)
    run_id: str
    task_id: str
    task_attempt: int = Field(ge=1)
    agent_name: str
    task_objective: str
    input_context: dict[str, Any] = Field(default_factory=dict)
    output: str | None = None
    status: SkillInvocationStatus = SkillInvocationStatus.PENDING
    error_type: str | None = None
    error_message: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    review_batch: int = Field(ge=1)
    execution_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class SkillReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    skill_name: str
    batch_no: int = Field(ge=1)
    from_sequence: int = Field(ge=1)
    to_sequence: int = Field(ge=1)
    base_skill_hash: str
    base_skill_content: str
    review_report: dict[str, Any] = Field(default_factory=dict)
    decision: SkillReviewDecision | None = None
    candidate_skill_content: str | None = None
    candidate_skill_hash: str | None = None
    status: SkillReviewStatus = SkillReviewStatus.PENDING
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    applied_at: datetime | None = None


class TraceEvent(BaseModel):
    id: int | None = None
    run_id: str
    event_type: str
    task_id: str | None = None
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
