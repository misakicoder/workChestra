from __future__ import annotations

import json
import secrets
import sqlite3
import traceback
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

from workchestra.core.models import (
    Artifact,
    Checkpoint,
    Handoff,
    LLMCallTrace,
    MemoryRecord,
    MemoryType,
    Plan,
    RunRecord,
    RunStatus,
    SkillInvocation,
    SkillInvocationStatus,
    SkillReview,
    SkillReviewDecision,
    SkillReviewStatus,
    Task,
    TaskPlan,
    TaskRun,
    TaskStatus,
    ToolCallTrace,
    TraceEvent,
    utc_now,
    UserInstruction,
    WorkerRecord,
    ErrorClassification,
    TaskRunStatus,
)


class StaleExecutionError(RuntimeError):
    """Raised when an expired or superseded attempt tries to mutate state."""


class SQLiteTaskRepository:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as db:
            db.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    objective TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    run_id TEXT NOT NULL REFERENCES runs(id),
                    id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    assignee TEXT NOT NULL,
                    dependencies TEXT NOT NULL,
                    status TEXT NOT NULL,
                    retry_count INTEGER NOT NULL,
                    max_retries INTEGER NOT NULL,
                    expected_output TEXT,
                    workspace_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    next_attempt_at TEXT,
                    PRIMARY KEY (run_id, id)
                );
                CREATE TABLE IF NOT EXISTS task_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    output TEXT,
                    error_type TEXT,
                    error_message TEXT,
                    tool_output TEXT,
                    stack_trace TEXT,
                    worker_id TEXT,
                    lease_token TEXT,
                    lease_expires_at TEXT,
                    last_heartbeat_at TEXT,
                    last_progress_at TEXT,
                    current_operation TEXT,
                    operation_deadline TEXT,
                    error_classification TEXT,
                    FOREIGN KEY (run_id, task_id) REFERENCES tasks(run_id, id)
                );
                CREATE TABLE IF NOT EXISTS workers (
                    id TEXT PRIMARY KEY,
                    last_heartbeat_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trace_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(id),
                    task_id TEXT,
                    event_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    data TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    type TEXT NOT NULL,
                    path TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (run_id, task_id, name),
                    FOREIGN KEY (run_id, task_id) REFERENCES tasks(run_id, id)
                );
                CREATE TABLE IF NOT EXISTS handoffs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    from_task TEXT NOT NULL,
                    to_task TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    artifact_refs TEXT NOT NULL,
                    important_facts TEXT NOT NULL,
                    constraints_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (run_id, from_task, to_task),
                    FOREIGN KEY (run_id, from_task) REFERENCES tasks(run_id, id),
                    FOREIGN KEY (run_id, to_task) REFERENCES tasks(run_id, id)
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(id),
                    task_id TEXT,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    data TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tool_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT NOT NULL,
                    result TEXT,
                    error_type TEXT,
                    error_message TEXT,
                    FOREIGN KEY (run_id, task_id) REFERENCES tasks(run_id, id)
                );
                CREATE TABLE IF NOT EXISTS llm_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(id),
                    task_id TEXT,
                    agent_name TEXT NOT NULL,
                    call_type TEXT NOT NULL,
                    request_summary TEXT NOT NULL,
                    response_summary TEXT NOT NULL,
                    model TEXT,
                    usage TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT NOT NULL,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS user_instructions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS skill_invocations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_name TEXT NOT NULL,
                    skill_version TEXT NOT NULL,
                    skill_content_hash TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task_attempt INTEGER NOT NULL,
                    agent_name TEXT NOT NULL,
                    task_objective TEXT NOT NULL,
                    input_context TEXT NOT NULL,
                    output TEXT,
                    status TEXT NOT NULL,
                    error_type TEXT,
                    error_message TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    review_batch INTEGER NOT NULL,
                    execution_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (skill_name, sequence_no),
                    UNIQUE (skill_name, run_id, task_id, task_attempt),
                    FOREIGN KEY (run_id, task_id) REFERENCES tasks(run_id, id)
                );
                CREATE INDEX IF NOT EXISTS idx_skill_invocations_batch
                    ON skill_invocations(skill_name, review_batch, sequence_no);
                CREATE TABLE IF NOT EXISTS skill_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_name TEXT NOT NULL,
                    batch_no INTEGER NOT NULL,
                    from_sequence INTEGER NOT NULL,
                    to_sequence INTEGER NOT NULL,
                    base_skill_hash TEXT NOT NULL,
                    base_skill_content TEXT NOT NULL,
                    review_report TEXT NOT NULL,
                    decision TEXT,
                    candidate_skill_content TEXT,
                    candidate_skill_hash TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    applied_at TEXT,
                    UNIQUE (skill_name, batch_no)
                );
                """
            )
            self._migrate_runtime_schema(db)

    @staticmethod
    def _migrate_runtime_schema(db: sqlite3.Connection) -> None:
        """Add lease columns to databases created by pre-lease releases."""
        task_columns = {row[1] for row in db.execute("PRAGMA table_info(tasks)")}
        if "next_attempt_at" not in task_columns:
            db.execute("ALTER TABLE tasks ADD COLUMN next_attempt_at TEXT")
        run_columns = {row[1] for row in db.execute("PRAGMA table_info(task_runs)")}
        additions = {
            "worker_id": "TEXT",
            "lease_token": "TEXT",
            "lease_expires_at": "TEXT",
            "last_heartbeat_at": "TEXT",
            "last_progress_at": "TEXT",
            "current_operation": "TEXT",
            "operation_deadline": "TEXT",
            "error_classification": "TEXT",
        }
        for name, sql_type in additions.items():
            if name not in run_columns:
                db.execute(f"ALTER TABLE task_runs ADD COLUMN {name} {sql_type}")

    def create_run(self, run_id: str, objective: str, plan: Plan) -> None:
        now = utc_now().isoformat()
        with self._connection() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                (run_id, objective, RunStatus.PENDING, now, now),
            )
            for item in plan.tasks:
                workspace = f".workchestra/runs/{run_id}/tasks/{item.id}"
                db.execute(
                    """INSERT INTO tasks
                       (run_id, id, title, objective, assignee, dependencies, status,
                        retry_count, max_retries, expected_output, workspace_path,
                        created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        run_id, item.id, item.title, item.objective, item.assignee,
                        json.dumps(item.dependencies), TaskStatus.TODO, 0,
                        item.max_retries, item.expected_output, workspace, now, now,
                    ),
                )
            self._trace(db, run_id, "PLAN_CREATED", None, f"Plan created with {len(plan.tasks)} tasks")
            self._checkpoint(
                db, run_id, None, RunStatus.PENDING, "PLAN_CREATED",
                {"task_ids": [task.id for task in plan.tasks]},
            )

    def list_tasks(self, run_id: str) -> list[Task]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM tasks WHERE run_id = ? ORDER BY created_at, id", (run_id,)
            ).fetchall()
        return [self._task_from_row(row) for row in rows]

    def load_plan(self, run_id: str) -> Plan:
        tasks = self.list_tasks(run_id)
        if not tasks:
            raise KeyError(f"run {run_id!r} has no tasks")
        return Plan(tasks=[TaskPlan(
            id=task.id,
            title=task.title,
            objective=task.objective,
            assignee=task.assignee,
            dependencies=task.dependencies,
            max_retries=task.max_retries,
            expected_output=task.expected_output,
        ) for task in tasks])

    def get_run(self, run_id: str) -> RunRecord:
        with self._connection() as db:
            row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id!r}")
        return RunRecord(
            id=row["id"], objective=row["objective"], status=RunStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def get_task(self, run_id: str, task_id: str) -> Task:
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM tasks WHERE run_id = ? AND id = ?", (run_id, task_id)
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown task {task_id!r} in run {run_id!r}")
        return self._task_from_row(row)

    def set_ready(self, run_id: str, task_id: str) -> bool:
        now = utc_now().isoformat()
        with self._connection() as db:
            cursor = db.execute(
                """UPDATE tasks SET status = ?, updated_at = ?
                   WHERE run_id = ? AND id = ? AND status = ?""",
                (TaskStatus.READY, now, run_id, task_id, TaskStatus.TODO),
            )
            if cursor.rowcount:
                self._trace(db, run_id, "TASK_READY", task_id, f"Task {task_id} is READY")
                self._checkpoint(db, run_id, task_id, TaskStatus.READY, "DEPENDENCIES_SATISFIED")
            return cursor.rowcount == 1

    def claim(
        self,
        run_id: str,
        task_id: str,
        *,
        worker_id: str = "anonymous",
        lease_seconds: float = 60.0,
    ) -> TaskRun | None:
        now_dt = utc_now()
        now = now_dt.isoformat()
        lease_token = secrets.token_urlsafe(32)
        lease_expires_at = now_dt + timedelta(seconds=lease_seconds)
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute(
                """UPDATE tasks SET status = ?, updated_at = ?
                   WHERE run_id = ? AND id = ? AND status = ?
                     AND (next_attempt_at IS NULL OR next_attempt_at <= ?)""",
                (TaskStatus.RUNNING, now, run_id, task_id, TaskStatus.READY, now),
            )
            if cursor.rowcount != 1:
                return None
            row = db.execute(
                """SELECT COALESCE(MAX(attempt), 0) AS last_attempt FROM task_runs
                   WHERE run_id = ? AND task_id = ?""",
                (run_id, task_id),
            ).fetchone()
            attempt = int(row["last_attempt"]) + 1
            cursor = db.execute(
                """INSERT INTO task_runs
                   (run_id, task_id, attempt, status, started_at, worker_id,
                    lease_token, lease_expires_at, last_heartbeat_at,
                    last_progress_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id, task_id, attempt, TaskRunStatus.RUNNING, now,
                    worker_id, lease_token, lease_expires_at.isoformat(), now, now,
                ),
            )
            self._trace(db, run_id, "TASK_RUNNING", task_id, f"Task {task_id} claimed (attempt {attempt})")
            self._checkpoint(
                db, run_id, task_id, TaskStatus.RUNNING, "TASK_CLAIMED",
                {"attempt": attempt, "task_run_id": cursor.lastrowid},
            )
            return TaskRun(
                id=cursor.lastrowid, run_id=run_id, task_id=task_id,
                attempt=attempt, status=TaskStatus.RUNNING,
                started_at=now_dt, worker_id=worker_id, lease_token=lease_token,
                lease_expires_at=lease_expires_at, last_heartbeat_at=now_dt,
                last_progress_at=now_dt,
            )

    def succeed(self, task_run: TaskRun, output: str) -> None:
        now = utc_now().isoformat()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            execution = db.execute(
                """UPDATE task_runs SET status = ?, ended_at = ?, output = ?
                   WHERE id = ? AND lease_token = ? AND status = ?
                     AND lease_expires_at > ?""",
                (
                    TaskRunStatus.SUCCEEDED, now, output, task_run.id,
                    task_run.lease_token, TaskRunStatus.RUNNING, now,
                ),
            )
            if execution.rowcount != 1:
                raise StaleExecutionError("execution lease is no longer valid")
            cursor = db.execute(
                """UPDATE tasks SET status = ?, updated_at = ?
                   WHERE run_id = ? AND id = ? AND status = ?""",
                (TaskStatus.SUCCEEDED, now, task_run.run_id, task_run.task_id, TaskStatus.RUNNING),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("invalid RUNNING -> SUCCEEDED transition")
            self._trace(db, task_run.run_id, "TASK_SUCCEEDED", task_run.task_id, f"Task {task_run.task_id} succeeded")
            self._checkpoint(
                db, task_run.run_id, task_run.task_id, TaskStatus.SUCCEEDED,
                "TASK_COMPLETED", {"attempt": task_run.attempt},
            )

    def fail(
        self,
        task_run: TaskRun,
        error: BaseException,
        *,
        classification: ErrorClassification = ErrorClassification.TRANSIENT,
        retry_delay_seconds: float = 0.0,
    ) -> TaskStatus:
        now_dt = utc_now()
        now = now_dt.isoformat()
        stack = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            execution = db.execute(
                """UPDATE task_runs SET status = ?, ended_at = ?, error_type = ?,
                   error_message = ?, stack_trace = ?, error_classification = ?
                   WHERE id = ? AND lease_token = ? AND status = ?
                     AND lease_expires_at > ?""",
                (
                    TaskRunStatus.FAILED, now, type(error).__name__, str(error), stack,
                    classification, task_run.id, task_run.lease_token,
                    TaskRunStatus.RUNNING, now,
                ),
            )
            if execution.rowcount != 1:
                raise StaleExecutionError("execution lease is no longer current")
            row = db.execute(
                """SELECT retry_count, max_retries FROM tasks
                   WHERE run_id = ? AND id = ? AND status = ?""",
                (task_run.run_id, task_run.task_id, TaskStatus.RUNNING),
            ).fetchone()
            if row is None:
                raise RuntimeError("invalid RUNNING -> failure transition")
            retry_count = int(row["retry_count"])
            if (
                classification is ErrorClassification.TRANSIENT
                and retry_count < int(row["max_retries"])
            ):
                status = TaskStatus.READY
                retry_count += 1
                next_attempt_at = (
                    now_dt + timedelta(seconds=max(0.0, retry_delay_seconds))
                ).isoformat()
                event_type = "TASK_RETRY"
                message = f"Task {task_run.task_id} scheduled for retry {retry_count}"
            else:
                status = TaskStatus.FAILED
                next_attempt_at = None
                event_type = "TASK_FAILED"
                reason = (
                    "permanent error" if classification is ErrorClassification.PERMANENT
                    else "exhausted retries"
                )
                message = f"Task {task_run.task_id} {reason}: {error}"
            db.execute(
                """UPDATE tasks SET status = ?, retry_count = ?, updated_at = ?,
                   next_attempt_at = ?
                   WHERE run_id = ? AND id = ?""",
                (
                    status, retry_count, now, next_attempt_at,
                    task_run.run_id, task_run.task_id,
                ),
            )
            self._trace(db, task_run.run_id, event_type, task_run.task_id, message)
            self._checkpoint(
                db, task_run.run_id, task_run.task_id, status, event_type,
                {
                    "attempt": task_run.attempt,
                    "error_type": type(error).__name__,
                    "classification": classification,
                },
            )
            return status

    def abandon(self, task_run: TaskRun, reason: str) -> None:
        """Return a cooperatively cancelled execution to READY without a retry charge."""
        now = utc_now().isoformat()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """UPDATE task_runs SET status = ?, ended_at = ?, error_type = ?,
                   error_message = ? WHERE id = ? AND lease_token = ? AND status = ?""",
                (
                    TaskRunStatus.ABANDONED, now, "CancelledExecution", reason,
                    task_run.id, task_run.lease_token, TaskRunStatus.RUNNING,
                ),
            )
            if db.execute("SELECT changes()").fetchone()[0] != 1:
                return
            cursor = db.execute(
                """UPDATE tasks SET status = ?, updated_at = ?
                   WHERE run_id = ? AND id = ? AND status = ?""",
                (
                    TaskStatus.READY, now, task_run.run_id, task_run.task_id,
                    TaskStatus.RUNNING,
                ),
            )
            if cursor.rowcount != 1:
                return
            self._trace(
                db, task_run.run_id, "TASK_ABANDONED", task_run.task_id,
                f"Task returned to READY: {reason}",
            )
            self._checkpoint(
                db, task_run.run_id, task_run.task_id, TaskStatus.READY,
                "COOPERATIVE_CANCELLATION", {"attempt": task_run.attempt},
            )

    def block(self, run_id: str, task_id: str, reason: str) -> bool:
        now = utc_now().isoformat()
        with self._connection() as db:
            cursor = db.execute(
                """UPDATE tasks SET status = ?, updated_at = ?
                   WHERE run_id = ? AND id = ? AND status IN (?, ?)""",
                (TaskStatus.BLOCKED, now, run_id, task_id, TaskStatus.TODO, TaskStatus.READY),
            )
            if cursor.rowcount:
                self._trace(db, run_id, "TASK_BLOCKED", task_id, reason)
                self._checkpoint(db, run_id, task_id, TaskStatus.BLOCKED, reason)
            return cursor.rowcount == 1

    def set_run_status(self, run_id: str, status: RunStatus) -> None:
        now = utc_now().isoformat()
        with self._connection() as db:
            db.execute("UPDATE runs SET status = ?, updated_at = ? WHERE id = ?", (status, now, run_id))
            self._trace(db, run_id, "RUN_STATUS", None, f"Run is {status}")
            self._checkpoint(db, run_id, None, status, "RUN_STATUS_CHANGED")

    def get_run_status(self, run_id: str) -> RunStatus:
        with self._connection() as db:
            row = db.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id!r}")
        return RunStatus(row["status"])

    def list_task_runs(self, run_id: str, task_id: str | None = None) -> list[TaskRun]:
        query = "SELECT * FROM task_runs WHERE run_id = ?"
        params: tuple[str, ...] = (run_id,)
        if task_id is not None:
            query += " AND task_id = ?"
            params = (run_id, task_id)
        query += " ORDER BY id"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [self._task_run_from_row(row) for row in rows]

    def register_worker(self, worker_id: str) -> WorkerRecord:
        now = utc_now()
        with self._connection() as db:
            db.execute(
                """INSERT INTO workers (id, last_heartbeat_at) VALUES (?, ?)
                   ON CONFLICT(id) DO UPDATE SET last_heartbeat_at=excluded.last_heartbeat_at""",
                (worker_id, now.isoformat()),
            )
        return WorkerRecord(id=worker_id, last_heartbeat_at=now)

    def heartbeat_worker(self, worker_id: str) -> bool:
        with self._connection() as db:
            return db.execute(
                "UPDATE workers SET last_heartbeat_at = ? WHERE id = ?",
                (utc_now().isoformat(), worker_id),
            ).rowcount == 1

    def renew_lease(self, task_run: TaskRun, lease_seconds: float) -> bool:
        now = utc_now()
        expires = now + timedelta(seconds=lease_seconds)
        with self._connection() as db:
            changed = db.execute(
                """UPDATE task_runs SET lease_expires_at = ?, last_heartbeat_at = ?
                   WHERE id = ? AND lease_token = ? AND status = ?
                     AND lease_expires_at > ?""",
                (
                    expires.isoformat(), now.isoformat(), task_run.id,
                    task_run.lease_token, TaskRunStatus.RUNNING, now.isoformat(),
                ),
            ).rowcount == 1
        if changed:
            task_run.lease_expires_at = expires
            task_run.last_heartbeat_at = now
        return changed

    def report_progress(
        self,
        task_run: TaskRun,
        *,
        operation: str | None = None,
        operation_deadline: datetime | None = None,
    ) -> bool:
        now = utc_now()
        with self._connection() as db:
            changed = db.execute(
                """UPDATE task_runs SET last_progress_at = ?, current_operation = ?,
                   operation_deadline = ?
                   WHERE id = ? AND lease_token = ? AND status = ?
                     AND lease_expires_at > ?""",
                (
                    now.isoformat(), operation,
                    operation_deadline.isoformat() if operation_deadline else None,
                    task_run.id, task_run.lease_token, TaskRunStatus.RUNNING,
                    now.isoformat(),
                ),
            ).rowcount == 1
        if changed:
            task_run.last_progress_at = now
            task_run.current_operation = operation
            task_run.operation_deadline = operation_deadline
        return changed

    def reap_stale_executions(
        self,
        run_id: str,
        *,
        worker_timeout_seconds: float,
        progress_timeout_seconds: float,
        charge_retry: bool = True,
    ) -> list[str]:
        now_dt = utc_now()
        now = now_dt.isoformat()
        worker_cutoff = (now_dt - timedelta(seconds=worker_timeout_seconds)).isoformat()
        progress_cutoff = (now_dt - timedelta(seconds=progress_timeout_seconds)).isoformat()
        abandoned: list[str] = []
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                """SELECT tr.id AS task_run_id, tr.task_id, tr.attempt,
                          t.retry_count, t.max_retries,
                          CASE
                            WHEN tr.lease_expires_at IS NULL OR tr.lease_expires_at <= ?
                              THEN 'LEASE_EXPIRED'
                            WHEN w.id IS NULL OR w.last_heartbeat_at <= ?
                              THEN 'WORKER_LOST'
                            WHEN tr.operation_deadline IS NOT NULL
                                 AND tr.operation_deadline <= ?
                              THEN 'OPERATION_TIMEOUT'
                            WHEN tr.operation_deadline IS NULL
                                 AND tr.last_progress_at <= ?
                              THEN 'AGENT_STALLED'
                          END AS reason
                   FROM task_runs tr
                   JOIN tasks t ON t.run_id = tr.run_id AND t.id = tr.task_id
                   LEFT JOIN workers w ON w.id = tr.worker_id
                   WHERE tr.run_id = ? AND tr.status = ? AND t.status = ?
                     AND (
                       tr.lease_expires_at IS NULL OR tr.lease_expires_at <= ?
                       OR w.id IS NULL OR w.last_heartbeat_at <= ?
                       OR (tr.operation_deadline IS NOT NULL AND tr.operation_deadline <= ?)
                       OR (tr.operation_deadline IS NULL AND tr.last_progress_at <= ?)
                     )
                   ORDER BY tr.id""",
                (
                    now, worker_cutoff, now, progress_cutoff, run_id,
                    TaskRunStatus.RUNNING, TaskStatus.RUNNING,
                    now, worker_cutoff, now, progress_cutoff,
                ),
            ).fetchall()
            for row in rows:
                reason = row["reason"]
                changed = db.execute(
                    """UPDATE task_runs SET status = ?, ended_at = ?, error_type = ?,
                       error_message = ? WHERE id = ? AND status = ?""",
                    (
                        TaskRunStatus.ABANDONED, now, reason,
                        f"Execution abandoned: {reason}", row["task_run_id"],
                        TaskRunStatus.RUNNING,
                    ),
                ).rowcount
                if changed != 1:
                    continue
                retry_count = int(row["retry_count"])
                if charge_retry:
                    retry_count += 1
                task_status = (
                    TaskStatus.READY
                    if not charge_retry or retry_count <= int(row["max_retries"])
                    else TaskStatus.FAILED
                )
                db.execute(
                    """UPDATE tasks SET status = ?, retry_count = ?, updated_at = ?,
                       next_attempt_at = NULL
                       WHERE run_id = ? AND id = ? AND status = ?""",
                    (
                        task_status, retry_count, now, run_id, row["task_id"],
                        TaskStatus.RUNNING,
                    ),
                )
                abandoned.append(row["task_id"])
                self._trace(
                    db, run_id, "TASK_ABANDONED", row["task_id"],
                    f"Execution attempt {row['attempt']} abandoned: {reason}",
                    {"attempt": row["attempt"], "reason": reason},
                )
                self._checkpoint(
                    db, run_id, row["task_id"], task_status, reason,
                    {"attempt": row["attempt"]},
                )
        return abandoned

    def recover_abandoned(self, run_id: str) -> list[str]:
        """Recover only executions whose lease/worker ownership is demonstrably stale."""
        abandoned = self.reap_stale_executions(
            run_id, worker_timeout_seconds=60.0, progress_timeout_seconds=86400.0,
            charge_retry=False,
        )
        now = utc_now().isoformat()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            run = db.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run is None:
                raise KeyError(f"unknown run {run_id!r}")
            if RunStatus(run["status"]) in {RunStatus.SUCCEEDED, RunStatus.CANCELLED}:
                return []
            for task_id in abandoned:
                db.execute(
                    """UPDATE task_runs SET error_type = ?,
                       error_message = ?
                       WHERE run_id = ? AND task_id = ? AND status = ?""",
                    (
                        "AbandonedExecution", "Process exited or lease ownership was lost",
                        run_id, task_id, TaskRunStatus.ABANDONED,
                    ),
                )
                self._trace(db, run_id, "TASK_RECOVERED", task_id,
                            f"Abandoned task {task_id} restored to READY")
                self._checkpoint(db, run_id, task_id, TaskStatus.READY,
                                 "ABANDONED_EXECUTION_RECOVERED")
            db.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE id = ?",
                (RunStatus.PENDING, now, run_id),
            )
            self._trace(
                db, run_id, "RECOVERY_PREPARED", None,
                f"Recovery prepared; {len(abandoned)} stale task(s)",
            )
            self._checkpoint(
                db, run_id, None, RunStatus.PENDING, "RECOVERY_PREPARED",
                {"abandoned_tasks": abandoned},
            )
        return abandoned

    def add_artifact(self, artifact: Artifact) -> Artifact:
        with self._connection() as db:
            db.execute(
                """INSERT INTO artifacts
                   (id, run_id, task_id, name, type, path, summary, metadata, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(run_id, task_id, name) DO UPDATE SET
                     type=excluded.type, path=excluded.path, summary=excluded.summary,
                     metadata=excluded.metadata""",
                (
                    artifact.id, artifact.run_id, artifact.task_id, artifact.name,
                    artifact.type, artifact.path, artifact.summary,
                    json.dumps(artifact.metadata), artifact.created_at.isoformat(),
                ),
            )
            row = db.execute(
                "SELECT * FROM artifacts WHERE run_id = ? AND task_id = ? AND name = ?",
                (artifact.run_id, artifact.task_id, artifact.name),
            ).fetchone()
            saved = self._artifact_from_row(row)
            self._trace(
                db, artifact.run_id, "ARTIFACT_REGISTERED", artifact.task_id,
                f"Artifact registered: {artifact.name}", {"artifact_id": saved.id},
            )
        return saved

    def assert_can_publish(self, task_run: TaskRun) -> None:
        with self._connection() as db:
            row = db.execute(
                """SELECT 1 FROM task_runs tr
                   JOIN tasks t ON t.run_id = tr.run_id AND t.id = tr.task_id
                   WHERE tr.id = ? AND tr.lease_token = ? AND tr.status = ?
                     AND t.status = ? AND tr.run_id = ? AND tr.task_id = ?""",
                (
                    task_run.id, task_run.lease_token, TaskRunStatus.SUCCEEDED,
                    TaskStatus.SUCCEEDED, task_run.run_id, task_run.task_id,
                ),
            ).fetchone()
        if row is None:
            raise StaleExecutionError("execution is not authorized to publish artifacts")

    def list_artifacts(self, run_id: str, task_id: str | None = None) -> list[Artifact]:
        query = "SELECT * FROM artifacts WHERE run_id = ?"
        params: tuple[str, ...] = (run_id,)
        if task_id is not None:
            query += " AND task_id = ?"
            params = (run_id, task_id)
        query += " ORDER BY created_at, id"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [self._artifact_from_row(row) for row in rows]

    def save_handoff(self, handoff: Handoff) -> Handoff:
        with self._connection() as db:
            db.execute(
                """INSERT INTO handoffs
                   (run_id, from_task, to_task, summary, artifact_refs,
                    important_facts, constraints_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(run_id, from_task, to_task) DO UPDATE SET
                     summary=excluded.summary, artifact_refs=excluded.artifact_refs,
                     important_facts=excluded.important_facts,
                     constraints_json=excluded.constraints_json""",
                (
                    handoff.run_id, handoff.from_task, handoff.to_task, handoff.summary,
                    json.dumps(handoff.artifact_refs), json.dumps(handoff.important_facts),
                    json.dumps(handoff.constraints), handoff.created_at.isoformat(),
                ),
            )
            row = db.execute(
                """SELECT * FROM handoffs
                   WHERE run_id = ? AND from_task = ? AND to_task = ?""",
                (handoff.run_id, handoff.from_task, handoff.to_task),
            ).fetchone()
            saved = self._handoff_from_row(row)
            self._trace(
                db, handoff.run_id, "HANDOFF_CREATED", handoff.from_task,
                f"Handoff {handoff.from_task} -> {handoff.to_task}",
            )
        return saved

    def list_handoffs(self, run_id: str, to_task: str | None = None) -> list[Handoff]:
        query = "SELECT * FROM handoffs WHERE run_id = ?"
        params: tuple[str, ...] = (run_id,)
        if to_task is not None:
            query += " AND to_task = ?"
            params = (run_id, to_task)
        query += " ORDER BY id"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [self._handoff_from_row(row) for row in rows]

    def list_checkpoints(self, run_id: str) -> list[Checkpoint]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [Checkpoint(
            id=row["id"], run_id=row["run_id"], task_id=row["task_id"],
            status=row["status"], reason=row["reason"], data=json.loads(row["data"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        ) for row in rows]

    def record_tool_call(self, trace: ToolCallTrace) -> ToolCallTrace:
        with self._connection() as db:
            cursor = db.execute(
                """INSERT INTO tool_calls
                   (run_id, task_id, attempt, tool_name, arguments, started_at,
                    ended_at, result, error_type, error_message)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trace.run_id, trace.task_id, trace.attempt, trace.tool_name,
                    json.dumps(trace.arguments, ensure_ascii=False, default=str),
                    trace.started_at.isoformat(), trace.ended_at.isoformat(),
                    json.dumps(trace.result, ensure_ascii=False, default=str),
                    trace.error_type, trace.error_message,
                ),
            )
            trace = trace.model_copy(update={"id": cursor.lastrowid})
            message = f"Tool {trace.tool_name} " + ("failed" if trace.error_type else "completed")
            self._trace(
                db, trace.run_id, "TOOL_CALL", trace.task_id, message,
                {"tool_call_id": trace.id, "attempt": trace.attempt},
            )
        return trace

    def list_tool_calls(self, run_id: str) -> list[ToolCallTrace]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [ToolCallTrace(
            id=row["id"], run_id=row["run_id"], task_id=row["task_id"],
            attempt=row["attempt"], tool_name=row["tool_name"],
            arguments=json.loads(row["arguments"]),
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]),
            result=json.loads(row["result"]) if row["result"] is not None else None,
            error_type=row["error_type"], error_message=row["error_message"],
        ) for row in rows]

    def record_llm_call(self, trace: LLMCallTrace) -> LLMCallTrace:
        with self._connection() as db:
            cursor = db.execute(
                """INSERT INTO llm_calls
                   (run_id, task_id, agent_name, call_type, request_summary,
                    response_summary, model, usage, started_at, ended_at, error)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trace.run_id, trace.task_id, trace.agent_name, trace.call_type,
                    trace.request_summary, trace.response_summary, trace.model,
                    json.dumps(trace.usage), trace.started_at.isoformat(),
                    trace.ended_at.isoformat(), trace.error,
                ),
            )
            trace = trace.model_copy(update={"id": cursor.lastrowid})
            self._trace(
                db, trace.run_id, "LLM_CALL", trace.task_id,
                f"{trace.agent_name} {trace.call_type}", {"llm_call_id": trace.id},
            )
        return trace

    def list_llm_calls(self, run_id: str) -> list[LLMCallTrace]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM llm_calls WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [LLMCallTrace(
            id=row["id"], run_id=row["run_id"], task_id=row["task_id"],
            agent_name=row["agent_name"], call_type=row["call_type"],
            request_summary=row["request_summary"],
            response_summary=row["response_summary"], model=row["model"],
            usage=json.loads(row["usage"]),
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]), error=row["error"],
        ) for row in rows]

    def create_skill_invocation(
        self,
        *,
        skill_name: str,
        skill_content_hash: str,
        run_id: str,
        task_id: str,
        task_attempt: int,
        agent_name: str,
        task_objective: str,
        input_context: dict,
        batch_size: int = 10,
    ) -> SkillInvocation:
        """Create one idempotent invocation and allocate a per-skill sequence."""
        now = utc_now()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                """SELECT * FROM skill_invocations
                   WHERE skill_name = ? AND run_id = ? AND task_id = ?
                     AND task_attempt = ?""",
                (skill_name, run_id, task_id, task_attempt),
            ).fetchone()
            if existing is not None:
                return self._skill_invocation_from_row(existing)
            row = db.execute(
                """SELECT COALESCE(MAX(sequence_no), 0) AS last_sequence
                   FROM skill_invocations WHERE skill_name = ?""",
                (skill_name,),
            ).fetchone()
            sequence_no = int(row["last_sequence"]) + 1
            review_batch = (sequence_no - 1) // batch_size + 1
            cursor = db.execute(
                """INSERT INTO skill_invocations
                   (skill_name, skill_version, skill_content_hash, sequence_no,
                    run_id, task_id, task_attempt, agent_name, task_objective,
                    input_context, status, started_at, review_batch,
                    execution_summary, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    skill_name, skill_content_hash[:12], skill_content_hash,
                    sequence_no, run_id, task_id, task_attempt, agent_name,
                    task_objective,
                    json.dumps(input_context, ensure_ascii=False, default=str),
                    SkillInvocationStatus.PENDING, now.isoformat(), review_batch,
                    "{}", now.isoformat(),
                ),
            )
            saved = db.execute(
                "SELECT * FROM skill_invocations WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return self._skill_invocation_from_row(saved)

    def finalize_skill_invocations(
        self,
        *,
        run_id: str,
        task_id: str,
        task_attempt: int,
        status: SkillInvocationStatus,
        output: str | None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> list[SkillInvocation]:
        """Finalize every skill loaded by one task attempt exactly once."""
        completed = utc_now()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                """SELECT * FROM skill_invocations
                   WHERE run_id = ? AND task_id = ? AND task_attempt = ?
                     AND completed_at IS NULL ORDER BY id""",
                (run_id, task_id, task_attempt),
            ).fetchall()
            for row in rows:
                summary = self._skill_execution_summary(
                    db, row, completed_at=completed, final_status=status
                )
                db.execute(
                    """UPDATE skill_invocations
                       SET output = ?, status = ?, error_type = ?, error_message = ?,
                           completed_at = ?, execution_summary = ?
                       WHERE id = ? AND completed_at IS NULL""",
                    (
                        output, status, error_type, error_message,
                        completed.isoformat(),
                        json.dumps(summary, ensure_ascii=False, default=str), row["id"],
                    ),
                )
            ids = [row["id"] for row in rows]
            saved = (
                db.execute(
                    f"SELECT * FROM skill_invocations WHERE id IN ({','.join('?' for _ in ids)}) ORDER BY id",
                    ids,
                ).fetchall()
                if ids else []
            )
        return [self._skill_invocation_from_row(row) for row in saved]

    @staticmethod
    def _skill_execution_summary(
        db: sqlite3.Connection,
        invocation: sqlite3.Row,
        *,
        completed_at: datetime,
        final_status: SkillInvocationStatus,
    ) -> dict:
        tool_rows = db.execute(
            """SELECT tool_name, arguments, error_type, error_message
               FROM tool_calls WHERE run_id = ? AND task_id = ? AND attempt = ?
               ORDER BY id""",
            (
                invocation["run_id"], invocation["task_id"],
                invocation["task_attempt"],
            ),
        ).fetchall()
        llm_calls = db.execute(
            """SELECT COUNT(*) FROM llm_calls
               WHERE run_id = ? AND task_id = ? AND started_at >= ?""",
            (
                invocation["run_id"], invocation["task_id"],
                invocation["started_at"],
            ),
        ).fetchone()[0]
        artifacts = db.execute(
            """SELECT name, path, summary FROM artifacts
               WHERE run_id = ? AND task_id = ? ORDER BY created_at, id""",
            (invocation["run_id"], invocation["task_id"]),
        ).fetchall()
        failures = [
            {
                "tool": row["tool_name"],
                "error_type": row["error_type"],
                "error_message": row["error_message"],
            }
            for row in tool_rows if row["error_type"]
        ]
        load_count = sum(
            1 for row in tool_rows
            if row["tool_name"] == "load_skill"
            and json.loads(row["arguments"]).get("name") == invocation["skill_name"]
        )
        started = datetime.fromisoformat(invocation["started_at"])
        return {
            "llm_calls": int(llm_calls),
            "tool_calls": len(tool_rows),
            "tool_errors": len(failures),
            "important_tool_failures": failures[:10],
            "repeated_skill_loads": max(0, load_count - 1),
            "retries": max(0, int(invocation["task_attempt"]) - 1),
            "duration_ms": max(0, int((completed_at - started).total_seconds() * 1000)),
            "artifacts": [dict(row) for row in artifacts],
            "final_status": str(final_status),
        }

    def create_skill_review(
        self,
        *,
        skill_name: str,
        batch_no: int,
        batch_size: int,
        base_skill_hash: str,
        base_skill_content: str,
    ) -> SkillReview:
        from_sequence = (batch_no - 1) * batch_size + 1
        to_sequence = batch_no * batch_size
        now = utc_now()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT OR IGNORE INTO skill_reviews
                   (skill_name, batch_no, from_sequence, to_sequence,
                    base_skill_hash, base_skill_content, review_report, status,
                    created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    skill_name, batch_no, from_sequence, to_sequence,
                    base_skill_hash, base_skill_content, "{}",
                    SkillReviewStatus.PENDING, now.isoformat(),
                ),
            )
            row = db.execute(
                "SELECT * FROM skill_reviews WHERE skill_name = ? AND batch_no = ?",
                (skill_name, batch_no),
            ).fetchone()
        return self._skill_review_from_row(row)

    def claim_ready_skill_review(
        self, skill_name: str, *, batch_size: int = 10
    ) -> SkillReview | None:
        """Atomically claim the oldest exact, complete, non-overlapping batch."""
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            reviews = db.execute(
                """SELECT * FROM skill_reviews WHERE skill_name = ?
                   AND status IN (?, ?) ORDER BY batch_no""",
                (
                    skill_name, SkillReviewStatus.PENDING,
                    SkillReviewStatus.FAILED,
                ),
            ).fetchall()
            selected = None
            for review in reviews:
                count = db.execute(
                    """SELECT COUNT(*) FROM skill_invocations
                       WHERE skill_name = ? AND sequence_no BETWEEN ? AND ?
                         AND completed_at IS NOT NULL""",
                    (
                        skill_name, review["from_sequence"], review["to_sequence"],
                    ),
                ).fetchone()[0]
                if int(count) == batch_size:
                    selected = review
                    break
            if selected is None:
                return None
            changed = db.execute(
                """UPDATE skill_reviews SET status = ?, error_message = NULL
                   WHERE id = ? AND status IN (?, ?)""",
                (
                    SkillReviewStatus.REVIEWING, selected["id"],
                    SkillReviewStatus.PENDING, SkillReviewStatus.FAILED,
                ),
            ).rowcount
            if changed != 1:
                return None
            row = db.execute(
                "SELECT * FROM skill_reviews WHERE id = ?", (selected["id"],)
            ).fetchone()
        return self._skill_review_from_row(row)

    def finish_skill_review(
        self,
        review_id: int,
        *,
        status: SkillReviewStatus,
        decision: SkillReviewDecision | None,
        review_report: dict,
        candidate_skill_content: str | None = None,
        candidate_skill_hash: str | None = None,
        error_message: str | None = None,
        applied: bool = False,
    ) -> SkillReview:
        applied_at = utc_now().isoformat() if applied else None
        with self._connection() as db:
            db.execute(
                """UPDATE skill_reviews SET status = ?, decision = ?,
                   review_report = ?, candidate_skill_content = ?,
                   candidate_skill_hash = ?, error_message = ?, applied_at = ?
                   WHERE id = ?""",
                (
                    status, decision,
                    json.dumps(review_report, ensure_ascii=False, default=str),
                    candidate_skill_content, candidate_skill_hash, error_message,
                    applied_at, review_id,
                ),
            )
            row = db.execute(
                "SELECT * FROM skill_reviews WHERE id = ?", (review_id,)
            ).fetchone()
        return self._skill_review_from_row(row)

    def list_skill_invocations(
        self, skill_name: str | None = None
    ) -> list[SkillInvocation]:
        query = "SELECT * FROM skill_invocations"
        params: tuple = ()
        if skill_name is not None:
            query += " WHERE skill_name = ?"
            params = (skill_name,)
        query += " ORDER BY skill_name, sequence_no"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [self._skill_invocation_from_row(row) for row in rows]

    def list_skill_reviews(self, skill_name: str | None = None) -> list[SkillReview]:
        query = "SELECT * FROM skill_reviews"
        params: tuple = ()
        if skill_name is not None:
            query += " WHERE skill_name = ?"
            params = (skill_name,)
        query += " ORDER BY skill_name, batch_no"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [self._skill_review_from_row(row) for row in rows]

    def skill_stats(self) -> list[dict]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT i.skill_name, COUNT(*) AS calls,
                          (SELECT COUNT(*) FROM skill_reviews r
                           WHERE r.skill_name = i.skill_name
                             AND r.status IN (?, ?, ?)) AS reviews
                   FROM skill_invocations i
                   GROUP BY i.skill_name ORDER BY i.skill_name""",
                (
                    SkillReviewStatus.ACCEPTED, SkillReviewStatus.REJECTED,
                    SkillReviewStatus.FAILED,
                ),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_memory(
        self, memory_type: MemoryType, content: str, metadata: dict | None = None
    ) -> MemoryRecord:
        now = utc_now()
        with self._connection() as db:
            cursor = db.execute(
                """INSERT INTO memories (type, content, metadata, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    memory_type, content, json.dumps(metadata or {}, ensure_ascii=False),
                    now.isoformat(), now.isoformat(),
                ),
            )
        return MemoryRecord(
            id=cursor.lastrowid, type=memory_type, content=content,
            metadata=metadata or {}, created_at=now, updated_at=now,
        )

    def list_memories(self, memory_type: MemoryType | None = None) -> list[MemoryRecord]:
        query = "SELECT * FROM memories"
        params: tuple[str, ...] = ()
        if memory_type is not None:
            query += " WHERE type = ?"
            params = (str(memory_type),)
        query += " ORDER BY id"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [MemoryRecord(
            id=row["id"], type=MemoryType(row["type"]), content=row["content"],
            metadata=json.loads(row["metadata"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        ) for row in rows]

    def delete_memory(self, memory_id: int) -> bool:
        with self._connection() as db:
            return db.execute("DELETE FROM memories WHERE id = ?", (memory_id,)).rowcount == 1

    def add_instruction(self, content: str) -> UserInstruction:
        now = utc_now()
        with self._connection() as db:
            cursor = db.execute(
                "INSERT INTO user_instructions (content, created_at) VALUES (?, ?)",
                (content, now.isoformat()),
            )
        return UserInstruction(id=cursor.lastrowid, content=content, created_at=now)

    def list_instructions(self) -> list[UserInstruction]:
        with self._connection() as db:
            rows = db.execute("SELECT * FROM user_instructions ORDER BY id").fetchall()
        return [UserInstruction(
            id=row["id"], content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
        ) for row in rows]

    def delete_instruction(self, instruction_id: int) -> bool:
        with self._connection() as db:
            return db.execute(
                "DELETE FROM user_instructions WHERE id = ?", (instruction_id,)
            ).rowcount == 1

    def apply_replan(
        self,
        run_id: str,
        plan: Plan,
        *,
        new_ids: set[str],
        cancel_ids: set[str],
        reset_ids: set[str],
    ) -> None:
        now = utc_now().isoformat()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = {
                row["id"]: TaskStatus(row["status"])
                for row in db.execute(
                    "SELECT id, status FROM tasks WHERE run_id = ?", (run_id,)
                ).fetchall()
            }
            for item in plan.tasks:
                if item.id in new_ids:
                    workspace = f".workchestra/runs/{run_id}/tasks/{item.id}"
                    db.execute(
                        """INSERT INTO tasks
                           (run_id, id, title, objective, assignee, dependencies,
                            status, retry_count, max_retries, expected_output,
                            workspace_path, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            run_id, item.id, item.title, item.objective, item.assignee,
                            json.dumps(item.dependencies), TaskStatus.TODO, 0,
                            item.max_retries, item.expected_output, workspace, now, now,
                        ),
                    )
                elif existing.get(item.id) is not TaskStatus.SUCCEEDED:
                    db.execute(
                        """UPDATE tasks SET title = ?, objective = ?, assignee = ?,
                           dependencies = ?, max_retries = ?, expected_output = ?, updated_at = ?
                           WHERE run_id = ? AND id = ?""",
                        (
                            item.title, item.objective, item.assignee,
                            json.dumps(item.dependencies), item.max_retries,
                            item.expected_output, now, run_id, item.id,
                        ),
                    )
            for task_id in reset_ids:
                db.execute(
                    """UPDATE tasks SET status = ?, retry_count = 0,
                       next_attempt_at = NULL, updated_at = ?
                       WHERE run_id = ? AND id = ? AND status IN (?, ?, ?, ?)""",
                    (
                        TaskStatus.TODO, now, run_id, task_id, TaskStatus.TODO,
                        TaskStatus.READY, TaskStatus.FAILED, TaskStatus.BLOCKED,
                    ),
                )
            for task_id in cancel_ids:
                cursor = db.execute(
                    """UPDATE tasks SET status = ?, updated_at = ?
                       WHERE run_id = ? AND id = ? AND status != ?""",
                    (TaskStatus.CANCELLED, now, run_id, task_id, TaskStatus.SUCCEEDED),
                )
                if cursor.rowcount != 1:
                    raise ValueError(f"cannot cancel task {task_id!r}")
            db.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE id = ?",
                (RunStatus.PENDING, now, run_id),
            )
            data = {
                "new_tasks": sorted(new_ids), "cancelled": sorted(cancel_ids),
                "reset": sorted(reset_ids),
            }
            self._trace(db, run_id, "REPLAN_APPLIED", None, "Incremental replan applied", data)
            self._checkpoint(db, run_id, None, RunStatus.PENDING, "REPLAN_APPLIED", data)

    def list_trace(self, run_id: str) -> list[TraceEvent]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM trace_events WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [TraceEvent(
            id=row["id"], run_id=row["run_id"], task_id=row["task_id"],
            event_type=row["event_type"], message=row["message"],
            data=json.loads(row["data"]), created_at=datetime.fromisoformat(row["created_at"]),
        ) for row in rows]

    @staticmethod
    def _trace(
        db: sqlite3.Connection,
        run_id: str,
        event_type: str,
        task_id: str | None,
        message: str,
        data: dict | None = None,
    ) -> None:
        db.execute(
            """INSERT INTO trace_events
               (run_id, task_id, event_type, message, data, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run_id, task_id, event_type, message, json.dumps(data or {}), utc_now().isoformat()),
        )

    @staticmethod
    def _checkpoint(
        db: sqlite3.Connection,
        run_id: str,
        task_id: str | None,
        status: str,
        reason: str,
        data: dict | None = None,
    ) -> None:
        db.execute(
            """INSERT INTO checkpoints
               (run_id, task_id, status, reason, data, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                run_id, task_id, str(status), reason,
                json.dumps(data or {}), utc_now().isoformat(),
            ),
        )

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> Task:
        return Task(
            id=row["id"], run_id=row["run_id"], title=row["title"],
            objective=row["objective"], assignee=row["assignee"],
            dependencies=json.loads(row["dependencies"]), status=TaskStatus(row["status"]),
            retry_count=row["retry_count"], max_retries=row["max_retries"],
            expected_output=row["expected_output"], workspace_path=row["workspace_path"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            next_attempt_at=(
                datetime.fromisoformat(row["next_attempt_at"])
                if row["next_attempt_at"] else None
            ),
        )

    @staticmethod
    def _task_run_from_row(row: sqlite3.Row) -> TaskRun:
        return TaskRun(
            id=row["id"], run_id=row["run_id"], task_id=row["task_id"],
            attempt=row["attempt"], status=TaskStatus(row["status"]),
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=(datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None),
            output=row["output"], error_type=row["error_type"],
            error_message=row["error_message"], tool_output=row["tool_output"],
            stack_trace=row["stack_trace"],
            worker_id=row["worker_id"] or "legacy",
            lease_token=row["lease_token"] or "",
            lease_expires_at=(
                datetime.fromisoformat(row["lease_expires_at"])
                if row["lease_expires_at"] else datetime.fromisoformat(row["started_at"])
            ),
            last_heartbeat_at=(
                datetime.fromisoformat(row["last_heartbeat_at"])
                if row["last_heartbeat_at"] else datetime.fromisoformat(row["started_at"])
            ),
            last_progress_at=(
                datetime.fromisoformat(row["last_progress_at"])
                if row["last_progress_at"] else datetime.fromisoformat(row["started_at"])
            ),
            current_operation=row["current_operation"],
            operation_deadline=(
                datetime.fromisoformat(row["operation_deadline"])
                if row["operation_deadline"] else None
            ),
            error_classification=(
                ErrorClassification(row["error_classification"])
                if row["error_classification"] else None
            ),
        )

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row) -> Artifact:
        return Artifact(
            id=row["id"], run_id=row["run_id"], task_id=row["task_id"],
            name=row["name"], type=row["type"], path=row["path"],
            summary=row["summary"], metadata=json.loads(row["metadata"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _handoff_from_row(row: sqlite3.Row) -> Handoff:
        return Handoff(
            id=row["id"], run_id=row["run_id"], from_task=row["from_task"],
            to_task=row["to_task"], summary=row["summary"],
            artifact_refs=json.loads(row["artifact_refs"]),
            important_facts=json.loads(row["important_facts"]),
            constraints=json.loads(row["constraints_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _skill_invocation_from_row(row: sqlite3.Row) -> SkillInvocation:
        return SkillInvocation(
            id=row["id"], skill_name=row["skill_name"],
            skill_version=row["skill_version"],
            skill_content_hash=row["skill_content_hash"],
            sequence_no=row["sequence_no"], run_id=row["run_id"],
            task_id=row["task_id"], task_attempt=row["task_attempt"],
            agent_name=row["agent_name"], task_objective=row["task_objective"],
            input_context=json.loads(row["input_context"]), output=row["output"],
            status=SkillInvocationStatus(row["status"]),
            error_type=row["error_type"], error_message=row["error_message"],
            started_at=datetime.fromisoformat(row["started_at"]),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"] else None
            ),
            review_batch=row["review_batch"],
            execution_summary=json.loads(row["execution_summary"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _skill_review_from_row(row: sqlite3.Row) -> SkillReview:
        return SkillReview(
            id=row["id"], skill_name=row["skill_name"], batch_no=row["batch_no"],
            from_sequence=row["from_sequence"], to_sequence=row["to_sequence"],
            base_skill_hash=row["base_skill_hash"],
            base_skill_content=row["base_skill_content"],
            review_report=json.loads(row["review_report"]),
            decision=(
                SkillReviewDecision(row["decision"]) if row["decision"] else None
            ),
            candidate_skill_content=row["candidate_skill_content"],
            candidate_skill_hash=row["candidate_skill_hash"],
            status=SkillReviewStatus(row["status"]),
            error_message=row["error_message"],
            created_at=datetime.fromisoformat(row["created_at"]),
            applied_at=(
                datetime.fromisoformat(row["applied_at"])
                if row["applied_at"] else None
            ),
        )
