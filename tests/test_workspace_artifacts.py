import asyncio
import json

import pytest

from workchestra.core.models import Plan, TaskPlan
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.runtime.worker import MockWorker
from workchestra.service import WorkchestraService
from workchestra.workspace import WorkspaceManager
from workchestra.workspace.manager import WorkspacePathError


def two_task_plan() -> Plan:
    return Plan(tasks=[
        TaskPlan(id="A", title="Collect", objective="Collect facts"),
        TaskPlan(id="B", title="Write", objective="Write result", dependencies=["A"]),
    ])


def test_workspace_metadata_artifacts_and_handoff(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repository = SQLiteTaskRepository(tmp_path / ".workchestra" / "state.db")
    service = WorkchestraService(repository)

    run_id, _ = asyncio.run(
        service.execute("produce a report", two_task_plan(), MockWorker())
    )

    run_root = tmp_path / ".workchestra" / "runs" / run_id
    metadata = json.loads((run_root / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["objective"] == "produce a report"
    assert [task["id"] for task in metadata["plan"]["tasks"]] == ["A", "B"]
    artifacts = repository.list_artifacts(run_id)
    assert len(artifacts) == 2
    assert all((run_root / "tasks" / item.task_id / "result.md").is_file() for item in artifacts)
    handoff = repository.list_handoffs(run_id, to_task="B")[0]
    assert handoff.from_task == "A"
    assert handoff.artifact_refs == [artifacts[0].id]
    assert "A completed" in service.artifacts.context_for(run_id, "B")


@pytest.mark.parametrize("path", ["../escape.txt", "../../outside.txt", "/tmp/absolute"])
def test_task_workspace_rejects_path_escape(tmp_path, path: str) -> None:
    workspace = WorkspaceManager(tmp_path / ".workchestra")
    with pytest.raises(WorkspacePathError):
        workspace.resolve_task_path("run_1", "A", path)
