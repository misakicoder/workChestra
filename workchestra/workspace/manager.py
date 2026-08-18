from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from workchestra.core.models import Plan
from workchestra.core.models import utc_now


class WorkspacePathError(ValueError):
    pass


class WorkspaceManager:
    def __init__(self, root: str | Path = ".workchestra") -> None:
        self.root = Path(root)

    def create_run(self, run_id: str, objective: str, plan: Plan) -> Path:
        run_root = self.run_path(run_id)
        (run_root / "logs").mkdir(parents=True, exist_ok=True)
        (run_root / "artifacts").mkdir(parents=True, exist_ok=True)
        for task in plan.tasks:
            self.task_path(run_id, task.id).mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(run_root / "metadata.json", {
            "run_id": run_id,
            "objective": objective,
            "created_at": utc_now().isoformat(),
            "plan": plan.model_dump(mode="json"),
        })
        return run_root

    def update_plan(self, run_id: str, plan: Plan) -> None:
        path = self.run_path(run_id) / "metadata.json"
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        data["plan"] = plan.model_dump(mode="json")
        data.setdefault("replans", []).append({
            "created_at": utc_now().isoformat(),
            "task_ids": [task.id for task in plan.tasks],
        })
        self._write_json_atomic(path, data)

    def run_path(self, run_id: str) -> Path:
        return self.root / "runs" / self._safe_segment(run_id)

    def task_path(self, run_id: str, task_id: str) -> Path:
        return self.run_path(run_id) / "tasks" / self._safe_segment(task_id)

    def write_task_file(
        self, run_id: str, task_id: str, relative_path: str, content: str
    ) -> Path:
        target = self.resolve_task_path(run_id, task_id, relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
        return target

    def resolve_task_path(self, run_id: str, task_id: str, relative_path: str) -> Path:
        if Path(relative_path).is_absolute():
            raise WorkspacePathError("task file path must be relative")
        task_root = self.task_path(run_id, task_id).resolve()
        target = (task_root / relative_path).resolve()
        if not target.is_relative_to(task_root):
            raise WorkspacePathError("task file path escapes its workspace")
        return target

    @staticmethod
    def _safe_segment(value: str) -> str:
        if not value or value in {".", ".."} or "/" in value or "\\" in value:
            raise WorkspacePathError(f"unsafe workspace segment: {value!r}")
        return value

    @staticmethod
    def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)
