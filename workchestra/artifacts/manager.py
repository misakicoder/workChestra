from __future__ import annotations

from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

from workchestra.core.models import Artifact, Handoff, Task, TaskRun, WorkerResult
from workchestra.workspace import WorkspaceManager


class ArtifactHandoffRepository(Protocol):
    def assert_can_publish(self, task_run: TaskRun) -> None: ...
    def add_artifact(self, artifact: Artifact) -> Artifact: ...
    def save_handoff(self, handoff: Handoff) -> Handoff: ...
    def list_handoffs(self, run_id: str, to_task: str | None = None) -> list[Handoff]: ...


class ArtifactManager:
    """Persists task results as files and passes only compact references downstream."""

    def __init__(
        self, repository: ArtifactHandoffRepository, workspace: WorkspaceManager
    ) -> None:
        self.repository = repository
        self.workspace = workspace

    def record_result(
        self, task: Task, result: WorkerResult, dependent_ids: list[str],
        task_run: TaskRun,
    ) -> Artifact:
        # Fence before touching the filesystem so a stale Worker cannot overwrite
        # the artifact produced by a newer attempt.
        self.repository.assert_can_publish(task_run)
        path = self.workspace.write_task_file(
            task.run_id, task.id, "result.md", result.output
        )
        artifact = self.repository.add_artifact(Artifact(
            id=f"artifact_{uuid5(NAMESPACE_URL, f'{task.run_id}:{task.id}:result.md').hex}",
            run_id=task.run_id,
            task_id=task.id,
            name="result.md",
            type="task_result",
            path=str(path),
            summary=self._summary(result.output),
            metadata=result.metadata,
        ))
        for dependent_id in dependent_ids:
            self.repository.save_handoff(Handoff(
                run_id=task.run_id,
                from_task=task.id,
                to_task=dependent_id,
                summary=artifact.summary,
                artifact_refs=[artifact.id],
                important_facts=[str(fact) for fact in result.metadata.get("important_facts", [])],
                constraints=[str(item) for item in result.metadata.get("constraints", [])],
            ))
        return artifact

    def context_for(self, run_id: str, task_id: str) -> str:
        handoffs = self.repository.list_handoffs(run_id, to_task=task_id)
        if not handoffs:
            return ""
        sections = []
        for handoff in handoffs:
            sections.append(
                f"From task {handoff.from_task}:\n"
                f"Summary: {handoff.summary}\n"
                f"Artifact refs: {', '.join(handoff.artifact_refs) or 'none'}\n"
                f"Important facts: {'; '.join(handoff.important_facts) or 'none'}\n"
                f"Constraints: {'; '.join(handoff.constraints) or 'none'}"
            )
        return "\n\n".join(sections)

    @staticmethod
    def _summary(output: str, limit: int = 800) -> str:
        compact = " ".join(output.split())
        return compact if len(compact) <= limit else compact[: limit - 1] + "…"
