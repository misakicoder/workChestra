from __future__ import annotations

from dataclasses import dataclass, field

from workchestra.core.models import TaskStatus
from workchestra.persistence.sqlite import SQLiteTaskRepository


@dataclass(frozen=True)
class ConversationTurn:
    user: str
    assistant: str
    run_id: str


@dataclass
class ConversationSession:
    """In-process conversation context used by the interactive CLI."""

    turns: list[ConversationTurn] = field(default_factory=list)
    max_turns: int = 8
    max_chars_per_message: int = 4_000

    def objective(self, user_message: str) -> str:
        """Build a self-contained objective while keeping recent chat context."""
        message = user_message.strip()
        if not self.turns:
            return message

        history: list[str] = []
        for turn in self.turns[-self.max_turns :]:
            history.extend([
                f"User: {self._clip(turn.user)}",
                f"Assistant: {self._clip(turn.assistant)}",
            ])
        return (
            "Continue the following multi-turn conversation. Use prior turns as context, "
            "but perform only the user's latest request.\n\n"
            "Conversation so far:\n"
            + "\n".join(history)
            + f"\n\nLatest user request:\n{message}"
        )

    def add(self, user: str, assistant: str, run_id: str) -> None:
        self.turns.append(ConversationTurn(user.strip(), assistant.strip(), run_id))

    def clear(self) -> None:
        self.turns.clear()

    def _clip(self, value: str) -> str:
        if len(value) <= self.max_chars_per_message:
            return value
        return value[: self.max_chars_per_message] + "…"


def final_output(repository: SQLiteTaskRepository, run_id: str) -> str:
    """Return outputs of successful leaf tasks, which represent the final response."""
    tasks = repository.list_tasks(run_id)
    depended_on = {
        dependency for task in tasks for dependency in task.dependencies
    }
    leaves = [
        task for task in tasks
        if task.id not in depended_on and task.status is TaskStatus.SUCCEEDED
    ]
    outputs: list[tuple[str, str]] = []
    for task in leaves:
        completed = [run for run in repository.list_task_runs(run_id, task.id) if run.output]
        if completed:
            outputs.append((task.title, completed[-1].output or ""))

    if not outputs:
        return "任务已执行，但没有生成可展示的最终结果。"
    if len(outputs) == 1:
        return outputs[0][1]
    return "\n\n".join(f"### {title}\n{output}" for title, output in outputs)
