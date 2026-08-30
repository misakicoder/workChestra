from typer.testing import CliRunner

from workchestra.cli import app
from workchestra.conversation import ConversationSession, final_output
from workchestra.core.models import Plan, TaskPlan
from workchestra.persistence.sqlite import SQLiteTaskRepository


def test_conversation_objective_includes_previous_turns() -> None:
    session = ConversationSession()
    assert session.objective("first request") == "first request"

    session.add("first request", "first answer", "run_1")
    objective = session.objective("follow up")

    assert "User: first request" in objective
    assert "Assistant: first answer" in objective
    assert objective.endswith("Latest user request:\nfollow up")


def test_final_output_returns_successful_leaf_task(tmp_path) -> None:
    repository = SQLiteTaskRepository(tmp_path / "state.db")
    plan = Plan(tasks=[
        TaskPlan(id="A", title="Draft", objective="draft"),
        TaskPlan(id="B", title="Final", objective="final", dependencies=["A"]),
    ])
    repository.create_run("run_1", "test", plan)
    repository.set_ready("run_1", "A")
    first = repository.claim("run_1", "A", lease_seconds=60)
    assert first is not None
    repository.succeed(first, "intermediate")
    repository.set_ready("run_1", "B")
    second = repository.claim("run_1", "B", lease_seconds=60)
    assert second is not None
    repository.succeed(second, "final answer")

    assert final_output(repository, "run_1") == "final answer"


def test_bare_command_launches_interactive_mode() -> None:
    result = CliRunner().invoke(app, ["--provider", "mock"], input="/exit\n")

    assert result.exit_code == 0
    assert "multi-agent workspace" in result.stdout
    assert "Bye." in result.stdout
