import asyncio

from workchestra.agents.lead import LeadAgent
from workchestra.agents.profiles import builtin_profiles
from workchestra.agents.runtime import AgentRuntime
from workchestra.core.models import RunStatus, TaskStatus
from workchestra.llm.mock import MockLLMProvider
from workchestra.llm.models import LLMResponse
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.service import WorkchestraService, demo_plan
from workchestra.tools.registry import ToolRegistry


def test_lead_plan_to_shared_agent_runtime_end_to_end(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repository = SQLiteTaskRepository(tmp_path / "state.db")
    service = WorkchestraService(repository)
    profiles = builtin_profiles()
    lead = LeadAgent(MockLLMProvider([demo_plan().model_dump_json()]), profiles)
    worker_provider = MockLLMProvider(
        responder=lambda messages, tools: LLMResponse(content="completed")
    )
    worker = AgentRuntime(
        worker_provider, profiles, ToolRegistry(), handoffs=service.artifacts
    )

    run_id, status, plan = asyncio.run(
        service.plan_and_execute(
            "Complete a multi-step task", lead, worker
        )
    )

    assert status is RunStatus.SUCCEEDED
    assert len(plan.tasks) == 4
    assert all(task.status is TaskStatus.SUCCEEDED for task in repository.list_tasks(run_id))
    assert len(repository.list_artifacts(run_id)) == 4
    assert len(repository.list_handoffs(run_id)) == 4
    assert {call[1][0].content.split(".")[0] for call in worker_provider.calls} == {
        "You are GeneralAgent",
        "You are ResearchAgent",
        "You are DocumentAgent",
        "You are ReviewerAgent",
    }
    reviewer_call = next(
        call for call in worker_provider.calls
        if call[1][0].content.startswith("You are ReviewerAgent")
    )
    assert "From task B:" in reviewer_call[1][1].content
    assert "From task C:" in reviewer_call[1][1].content
