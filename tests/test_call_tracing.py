import asyncio

import pytest

from workchestra.agents.profiles import AgentProfile, AgentProfileRegistry
from workchestra.agents.runtime import AgentRuntime
from workchestra.core.models import Plan, Task, TaskPlan, ToolExecutionContext
from workchestra.llm.mock import MockLLMProvider
from workchestra.llm.models import LLMResponse, ToolCall
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.tools import FunctionTool, ToolRegistry


def setup_repository(tmp_path):
    repository = SQLiteTaskRepository(tmp_path / "trace.db")
    repository.create_run(
        "run_1", "trace", Plan(tasks=[TaskPlan(id="A", title="A", objective="A")])
    )
    return repository


def context() -> ToolExecutionContext:
    return ToolExecutionContext(
        run_id="run_1", task_id="A", attempt=1, workspace_path="workspace/A"
    )


def test_tool_success_and_failure_are_persisted(tmp_path) -> None:
    repository = setup_repository(tmp_path)
    registry = ToolRegistry([
        FunctionTool(
            name="echo", description="echo", input_schema={"type": "object"},
            function=lambda value: value,
        )
    ], trace_recorder=repository)

    assert asyncio.run(registry.execute("echo", {"value": "ok"}, ["echo"], context())) == "ok"
    with pytest.raises(PermissionError):
        asyncio.run(registry.execute("echo", {}, [], context()))

    traces = repository.list_tool_calls("run_1")
    assert len(traces) == 2
    assert traces[0].result == "ok"
    assert traces[1].error_type == "PermissionError"
    assert sum(event.event_type == "TOOL_CALL" for event in repository.list_trace("run_1")) == 2


def test_agent_llm_and_tool_calls_share_run_trace(tmp_path) -> None:
    repository = setup_repository(tmp_path)
    profiles = AgentProfileRegistry([AgentProfile(
        name="test", description="test", system_prompt="test", allowed_tools=["echo"]
    )])
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[ToolCall(
            id="one", name="echo", arguments={"value": "evidence"}
        )]),
        LLMResponse(content="finished", model="mock-model", usage={"total_tokens": 3}),
    ])
    tools = ToolRegistry([
        FunctionTool(
            name="echo", description="echo", input_schema={"type": "object"},
            function=lambda value: value,
        )
    ], trace_recorder=repository)
    runtime = AgentRuntime(
        provider, profiles, tools, trace_recorder=repository
    )
    task = Task(
        id="A", run_id="run_1", title="A", objective="A", assignee="test",
        workspace_path="workspace/A",
    )

    assert asyncio.run(runtime.execute(task, 1)).output == "finished"
    assert len(repository.list_llm_calls("run_1")) == 2
    assert len(repository.list_tool_calls("run_1")) == 1
    event_types = [event.event_type for event in repository.list_trace("run_1")]
    assert event_types[-3:] == ["LLM_CALL", "TOOL_CALL", "LLM_CALL"]
