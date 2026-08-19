import asyncio

import pytest

from workchestra.agents.profiles import AgentProfile, AgentProfileRegistry
from workchestra.agents.runtime import AgentIterationLimitError, AgentRuntime
from workchestra.core.models import Task
from workchestra.llm.mock import MockLLMProvider
from workchestra.llm.models import LLMResponse, ToolCall
from workchestra.tools import FunctionTool, ToolRegistry


def profile_registry(allowed_tools: list[str]) -> AgentProfileRegistry:
    return AgentProfileRegistry([AgentProfile(
        name="test",
        description="Test worker",
        system_prompt="Complete the test task.",
        allowed_tools=allowed_tools,
    )])


def task() -> Task:
    return Task(
        id="A",
        run_id="run_1",
        title="Add values",
        objective="Add two and three",
        assignee="test",
        workspace_path=".workchestra/runs/run_1/tasks/A",
    )


def add_tool() -> FunctionTool:
    return FunctionTool(
        name="add",
        description="Add two integers",
        input_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        function=lambda a, b: a + b,
    )


def test_react_loop_executes_tool_then_returns_final_result() -> None:
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 3})]),
        LLMResponse(content="The result is 5."),
    ])
    runtime = AgentRuntime(
        provider, profile_registry(["add"]), ToolRegistry([add_tool()])
    )

    result = asyncio.run(runtime.execute(task(), 1))

    assert result.output == "The result is 5."
    assert result.metadata == {"profile": "test", "tool_calls": 1}
    tool_message = provider.calls[1][1][-1]
    assert tool_message.role == "tool"
    assert '"result": 5' in tool_message.content


def test_runtime_reports_llm_and_tool_progress_with_deadlines() -> None:
    class ProgressContext:
        def __init__(self) -> None:
            self.events = []

        def progress(self, operation=None, *, timeout_seconds=None):
            self.events.append((operation, timeout_seconds))
            return True

        def operation_finished(self):
            self.events.append((None, None))
            return True

    provider = MockLLMProvider([
        LLMResponse(tool_calls=[
            ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 3})
        ]),
        LLMResponse(content="done"),
    ])
    runtime = AgentRuntime(
        provider, profile_registry(["add"]), ToolRegistry([add_tool()]),
        llm_operation_timeout=30,
        tool_operation_timeout=90,
    )
    context = ProgressContext()

    asyncio.run(runtime.execute(task(), 1, context))

    assert context.events == [
        ("llm.tool_call", 30), (None, None),
        ("tool:add", 90), (None, None),
        ("llm.tool_call", 30), (None, None),
    ]


def test_tool_permission_error_is_returned_as_observation() -> None:
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[ToolCall(id="call_1", name="add", arguments={"a": 1, "b": 2})]),
        LLMResponse(content="I cannot use that tool."),
    ])
    runtime = AgentRuntime(provider, profile_registry([]), ToolRegistry([add_tool()]))

    result = asyncio.run(runtime.execute(task(), 1))

    assert result.output == "I cannot use that tool."
    observation = provider.calls[1][1][-1].content
    assert "PermissionError" in observation
    assert '"ok": false' in observation


def test_agent_iteration_limit_stops_infinite_tool_loop() -> None:
    call = LLMResponse(
        tool_calls=[ToolCall(id="repeat", name="add", arguments={"a": 1, "b": 1})]
    )
    provider = MockLLMProvider([call, call])
    runtime = AgentRuntime(
        provider,
        profile_registry(["add"]),
        ToolRegistry([add_tool()]),
        max_iterations=2,
    )

    with pytest.raises(AgentIterationLimitError):
        asyncio.run(runtime.execute(task(), 1))


def test_tool_calls_are_deduplicated_and_limited_per_turn() -> None:
    executions = []
    tool = FunctionTool(
        name="track",
        description="Track a value",
        input_schema={"type": "object"},
        function=lambda value: executions.append(value) or value,
    )
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[
            ToolCall(id="one", name="track", arguments={"value": 1}),
            ToolCall(id="duplicate", name="track", arguments={"value": 1}),
            ToolCall(id="two", name="track", arguments={"value": 2}),
            ToolCall(id="limited", name="track", arguments={"value": 3}),
        ]),
        LLMResponse(content="done"),
    ])
    runtime = AgentRuntime(
        provider,
        profile_registry(["track"]),
        ToolRegistry([tool]),
        max_tool_calls_per_turn=2,
    )

    result = asyncio.run(runtime.execute(task(), 1))

    assert executions == [1, 2]
    assert result.metadata["tool_calls"] == 4
    observations = provider.calls[1][1][-4:]
    assert all(message.role == "tool" for message in observations)
    assert "DuplicateToolCall" in observations[1].content
    assert "ToolCallLimitExceeded" in observations[3].content


def test_tool_observation_is_bounded() -> None:
    tool = FunctionTool(
        name="large",
        description="Return a large result",
        input_schema={"type": "object"},
        function=lambda: "x" * 2_000,
    )
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[ToolCall(id="large", name="large")]),
        LLMResponse(content="done"),
    ])
    runtime = AgentRuntime(
        provider,
        profile_registry(["large"]),
        ToolRegistry([tool]),
        max_observation_characters=300,
    )

    asyncio.run(runtime.execute(task(), 1))

    observation = provider.calls[1][1][-1].content
    assert len(observation) <= 300
    assert '"truncated": true' in observation
    assert '"original_characters"' in observation


def test_turn_observation_budget_is_a_strict_total() -> None:
    tool = FunctionTool(
        name="large",
        description="Return a large result",
        input_schema={"type": "object"},
        function=lambda value: str(value) * 2_000,
    )
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[
            ToolCall(id=str(index), name="large", arguments={"value": index})
            for index in range(4)
        ]),
        LLMResponse(content="done"),
    ])
    runtime = AgentRuntime(
        provider,
        profile_registry(["large"]),
        ToolRegistry([tool]),
        max_observation_characters=400,
        max_turn_observation_characters=700,
    )

    asyncio.run(runtime.execute(task(), 1))

    observations = provider.calls[1][1][-4:]
    assert sum(len(message.content or "") for message in observations) <= 700


def test_total_tool_budget_removes_tools_and_forces_final_answer() -> None:
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[
            ToolCall(id="one", name="add", arguments={"a": 1, "b": 1})
        ]),
        LLMResponse(content="The evidence is sufficient."),
    ])
    runtime = AgentRuntime(
        provider,
        profile_registry(["add"]),
        ToolRegistry([add_tool()]),
        max_total_tool_calls=1,
    )

    result = asyncio.run(runtime.execute(task(), 1))

    assert result.output == "The evidence is sufficient."
    assert provider.calls[0][2][0].name == "add"
    assert provider.calls[1][2] == []


def test_calls_beyond_total_tool_budget_are_not_executed() -> None:
    executions = []
    tool = FunctionTool(
        name="track",
        description="Track a value",
        input_schema={"type": "object"},
        function=lambda value: executions.append(value) or value,
    )
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[
            ToolCall(id="one", name="track", arguments={"value": 1}),
            ToolCall(id="over", name="track", arguments={"value": 2}),
        ]),
        LLMResponse(content="done"),
    ])
    runtime = AgentRuntime(
        provider,
        profile_registry(["track"]),
        ToolRegistry([tool]),
        max_total_tool_calls=1,
    )

    asyncio.run(runtime.execute(task(), 1))

    assert executions == [1]
    assert "TotalToolCallLimitExceeded" in provider.calls[1][1][-1].content
