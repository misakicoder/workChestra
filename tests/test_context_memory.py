import asyncio

from workchestra.agents.profiles import AgentProfile, AgentProfileRegistry
from workchestra.agents.runtime import AgentRuntime
from workchestra.context import ShortTermContextManager
from workchestra.core.models import MemoryType, Task
from workchestra.llm.mock import MockLLMProvider
from workchestra.llm.models import ChatMessage, LLMResponse, ToolCall
from workchestra.memory import KeywordMemoryRetriever
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.tools import ToolRegistry


def test_short_term_context_compacts_old_turns_and_keeps_recent() -> None:
    manager = ShortTermContextManager(
        max_characters=80, recent_messages=2, summary_characters=60
    )
    messages = [
        ChatMessage(role="system", content="system"),
        ChatMessage(role="user", content="task"),
        ChatMessage(role="assistant", content="old reasoning " * 10),
        ChatMessage(role="tool", content="old tool output " * 10, tool_call_id="one"),
        ChatMessage(role="assistant", content="recent assistant"),
        ChatMessage(role="tool", content="recent tool", tool_call_id="two"),
    ]

    compacted = manager.compact(messages)

    assert compacted[:2] == messages[:2]
    assert compacted[2].content.startswith("Stage summary #1")
    assert compacted[-2:] == messages[-2:]
    assert manager.compression_count == 1


def test_short_term_context_preserves_thinking_tool_protocol() -> None:
    manager = ShortTermContextManager(max_characters=10, recent_messages=2)
    messages = [
        ChatMessage(role="system", content="system"),
        ChatMessage(role="user", content="task"),
        ChatMessage(role="assistant", content="an old complete turn" * 10),
        ChatMessage(
            role="assistant",
            content="calling a tool",
            reasoning_content="reasoning that must be returned verbatim",
            tool_calls=[ToolCall(id="one", name="lookup")],
        ),
        ChatMessage(role="tool", content="large tool output" * 20, tool_call_id="one"),
    ]

    compacted = manager.compact(messages)

    assert compacted[2].content.startswith("Stage summary #1")
    assert compacted[-2:] == messages[-2:]
    assert compacted[-2].reasoning_content == "reasoning that must be returned verbatim"


def test_compaction_never_orphans_tool_responses() -> None:
    manager = ShortTermContextManager(
        max_characters=20, recent_messages=2, summary_characters=100
    )
    messages = [
        ChatMessage(role="system", content="system"),
        ChatMessage(role="user", content="task"),
        ChatMessage(role="assistant", content="old" * 20),
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(id="one", name="lookup"),
                ToolCall(id="two", name="lookup"),
            ],
        ),
        ChatMessage(role="tool", content="first", tool_call_id="one"),
        ChatMessage(role="tool", content="second", tool_call_id="two"),
    ]

    compacted = manager.compact(messages)

    assert compacted[-3:] == messages[-3:]
    assert compacted[-3].role == "assistant"


def test_memory_instruction_crud_retrieval_and_agent_injection(tmp_path) -> None:
    repository = SQLiteTaskRepository(tmp_path / "memory.db")
    relevant = repository.add_memory(
        MemoryType.PROFILE, "Python reports should use concise tables"
    )
    repository.add_memory(MemoryType.EPISODIC, "A historical Go deployment decision")
    instruction = repository.add_instruction("Always answer in Chinese.")
    retriever = KeywordMemoryRetriever(repository)

    assert retriever.search("prepare a concise Python report")[0].id == relevant.id
    provider = MockLLMProvider([LLMResponse(content="完成")])
    profiles = AgentProfileRegistry([AgentProfile(
        name="test", description="test", system_prompt="test"
    )])
    runtime = AgentRuntime(
        provider, profiles, ToolRegistry(), memory=retriever, instructions=repository
    )
    task = Task(
        id="A", run_id="run_1", title="Report",
        objective="prepare a concise Python report", assignee="test",
        workspace_path="workspace/A",
    )

    assert asyncio.run(runtime.execute(task, 1)).output == "完成"
    prompt = provider.calls[0][1][1].content
    assert "Python reports should use concise tables" in prompt
    assert "Always answer in Chinese" in prompt
    assert "historical Go" not in prompt
    assert repository.delete_memory(relevant.id)
    assert repository.delete_instruction(instruction.id)
    assert repository.list_memories(MemoryType.PROFILE) == []
    assert repository.list_instructions() == []
