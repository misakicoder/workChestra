from __future__ import annotations

import json
from typing import Protocol

from workchestra.agents.profiles import AgentProfileRegistry
from workchestra.context import ShortTermContextManager
from workchestra.core.models import (
    LLMCallTrace,
    Task,
    ToolExecutionContext,
    WorkerResult,
    UserInstruction,
    utc_now,
)
from workchestra.llm.base import LLMProvider
from workchestra.llm.models import ChatMessage
from workchestra.skills.runtime import SkillRuntime
from workchestra.tools.registry import ToolRegistry
from workchestra.runtime.worker import WorkerExecutionContext


class AgentIterationLimitError(RuntimeError):
    pass


class HandoffContextProvider(Protocol):
    def context_for(self, run_id: str, task_id: str) -> str: ...


class LLMTraceRecorder(Protocol):
    def record_llm_call(self, trace: LLMCallTrace) -> LLMCallTrace: ...


class MemorySearch(Protocol):
    def search(self, query: str, *, limit: int = 5, memory_types=None): ...


class InstructionReader(Protocol):
    def list_instructions(self) -> list[UserInstruction]: ...


class AgentRuntime:
    """Shared ReAct-style worker runtime configured through AgentProfile."""

    def __init__(
        self,
        provider: LLMProvider,
        profiles: AgentProfileRegistry,
        tools: ToolRegistry,
        *,
        max_iterations: int = 8,
        handoffs: HandoffContextProvider | None = None,
        skills: SkillRuntime | None = None,
        trace_recorder: LLMTraceRecorder | None = None,
        context_manager: ShortTermContextManager | None = None,
        memory: MemorySearch | None = None,
        instructions: InstructionReader | None = None,
        max_tool_calls_per_turn: int = 4,
        max_total_tool_calls: int = 16,
        max_observation_characters: int = 8_000,
        max_turn_observation_characters: int = 16_000,
        llm_operation_timeout: float = 300.0,
        tool_operation_timeout: float = 1_200.0,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if max_tool_calls_per_turn < 1:
            raise ValueError("max_tool_calls_per_turn must be at least 1")
        if max_total_tool_calls < 1:
            raise ValueError("max_total_tool_calls must be at least 1")
        if max_observation_characters < 256:
            raise ValueError("max_observation_characters must be at least 256")
        if max_turn_observation_characters < 256:
            raise ValueError("max_turn_observation_characters must be at least 256")
        if llm_operation_timeout <= 0:
            raise ValueError("llm_operation_timeout must be positive")
        if tool_operation_timeout <= 0:
            raise ValueError("tool_operation_timeout must be positive")
        self.provider = provider
        self.profiles = profiles
        self.tools = tools
        self.max_iterations = max_iterations
        self.handoffs = handoffs
        self.skills = skills
        self.trace_recorder = trace_recorder
        self.context_manager = context_manager or ShortTermContextManager()
        self.memory = memory
        self.instructions = instructions
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.max_total_tool_calls = max_total_tool_calls
        self.max_observation_characters = max_observation_characters
        self.max_turn_observation_characters = max_turn_observation_characters
        self.llm_operation_timeout = llm_operation_timeout
        self.tool_operation_timeout = tool_operation_timeout

    async def execute(
        self,
        task: Task,
        attempt: int,
        context: WorkerExecutionContext | None = None,
    ) -> WorkerResult:
        profile = self.profiles.get(task.assignee)
        definitions = self.tools.definitions(profile.allowed_tools)
        handoff_context = (
            self.handoffs.context_for(task.run_id, task.id) if self.handoffs else ""
        )
        skill_catalog = self.skills.catalog(profile.allowed_skills) if self.skills else ""
        recalled = self.memory.search(task.objective, limit=5) if self.memory else []
        personal = self.instructions.list_instructions() if self.instructions else []
        execution_context = ToolExecutionContext(
            run_id=task.run_id,
            task_id=task.id,
            attempt=attempt,
            workspace_path=task.workspace_path,
            allowed_skills=profile.allowed_skills,
        )
        messages = [
            ChatMessage(role="system", content=profile.system_prompt),
            ChatMessage(
                role="user",
                content=(
                    f"Task: {task.title}\nObjective: {task.objective}\n"
                    f"Expected output: {task.expected_output or 'A concise completed result'}\n"
                    f"Attempt: {attempt}\nWorkspace: {task.workspace_path}"
                    f"\nTool policy: request at most {self.max_tool_calls_per_turn} "
                    f"unique tool calls per turn and at most {self.max_total_tool_calls} "
                    "for this task. Avoid repeating the same call and answer as soon as "
                    "you have enough evidence."
                    + (
                        f"\n\nDependency handoffs (load artifacts only if needed):\n{handoff_context}"
                        if handoff_context else ""
                    )
                    + (
                        f"\n\nAvailable skills (call load_skill for full instructions):\n{skill_catalog}"
                        if skill_catalog else ""
                    )
                    + (
                        "\n\nRelevant long-term memory:\n"
                        + "\n".join(f"- [{item.type}] {item.content}" for item in recalled)
                        if recalled else ""
                    )
                    + (
                        "\n\nPersonal instructions:\n"
                        + "\n".join(f"- {item.content}" for item in personal)
                        if personal else ""
                    )
                ),
            ),
        ]

        tool_call_count = 0
        for _ in range(self.max_iterations):
            messages = self.context_manager.compact(messages)
            started = utc_now()
            try:
                if context is not None:
                    context.progress(
                        "llm.tool_call", timeout_seconds=self.llm_operation_timeout
                    )
                available_tools = (
                    definitions if tool_call_count < self.max_total_tool_calls else []
                )
                response = await self.provider.tool_call(
                    messages, tools=available_tools
                )
                if context is not None:
                    context.operation_finished()
            except Exception as error:
                self._record_llm(
                    task, profile.name, messages, None, started, str(error)
                )
                raise
            self._record_llm(task, profile.name, messages, response, started, None)
            messages.append(ChatMessage(
                role="assistant",
                content=response.content,
                reasoning_content=response.reasoning_content,
                tool_calls=response.tool_calls,
            ))
            if not response.tool_calls:
                if not response.content or not response.content.strip():
                    raise RuntimeError("agent returned neither tool calls nor final content")
                return WorkerResult(
                    output=response.content,
                    metadata={"profile": profile.name, "tool_calls": tool_call_count},
                )

            seen_calls: set[str] = set()
            executed_calls = 0
            turn_observation_characters = 0
            for call in response.tool_calls:
                tool_call_count += 1
                signature = json.dumps(
                    [call.name, call.arguments],
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                if signature in seen_calls:
                    content = json.dumps(
                        {
                            "ok": False,
                            "error_type": "DuplicateToolCall",
                            "error": "Identical call skipped; use the first observation.",
                        },
                        ensure_ascii=False,
                    )
                elif tool_call_count > self.max_total_tool_calls:
                    content = json.dumps(
                        {
                            "ok": False,
                            "error_type": "TotalToolCallLimitExceeded",
                            "error": (
                                f"The task budget of {self.max_total_tool_calls} tool "
                                "calls is exhausted. Return the final answer now."
                            ),
                        },
                        ensure_ascii=False,
                    )
                elif executed_calls >= self.max_tool_calls_per_turn:
                    content = json.dumps(
                        {
                            "ok": False,
                            "error_type": "ToolCallLimitExceeded",
                            "error": (
                                f"Only {self.max_tool_calls_per_turn} unique tool calls "
                                "may execute in one turn. Continue in the next turn."
                            ),
                        },
                        ensure_ascii=False,
                    )
                else:
                    seen_calls.add(signature)
                    executed_calls += 1
                    try:
                        if context is not None:
                            context.progress(
                                f"tool:{call.name}",
                                timeout_seconds=self.tool_operation_timeout,
                            )
                        result = await self.tools.execute(
                            call.name,
                            call.arguments,
                            profile.allowed_tools,
                            execution_context,
                        )
                        content = json.dumps(
                            {"ok": True, "result": result},
                            ensure_ascii=False,
                            default=str,
                        )
                    except Exception as error:
                        content = json.dumps(
                            {
                                "ok": False,
                                "error_type": type(error).__name__,
                                "error": str(error),
                            },
                            ensure_ascii=False,
                        )
                    finally:
                        if context is not None:
                            context.operation_finished()
                remaining = max(
                    0,
                    self.max_turn_observation_characters
                    - turn_observation_characters,
                )
                content = self._bounded_observation(
                    content,
                    min(self.max_observation_characters, remaining),
                )
                turn_observation_characters += len(content)
                messages.append(ChatMessage(
                    role="tool", tool_call_id=call.id, content=content
                ))

        raise AgentIterationLimitError(
            f"agent {profile.name!r} exceeded {self.max_iterations} iterations"
        )

    @staticmethod
    def _bounded_observation(content: str, limit: int) -> str:
        if len(content) <= limit:
            return content
        if limit < 128:
            return content[:limit]
        payload = {
            "truncated": True,
            "original_characters": len(content),
            "preview": content[: max(0, limit - 160)],
        }
        bounded = json.dumps(payload, ensure_ascii=False)
        if len(bounded) > limit:
            overflow = len(bounded) - limit
            payload["preview"] = payload["preview"][:-overflow]
            bounded = json.dumps(payload, ensure_ascii=False)
        return bounded

    def _record_llm(
        self, task, profile_name, messages, response, started, error
    ) -> None:
        if self.trace_recorder is None:
            return
        request = messages[-1].content or ""
        response_summary = ""
        if response is not None:
            response_summary = response.content or ", ".join(
                call.name for call in response.tool_calls
            )
        self.trace_recorder.record_llm_call(LLMCallTrace(
            run_id=task.run_id,
            task_id=task.id,
            agent_name=profile_name,
            call_type="tool_call",
            request_summary=request[:1000],
            response_summary=response_summary[:1000],
            model=response.model if response is not None else None,
            usage=response.usage if response is not None else {},
            started_at=started,
            ended_at=utc_now(),
            error=error,
        ))
