from __future__ import annotations

from typing import Any, Protocol

from workchestra.core.models import ToolCallTrace, ToolExecutionContext, utc_now
from workchestra.llm.models import ToolDefinition
from workchestra.tools.base import Tool


class ToolRegistry:
    def __init__(
        self,
        tools: list[Tool] | None = None,
        trace_recorder: "ToolTraceRecorder | None" = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.trace_recorder = trace_recorder
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        name = tool.definition.name
        if name in self._tools:
            raise ValueError(f"tool {name!r} is already registered")
        self._tools[name] = tool

    def definitions(self, allowed_names: list[str]) -> list[ToolDefinition]:
        return [self._tools[name].definition for name in allowed_names if name in self._tools]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        allowed_names: list[str],
        context: ToolExecutionContext | None = None,
    ) -> Any:
        started = utc_now()
        result: Any = None
        error: Exception | None = None
        try:
            if name not in allowed_names:
                raise PermissionError(f"tool {name!r} is not allowed for this agent")
            try:
                tool = self._tools[name]
            except KeyError as exc:
                raise KeyError(f"tool {name!r} is not registered") from exc
            result = await tool.execute(arguments, context)
            return result
        except Exception as exc:
            error = exc
            raise
        finally:
            if context is not None and self.trace_recorder is not None:
                self.trace_recorder.record_tool_call(ToolCallTrace(
                    run_id=context.run_id,
                    task_id=context.task_id,
                    attempt=context.attempt,
                    tool_name=name,
                    arguments=arguments,
                    started_at=started,
                    ended_at=utc_now(),
                    result=result,
                    error_type=type(error).__name__ if error else None,
                    error_message=str(error) if error else None,
                ))


class ToolTraceRecorder(Protocol):
    def record_tool_call(self, trace: ToolCallTrace) -> ToolCallTrace: ...
