from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

from workchestra.llm.base import LLMProvider
from workchestra.llm.models import ChatMessage, LLMResponse, ToolDefinition

MockResponder = Callable[[list[ChatMessage], list[ToolDefinition]], LLMResponse]


class MockLLMProvider(LLMProvider):
    """Scripted deterministic provider; it never performs network I/O."""

    def __init__(
        self,
        responses: list[LLMResponse | str] | None = None,
        *,
        responder: MockResponder | None = None,
    ) -> None:
        self._responses = deque(
            response if isinstance(response, LLMResponse) else LLMResponse(content=response)
            for response in (responses or [])
        )
        self._responder = responder
        self.calls: list[tuple[str, list[ChatMessage], list[ToolDefinition]]] = []

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        return self._respond("chat", messages, [])

    async def tool_call(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        return self._respond("tool_call", messages, tools)

    def _respond(
        self,
        kind: str,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        copied_messages = [message.model_copy(deep=True) for message in messages]
        copied_tools = [tool.model_copy(deep=True) for tool in tools]
        self.calls.append((kind, copied_messages, copied_tools))
        if self._responder is not None:
            return self._responder(copied_messages, copied_tools)
        if not self._responses:
            raise RuntimeError("MockLLMProvider has no scripted response remaining")
        return self._responses.popleft()
