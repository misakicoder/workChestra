from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from workchestra.llm.models import ChatMessage, LLMResponse, ToolDefinition


class LLMProvider(ABC):
    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Generate a response without exposing provider-specific SDK types."""

    @abstractmethod
    async def tool_call(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        """Generate either tool calls or a final assistant response."""
