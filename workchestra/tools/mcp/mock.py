from __future__ import annotations

from collections.abc import Callable
from typing import Any

from workchestra.llm.models import ToolDefinition


class MockMCPClient:
    def __init__(
        self,
        definitions: list[ToolDefinition],
        handlers: dict[str, Callable[[dict[str, Any]], Any]],
    ) -> None:
        self.definitions = definitions
        self.handlers = handlers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolDefinition]:
        return [definition.model_copy(deep=True) for definition in self.definitions]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        try:
            handler = self.handlers[name]
        except KeyError as error:
            raise KeyError(f"mock MCP tool {name!r} has no handler") from error
        return handler(arguments)
