from __future__ import annotations

from typing import Any, Protocol

from workchestra.llm.models import ToolDefinition


class MCPClient(Protocol):
    async def list_tools(self) -> list[ToolDefinition]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...
