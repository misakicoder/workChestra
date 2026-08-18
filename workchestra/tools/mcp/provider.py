from __future__ import annotations

from typing import Any

from workchestra.core.models import ToolExecutionContext
from workchestra.llm.models import ToolDefinition
from workchestra.tools.base import Tool
from workchestra.tools.mcp.client import MCPClient


class MCPTool(Tool):
    def __init__(self, client: MCPClient, definition: ToolDefinition) -> None:
        self.client = client
        self._definition = definition

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def execute(
        self, arguments: dict[str, Any], context: ToolExecutionContext | None = None
    ) -> Any:
        return await self.client.call_tool(self._definition.name, arguments)


class MCPToolProvider:
    def __init__(self, server_name: str, client: MCPClient) -> None:
        self.server_name = server_name
        self.client = client

    async def tools(self) -> list[Tool]:
        return [MCPTool(self.client, definition) for definition in await self.client.list_tools()]
