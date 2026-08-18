import asyncio

from workchestra.llm.models import ToolDefinition
from workchestra.tools import ToolRegistry
from workchestra.tools.mcp import MCPToolProvider, MockMCPClient


def test_mcp_tools_adapt_to_unified_tool_registry() -> None:
    client = MockMCPClient(
        [ToolDefinition(
            name="remote_lookup",
            description="Look up a remote value",
            input_schema={"type": "object", "properties": {"key": {"type": "string"}}},
        )],
        {"remote_lookup": lambda arguments: {"value": arguments["key"].upper()}},
    )
    tools = asyncio.run(MCPToolProvider("example", client).tools())
    registry = ToolRegistry(tools)

    result = asyncio.run(registry.execute(
        "remote_lookup", {"key": "alpha"}, ["remote_lookup"]
    ))

    assert result == {"value": "ALPHA"}
    assert client.calls == [("remote_lookup", {"key": "alpha"})]
