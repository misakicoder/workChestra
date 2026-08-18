from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from workchestra.core.models import ToolExecutionContext
from workchestra.llm.models import ToolDefinition


class Tool(ABC):
    @property
    @abstractmethod
    def definition(self) -> ToolDefinition: ...

    @abstractmethod
    async def execute(
        self, arguments: dict[str, Any], context: ToolExecutionContext | None = None
    ) -> Any: ...


class FunctionTool(Tool):
    """Small adapter useful for application tools and deterministic tests."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        function: Callable[..., Any],
    ) -> None:
        self._definition = ToolDefinition(
            name=name, description=description, input_schema=input_schema
        )
        self.function = function

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def execute(
        self, arguments: dict[str, Any], context: ToolExecutionContext | None = None
    ) -> Any:
        result = self.function(**arguments)
        if inspect.isawaitable(result):
            return await result
        return result
