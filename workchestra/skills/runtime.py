from __future__ import annotations

from typing import Any

from workchestra.core.models import ToolExecutionContext
from workchestra.llm.models import ToolDefinition
from workchestra.skills.registry import SkillRegistry
from workchestra.tools.base import Tool


class SkillRuntime:
    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    def catalog(self, allowed_names: list[str]) -> str:
        skills = self.registry.list(allowed_names)
        if not skills:
            return ""
        return "\n".join(f"- {skill.name}: {skill.description}" for skill in skills)

    def load(self, name: str, allowed_names: list[str]) -> str:
        return self.registry.load(name, allowed_names)


class LoadSkillTool(Tool):
    def __init__(self, runtime: SkillRuntime) -> None:
        self.runtime = runtime

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="load_skill",
            description="Load the full instructions for one relevant skill.",
            input_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        )

    async def execute(
        self, arguments: dict[str, Any], context: ToolExecutionContext | None = None
    ) -> Any:
        if context is None:
            raise RuntimeError("load_skill requires an execution context")
        return self.runtime.load(str(arguments["name"]), context.allowed_skills)
