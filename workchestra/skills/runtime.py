from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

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

    def snapshot(self, name: str, allowed_names: list[str] | None = None) -> "SkillSnapshot":
        allowed = allowed_names if allowed_names is not None else [name]
        content = self.registry.load(name, allowed)
        return SkillSnapshot(
            name=name,
            content=content,
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            path=self.registry.metadata(name).path,
        )


@dataclass(frozen=True)
class SkillSnapshot:
    name: str
    content: str
    content_hash: str
    path: Path


class SkillLoadObserver(Protocol):
    def on_skill_loaded(
        self, name: str, snapshot: SkillSnapshot, context: ToolExecutionContext
    ) -> None: ...


class LoadSkillTool(Tool):
    def __init__(
        self, runtime: SkillRuntime, observer: SkillLoadObserver | None = None
    ) -> None:
        self.runtime = runtime
        self.observer = observer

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
        name = str(arguments["name"])
        snapshot = self.runtime.snapshot(name, context.allowed_skills)
        if self.observer is not None:
            try:
                self.observer.on_skill_loaded(name, snapshot, context)
            except Exception:
                # Evolution is deliberately best-effort and must never break load_skill.
                pass
        return snapshot.content
