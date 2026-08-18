import asyncio

import pytest

from workchestra.agents.profiles import AgentProfile, AgentProfileRegistry
from workchestra.agents.runtime import AgentRuntime
from workchestra.core.models import Task
from workchestra.llm.mock import MockLLMProvider
from workchestra.llm.models import LLMResponse, ToolCall
from workchestra.skills import LoadSkillTool, SkillLoader, SkillRegistry, SkillRuntime
from workchestra.tools import ToolRegistry


class CountingLoader(SkillLoader):
    def __init__(self) -> None:
        self.content_loads = 0

    def load_content(self, metadata):
        self.content_loads += 1
        return super().load_content(metadata)


def test_skill_body_is_loaded_only_after_explicit_selection(tmp_path) -> None:
    path = tmp_path / "sample" / "SKILL.md"
    path.parent.mkdir()
    path.write_text(
        "---\nname: sample\ndescription: A small sample skill.\n---\n\n# Secret workflow\n",
        encoding="utf-8",
    )
    loader = CountingLoader()
    registry = SkillRegistry(loader)
    registry.register(loader.read_metadata(path))
    runtime = SkillRuntime(registry)

    assert runtime.catalog(["sample"]) == "- sample: A small sample skill."
    assert loader.content_loads == 0
    assert "# Secret workflow" in runtime.load("sample", ["sample"])
    assert loader.content_loads == 1
    with pytest.raises(PermissionError):
        runtime.load("sample", [])


def test_agent_uses_load_skill_tool_progressively(tmp_path) -> None:
    path = tmp_path / "sample" / "SKILL.md"
    path.parent.mkdir()
    path.write_text(
        "---\nname: sample\ndescription: Sample metadata only.\n---\n\n# Full workflow\nDo the work.\n",
        encoding="utf-8",
    )
    registry = SkillRegistry()
    registry.register(registry.loader.read_metadata(path))
    skills = SkillRuntime(registry)
    profiles = AgentProfileRegistry([AgentProfile(
        name="test", description="test", system_prompt="test",
        allowed_skills=["sample"], allowed_tools=["load_skill"],
    )])
    provider = MockLLMProvider([
        LLMResponse(tool_calls=[ToolCall(
            id="skill_1", name="load_skill", arguments={"name": "sample"}
        )]),
        LLMResponse(content="done"),
    ])
    runtime = AgentRuntime(
        provider, profiles, ToolRegistry([LoadSkillTool(skills)]), skills=skills
    )
    task = Task(
        id="A", run_id="run_1", title="A", objective="A", assignee="test",
        workspace_path="workspace/A",
    )

    assert asyncio.run(runtime.execute(task, 1)).output == "done"
    first_prompt = provider.calls[0][1][1].content
    assert "Sample metadata only" in first_prompt
    assert "# Full workflow" not in first_prompt
    assert "# Full workflow" in provider.calls[1][1][-1].content
