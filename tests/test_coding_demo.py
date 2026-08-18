import asyncio
from pathlib import Path

from workchestra.agents.profiles import builtin_profiles
from workchestra.agents.runtime import AgentRuntime
from workchestra.demos.coding import (
    CodingDemoResponder,
    coding_demo_plan,
    copy_demo_repository,
)
from workchestra.llm.mock import MockLLMProvider
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.sandbox import LocalSandbox, SandboxPolicy
from workchestra.service import WorkchestraService
from workchestra.skills import LoadSkillTool, SkillRegistry, SkillRuntime
from workchestra.tools.local import local_tools
from workchestra.tools.registry import ToolRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_coding_agent_closes_real_failure_patch_validation_loop(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repository = SQLiteTaskRepository(tmp_path / ".workchestra" / "state.db")
    service = WorkchestraService(repository)
    profiles = builtin_profiles()
    skills = SkillRuntime(SkillRegistry.discover(PROJECT_ROOT / "skills"))
    sandbox = LocalSandbox(SandboxPolicy(
        root=tmp_path,
        allowed_commands=["python3"],
        timeout=10,
        max_output_bytes=100_000,
    ))
    tools = ToolRegistry(
        [LoadSkillTool(skills), *local_tools(sandbox)], trace_recorder=repository
    )
    worker = AgentRuntime(
        MockLLMProvider(responder=CodingDemoResponder()),
        profiles,
        tools,
        max_iterations=12,
        handoffs=service.artifacts,
        skills=skills,
        trace_recorder=repository,
    )
    source = PROJECT_ROOT / "examples" / "demo_repo"
    created: list[str] = []

    def prepare(run_id: str) -> None:
        created.append(run_id)
        copy_demo_repository(source, service.workspace.task_path(run_id, "fix"))

    run_id, status = asyncio.run(service.execute(
        "fix demo repository", coding_demo_plan(), worker,
        on_run_created=prepare,
    ))

    assert status == "SUCCEEDED"
    target = tmp_path / ".workchestra" / "runs" / run_id / "tasks" / "fix" / "demo_repo"
    assert "return a + b" in (target / "calculator.py").read_text()
    assert "return a - b" in (source / "calculator.py").read_text()
    calls = repository.list_tool_calls(run_id)
    assert [call.tool_name for call in calls] == [
        "load_skill", "repository_map", "find_tests", "read_file",
        "run_command", "read_file", "apply_patch", "run_command",
    ]
    commands = [call for call in calls if call.tool_name == "run_command"]
    assert [call.result["exit_code"] for call in commands] == [1, 0]
    patch = next(call for call in calls if call.tool_name == "apply_patch")
    assert "-    return a - b" in patch.result["diff"]
    assert "+    return a + b" in patch.result["diff"]
    llm_calls = repository.list_llm_calls(run_id)
    assert '"exit_code": 1' in llm_calls[5].request_summary
    assert '"exit_code": 0' in llm_calls[8].request_summary
    assert len(repository.list_artifacts(run_id)) == 1
