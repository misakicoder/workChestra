import asyncio
import shutil
from pathlib import Path

from workchestra.agents.profiles import builtin_profiles
from workchestra.agents.runtime import AgentRuntime
from workchestra.demos.document import DocumentDemoResponder, document_demo_plan
from workchestra.llm.mock import MockLLMProvider
from workchestra.persistence.sqlite import SQLiteTaskRepository
from workchestra.sandbox import LocalSandbox, SandboxPolicy
from workchestra.service import WorkchestraService
from workchestra.skills import LoadSkillTool, SkillRegistry, SkillRuntime
from workchestra.tools.local import local_tools
from workchestra.tools.registry import ToolRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_document_and_research_agents_generate_report_artifact(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "examples").mkdir()
    shutil.copytree(PROJECT_ROOT / "examples" / "docs", tmp_path / "examples" / "docs")
    repository = SQLiteTaskRepository(tmp_path / ".workchestra" / "state.db")
    service = WorkchestraService(repository)
    skills = SkillRuntime(SkillRegistry.discover(PROJECT_ROOT / "skills"))
    sandbox = LocalSandbox(SandboxPolicy(root=tmp_path))
    tools = ToolRegistry(
        [LoadSkillTool(skills), *local_tools(sandbox)], trace_recorder=repository
    )
    worker = AgentRuntime(
        MockLLMProvider(responder=DocumentDemoResponder()),
        builtin_profiles(), tools, handoffs=service.artifacts, skills=skills,
        trace_recorder=repository,
    )

    run_id, status = asyncio.run(service.execute(
        "compare proposals", document_demo_plan(), worker
    ))

    assert status == "SUCCEEDED"
    report = tmp_path / ".workchestra" / "runs" / run_id / "tasks" / "report" / "report.md"
    assert "方案 B" in report.read_text()
    assert len(repository.list_artifacts(run_id)) == 3
    assert {handoff.from_task for handoff in repository.list_handoffs(run_id, "report")} == {
        "read", "criteria"
    }
