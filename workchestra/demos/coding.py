from __future__ import annotations

import re
import shutil
from pathlib import Path

from workchestra.core.models import Plan, TaskPlan
from workchestra.llm.models import ChatMessage, LLMResponse, ToolCall, ToolDefinition


def coding_demo_plan() -> Plan:
    return Plan(tasks=[TaskPlan(
        id="fix",
        title="Fix failing addition test",
        objective=(
            "Explore the demo_repo in this task workspace, locate the failing test, "
            "apply a narrow patch, and run tests until they pass."
        ),
        assignee="coding",
        max_retries=0,
        expected_output="A concise summary of the defect, patch, and passing validation.",
    )])


def copy_demo_repository(source: Path, task_workspace: Path) -> Path:
    target = task_workspace / "demo_repo"
    shutil.copytree(source, target)
    return target


class CodingDemoResponder:
    """A deterministic model script that still uses the real ReAct/tool runtime."""

    def __call__(
        self, messages: list[ChatMessage], tools: list[ToolDefinition]
    ) -> LLMResponse:
        tool_results = [message for message in messages if message.role == "tool"]
        workspace = self._workspace(messages)
        repository = f"{workspace}/demo_repo"
        stage = len(tool_results)
        calls = {
            0: ToolCall(id="skill", name="load_skill", arguments={"name": "code-review"}),
            1: ToolCall(id="map", name="repository_map", arguments={"path": repository}),
            2: ToolCall(id="tests", name="find_tests", arguments={"path": repository}),
            3: ToolCall(id="read_test", name="read_file", arguments={"path": f"{repository}/test_calculator.py"}),
            4: ToolCall(id="test_fail", name="run_command", arguments={"argv": ["python3", "-m", "pytest", "-q"], "cwd": repository}),
            5: ToolCall(id="read_source", name="read_file", arguments={"path": f"{repository}/calculator.py"}),
            6: ToolCall(id="patch", name="apply_patch", arguments={
                "target_file": f"{repository}/calculator.py",
                "old_content": "    return a - b",
                "new_content": "    return a + b",
                "reason": "The add function subtracts, causing test_add to fail.",
            }),
            7: ToolCall(id="test_pass", name="run_command", arguments={"argv": ["python3", "-m", "pytest", "-q"], "cwd": repository}),
        }
        if stage in calls:
            return LLMResponse(tool_calls=[calls[stage]], model="mock-coding-demo")
        return LLMResponse(
            content=(
                "Located the defect in calculator.add: it subtracted instead of adding. "
                "Applied a one-line structured patch and verified the repository tests pass."
            ),
            model="mock-coding-demo",
        )

    @staticmethod
    def _workspace(messages: list[ChatMessage]) -> str:
        user = next(message.content or "" for message in messages if message.role == "user")
        match = re.search(r"^Workspace: (.+)$", user, re.MULTILINE)
        if not match:
            raise RuntimeError("coding demo task prompt has no workspace")
        return match.group(1).strip()
