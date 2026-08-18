from __future__ import annotations

import re

from workchestra.core.models import Plan, TaskPlan
from workchestra.llm.models import ChatMessage, LLMResponse, ToolCall, ToolDefinition


REPORT = """# 方案对比报告

## 核心差异

- 方案 A：交付最快、初期成本最低，但扩展能力有限。
- 方案 B：采用模块化架构，在交付速度、维护成本和扩展性之间平衡。
- 方案 C：扩展性和隔离能力最强，但实施周期、成本和运维复杂度最高。

## 建议

当前阶段优先采用方案 B。它满足近期交付目标，同时保留后续扩展空间；只有在隔离和超大规模扩展成为硬性约束时，才建议升级到方案 C。
"""


def document_demo_plan() -> Plan:
    return Plan(tasks=[
        TaskPlan(
            id="read", title="Read proposals", objective="Read all three proposal documents",
            assignee="document",
        ),
        TaskPlan(
            id="criteria", title="Analyze criteria",
            objective="Extract cost, delivery, risk, and scalability criteria",
            assignee="research",
        ),
        TaskPlan(
            id="report", title="Generate report",
            objective="Compare the proposals and write report.md",
            assignee="document", dependencies=["read", "criteria"],
            expected_output="A concise Chinese markdown comparison report.",
        ),
    ])


class DocumentDemoResponder:
    def __call__(
        self, messages: list[ChatMessage], tools: list[ToolDefinition]
    ) -> LLMResponse:
        user = next(message.content or "" for message in messages if message.role == "user")
        stage = sum(message.role == "tool" for message in messages)
        workspace = re.search(r"^Workspace: (.+)$", user, re.MULTILINE).group(1).strip()
        if "Task: Read proposals" in user:
            calls = [
                ToolCall(id="list", name="list_directory", arguments={"path": "examples/docs"}),
                ToolCall(id="a", name="read_file", arguments={"path": "examples/docs/proposal_a.md"}),
                ToolCall(id="b", name="read_file", arguments={"path": "examples/docs/proposal_b.md"}),
                ToolCall(id="c", name="read_file", arguments={"path": "examples/docs/proposal_c.md"}),
            ]
            if stage < len(calls):
                return LLMResponse(tool_calls=[calls[stage]], model="mock-document-demo")
            return LLMResponse(content="已读取三个方案：A 偏速度，B 偏平衡，C 偏扩展。")
        if "Task: Analyze criteria" in user:
            if stage == 0:
                return LLMResponse(tool_calls=[ToolCall(
                    id="criteria", name="grep",
                    arguments={"path": "examples/docs", "pattern": "成本|周期|风险|扩展"},
                )])
            return LLMResponse(content="比较维度：成本、交付周期、实施风险、扩展性和运维复杂度。")
        if stage == 0:
            return LLMResponse(tool_calls=[ToolCall(
                id="write_report", name="write_file",
                arguments={"path": f"{workspace}/report.md", "content": REPORT},
            )])
        return LLMResponse(content=REPORT, model="mock-document-demo")
