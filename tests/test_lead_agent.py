import asyncio

import pytest

from workchestra.agents.lead import LeadAgent, PlanningError
from workchestra.agents.profiles import builtin_profiles
from workchestra.llm.mock import MockLLMProvider


VALID_PLAN = """{
  "tasks": [
    {"id":"A","title":"Read","objective":"Read input","assignee":"document","dependencies":[],"max_retries":0},
    {"id":"B","title":"Review","objective":"Review output","assignee":"reviewer","dependencies":["A"],"max_retries":1}
  ]
}"""


def test_lead_agent_accepts_only_valid_structured_plan() -> None:
    provider = MockLLMProvider([VALID_PLAN])
    plan = asyncio.run(LeadAgent(provider, builtin_profiles()).plan("summarize files"))

    assert [task.id for task in plan.tasks] == ["A", "B"]
    assert provider.calls[0][0] == "chat"


def test_lead_agent_retries_invalid_json_with_error_feedback() -> None:
    provider = MockLLMProvider([f"```json\n{VALID_PLAN}\n```", VALID_PLAN])
    plan = asyncio.run(LeadAgent(provider, builtin_profiles()).plan("summarize files"))

    assert len(provider.calls) == 2
    second_messages = provider.calls[1][1]
    assert "plan was rejected" in second_messages[-1].content
    assert plan.tasks[-1].dependencies == ["A"]


@pytest.mark.parametrize(
    "invalid_plan",
    [
        '{"tasks":[{"id":"A","title":"A","objective":"A","assignee":"missing","dependencies":[]}]}',
        '{"tasks":[{"id":"A","title":"A","objective":"A","assignee":"general","dependencies":["A"]}]}',
    ],
    ids=["unknown-assignee", "cyclic-dag"],
)
def test_lead_agent_never_returns_invalid_runtime_plan(invalid_plan: str) -> None:
    provider = MockLLMProvider([invalid_plan, invalid_plan])
    with pytest.raises(PlanningError):
        asyncio.run(LeadAgent(provider, builtin_profiles()).plan("bad plan"))
