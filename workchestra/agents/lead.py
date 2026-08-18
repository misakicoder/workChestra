from __future__ import annotations

import json

from pydantic import ValidationError

from workchestra.agents.profiles import AgentProfileRegistry
from workchestra.core.models import LLMCallTrace, Plan, utc_now
from workchestra.llm.base import LLMProvider
from workchestra.llm.models import ChatMessage
from workchestra.runtime.dag import TaskDAG
from workchestra.runtime.replan import ReplanAction, ReplanDecision


class PlanningError(RuntimeError):
    pass


class LeadAgent:
    def __init__(
        self,
        provider: LLMProvider,
        profiles: AgentProfileRegistry,
        *,
        max_attempts: int = 2,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.provider = provider
        self.profiles = profiles
        self.max_attempts = max_attempts
        self._pending_traces: list[dict] = []

    async def plan(self, objective: str) -> Plan:
        profile_summary = "\n".join(
            f"- {profile.name}: {profile.description}" for profile in self.profiles.list()
        )
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are Workchestra's LeadAgent. Decompose the user's final objective "
                    "into a complete executable DAG. Return only JSON matching the supplied "
                    "schema. Use short stable task ids, explicit dependencies, and only listed "
                    "assignees. Do not put commentary around the JSON."
                ),
            ),
            ChatMessage(
                role="user",
                content=f"Final objective:\n{objective}\n\nAvailable workers:\n{profile_summary}",
            ),
        ]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "workchestra_plan",
                "strict": True,
                "schema": Plan.model_json_schema(),
            },
        }
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            started = utc_now()
            try:
                response = await self.provider.chat(
                    messages, response_format=response_format
                )
            except Exception as error:
                self._pending_traces.append({
                    "call_type": "structured_plan",
                    "request_summary": (messages[-1].content or "")[:1000],
                    "response_summary": "",
                    "model": None,
                    "usage": {},
                    "started_at": started,
                    "ended_at": utc_now(),
                    "error": str(error),
                })
                raise
            self._pending_traces.append({
                "call_type": "structured_plan",
                "request_summary": (messages[-1].content or "")[:1000],
                "response_summary": (response.content or "")[:1000],
                "model": response.model,
                "usage": response.usage,
                "started_at": started,
                "ended_at": utc_now(),
                "error": None,
            })
            raw = response.content
            try:
                if raw is None:
                    raise ValueError("planner returned no content")
                plan = Plan.model_validate(json.loads(raw))
                self._validate_assignees(plan)
                TaskDAG(plan).validate()
                return plan
            except (json.JSONDecodeError, ValidationError, ValueError) as error:
                last_error = error
                if attempt < self.max_attempts:
                    messages.extend([
                        ChatMessage(role="assistant", content=raw or ""),
                        ChatMessage(
                            role="user",
                            content=(
                                f"The plan was rejected: {error}. Return a corrected complete "
                                "plan as schema-valid JSON only. No markdown fences."
                            ),
                        ),
                    ])
        raise PlanningError(f"planner failed after {self.max_attempts} attempts: {last_error}")

    def drain_traces(self, run_id: str) -> list[LLMCallTrace]:
        traces = [LLMCallTrace(
            run_id=run_id, task_id=None, agent_name="lead", **item,
        ) for item in self._pending_traces]
        self._pending_traces.clear()
        return traces

    async def replan(
        self, objective: str, plan: Plan, failed_task: str, error: str
    ) -> ReplanDecision:
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are Workchestra's LeadAgent handling a failed task. Return only a "
                    "ReplanDecision JSON object. Prefer a minimal incremental patch; never "
                    "replace the whole DAG or modify succeeded tasks."
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Final objective: {objective}\nFailed task: {failed_task}\nError: {error}\n"
                    f"Current plan: {plan.model_dump_json()}"
                ),
            ),
        ]
        started = utc_now()
        response = await self.provider.chat(messages, response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "workchestra_replan_decision",
                "strict": True,
                "schema": ReplanDecision.model_json_schema(),
            },
        })
        self._pending_traces.append({
            "call_type": "replan",
            "request_summary": (messages[-1].content or "")[:1000],
            "response_summary": (response.content or "")[:1000],
            "model": response.model, "usage": response.usage,
            "started_at": started, "ended_at": utc_now(), "error": None,
        })
        try:
            decision = ReplanDecision.model_validate(json.loads(response.content or ""))
        except (json.JSONDecodeError, ValidationError) as error:
            raise PlanningError(f"invalid replan decision: {error}") from error
        if decision.action is ReplanAction.REPLAN and decision.patch is None:
            raise PlanningError("REPLAN decision requires a patch")
        known = {profile.name for profile in self.profiles.list()}
        if decision.patch:
            for operation in decision.patch.operations:
                assignee = getattr(operation, "assignee", None)
                task = getattr(operation, "task", None)
                if task is not None:
                    assignee = task.assignee
                if assignee is not None and assignee not in known:
                    raise PlanningError(f"replan uses unknown assignee {assignee!r}")
        return decision

    def _validate_assignees(self, plan: Plan) -> None:
        known = {profile.name for profile in self.profiles.list()}
        unknown = sorted({task.assignee for task in plan.tasks} - known)
        if unknown:
            raise ValueError(f"unknown assignees: {', '.join(unknown)}")
