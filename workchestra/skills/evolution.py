from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from workchestra.agents.profiles import AgentProfileRegistry
from workchestra.core.models import (
    LLMCallTrace,
    SkillInvocation,
    SkillInvocationStatus,
    SkillReview,
    SkillReviewDecision,
    SkillReviewStatus,
    Task,
    TaskRun,
    ToolExecutionContext,
    utc_now,
)
from workchestra.llm.base import LLMProvider
from workchestra.llm.models import ChatMessage
from workchestra.skills.evolution_models import SkillReviewResult
from workchestra.skills.registry import SkillRegistry
from workchestra.skills.runtime import SkillRuntime, SkillSnapshot


class SkillEvolutionRepository(Protocol):
    def create_skill_invocation(self, **kwargs) -> SkillInvocation: ...
    def finalize_skill_invocations(self, **kwargs) -> list[SkillInvocation]: ...
    def create_skill_review(self, **kwargs) -> SkillReview: ...
    def claim_ready_skill_review(
        self, skill_name: str, *, batch_size: int = 10
    ) -> SkillReview | None: ...
    def finish_skill_review(self, review_id: int, **kwargs) -> SkillReview: ...
    def list_skill_invocations(
        self, skill_name: str | None = None
    ) -> list[SkillInvocation]: ...
    def list_skill_reviews(self, skill_name: str | None = None) -> list[SkillReview]: ...
    def record_llm_call(self, trace: LLMCallTrace) -> LLMCallTrace: ...


REVIEW_PROMPT = """You are the Skill Evolution Reviewer of Workchestra.

Your job is NOT to rewrite a skill just because a review was triggered. Analyze
the latest 10 real executions comparatively and determine whether the current
SKILL.md has systematic weaknesses. Identify repeated failures, unnecessary tool
calls, missing or ambiguous workflow instructions, ignored instructions,
inefficiency, successful patterns worth reinforcing, and overfitting risks.

Do not modify a Skill based on one unusual failure. Prefer repeated evidence.
Infrastructure, provider, network, or tool failures are not Skill defects. Never
include task-specific or user-specific facts. Preserve working safety and
validation instructions, avoid unnecessary growth, and prefer the smallest change.

Return schema-valid JSON only. Every proposed change must cite the 1-based sample
numbers that support it. UPDATE requires the complete replacement SKILL.md;
KEEP requires candidate_skill=null. If evidence is insufficient, return KEEP.
"""


class SkillEvolutionReviewer:
    """Structured reviewer that reuses the built-in reviewer profile and provider."""

    def __init__(
        self, provider: LLMProvider, profiles: AgentProfileRegistry
    ) -> None:
        self.provider = provider
        self.profile = profiles.get("reviewer")

    async def review(
        self, review: SkillReview, invocations: list[SkillInvocation]
    ) -> tuple[SkillReviewResult, LLMCallTrace]:
        samples = []
        for index, invocation in enumerate(invocations, start=1):
            samples.append({
                "invocation": index,
                "sequence_no": invocation.sequence_no,
                "skill_hash": invocation.skill_content_hash,
                "input": invocation.input_context,
                "task_objective": invocation.task_objective,
                "output": (invocation.output or "")[:6_000],
                "status": str(invocation.status),
                "error": {
                    "type": invocation.error_type,
                    "message": invocation.error_message,
                },
                "execution_summary": invocation.execution_summary,
            })
        messages = [
            ChatMessage(
                role="system",
                content=f"{self.profile.system_prompt}\n\n{REVIEW_PROMPT}",
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Skill: {review.skill_name}\nBatch: {review.batch_no}\n\n"
                    f"Current SKILL.md:\n{review.base_skill_content}\n\n"
                    "Execution samples:\n"
                    + json.dumps(samples, ensure_ascii=False, default=str)
                ),
            ),
        ]
        started = utc_now()
        response = await self.provider.chat(messages, response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "skill_evolution_review",
                "strict": True,
                "schema": SkillReviewResult.model_json_schema(),
            },
        })
        ended = utc_now()
        if response.content is None:
            raise ValueError("skill reviewer returned no content")
        try:
            result = SkillReviewResult.model_validate(json.loads(response.content))
        except (json.JSONDecodeError, ValidationError) as error:
            raise ValueError(f"invalid skill review response: {error}") from error
        trace = LLMCallTrace(
            run_id=invocations[-1].run_id,
            task_id=invocations[-1].task_id,
            agent_name=self.profile.name,
            call_type="skill_evolution_review",
            request_summary=(messages[-1].content or "")[:1_000],
            response_summary=response.content[:1_000],
            model=response.model,
            usage=response.usage,
            started_at=started,
            ended_at=ended,
        )
        return result, trace


class SkillVersionStore:
    """Auditable filesystem snapshots and atomic SKILL.md replacement."""

    def __init__(self, root: str | Path = ".workchestra/skill_evolution") -> None:
        self.root = Path(root)

    def archive(self, snapshot: SkillSnapshot) -> Path:
        path = self.root / snapshot.name / "versions" / f"{snapshot.content_hash}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            self._atomic_write(path, snapshot.content)
        return path

    def save_review(self, review: SkillReview) -> Path:
        path = (
            self.root / review.skill_name / "reviews"
            / f"batch_{review.batch_no:04d}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(
            path, json.dumps(review.model_dump(mode="json"), ensure_ascii=False, indent=2)
        )
        return path

    def apply(
        self,
        snapshot: SkillSnapshot,
        candidate: str,
        candidate_hash: str,
    ) -> SkillRegistry:
        current = snapshot.path.read_text(encoding="utf-8")
        current_hash = hashlib.sha256(current.encode("utf-8")).hexdigest()
        if current_hash != snapshot.content_hash:
            raise RuntimeError("SKILL.md changed after the review was created")
        self.archive(snapshot)
        try:
            self._atomic_write(snapshot.path, candidate)
            root = snapshot.path.parent.parent
            reloaded = SkillRegistry.discover(root)
            loaded = reloaded.load(snapshot.name, [snapshot.name])
            loaded_hash = hashlib.sha256(loaded.encode("utf-8")).hexdigest()
            if loaded_hash != candidate_hash:
                raise RuntimeError("reloaded Skill hash does not match candidate")
            return reloaded
        except Exception:
            self._atomic_write(snapshot.path, current)
            raise

    def restore(self, snapshot: SkillSnapshot) -> SkillRegistry:
        self._atomic_write(snapshot.path, snapshot.content)
        return SkillRegistry.discover(snapshot.path.parent.parent)

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise


class CandidateRejectedError(ValueError):
    pass


class SkillEvolutionManager:
    """Side-channel invocation accounting, review gating, and version promotion."""

    def __init__(
        self,
        repository: SkillEvolutionRepository,
        skills: SkillRuntime,
        reviewer: SkillEvolutionReviewer,
        *,
        version_store: SkillVersionStore | None = None,
        batch_size: int = 10,
        max_growth_ratio: float = 1.5,
        max_growth_characters: int = 1_000,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.repository = repository
        self.skills = skills
        self.reviewer = reviewer
        self.version_store = version_store or SkillVersionStore()
        self.batch_size = batch_size
        self.max_growth_ratio = max_growth_ratio
        self.max_growth_characters = max_growth_characters

    def on_skill_loaded(
        self, name: str, snapshot: SkillSnapshot, context: ToolExecutionContext
    ) -> None:
        input_context = dict(context.input_context)
        input_context["skill_name"] = name
        try:
            input_context["run_goal"] = self.repository.get_run(  # type: ignore[attr-defined]
                context.run_id
            ).objective
        except Exception:
            pass
        try:
            artifacts = self.repository.list_artifacts(  # type: ignore[attr-defined]
                context.run_id, context.task_id
            )
            input_context["relevant_artifacts"] = [
                {"name": item.name, "path": item.path, "summary": item.summary}
                for item in artifacts
            ]
        except Exception:
            pass
        self.repository.create_skill_invocation(
            skill_name=name,
            skill_content_hash=snapshot.content_hash,
            run_id=context.run_id,
            task_id=context.task_id,
            task_attempt=context.attempt,
            agent_name=context.agent_name,
            task_objective=context.task_objective,
            input_context=input_context,
            batch_size=self.batch_size,
        )
        self.version_store.archive(snapshot)

    async def on_task_finished(
        self,
        task: Task,
        task_run: TaskRun,
        *,
        status: SkillInvocationStatus,
        output: str | None = None,
        error: BaseException | None = None,
    ) -> None:
        finalized = self.repository.finalize_skill_invocations(
            run_id=task.run_id,
            task_id=task.id,
            task_attempt=task_run.attempt,
            status=status,
            output=output,
            error_type=type(error).__name__ if error else None,
            error_message=str(error) if error else None,
        )
        for skill_name in sorted({item.skill_name for item in finalized}):
            await self._process_due_reviews(skill_name)

    async def review_now(self, skill_name: str) -> SkillReview | None:
        await self._process_due_reviews(skill_name)
        reviews = self.repository.list_skill_reviews(skill_name)
        return reviews[-1] if reviews else None

    async def _process_due_reviews(self, skill_name: str) -> None:
        while True:
            self._ensure_next_due_review(skill_name)
            review = self.repository.claim_ready_skill_review(
                skill_name, batch_size=self.batch_size
            )
            if review is None:
                return
            if not await self._run_review(review):
                return

    def _ensure_next_due_review(self, skill_name: str) -> None:
        invocations = self.repository.list_skill_invocations(skill_name)
        reviews = {item.batch_no for item in self.repository.list_skill_reviews(skill_name)}
        complete_sequences = {
            item.sequence_no for item in invocations if item.completed_at is not None
        }
        for batch_no in range(1, (len(invocations) // self.batch_size) + 1):
            start = (batch_no - 1) * self.batch_size + 1
            expected = set(range(start, start + self.batch_size))
            if batch_no not in reviews and expected <= complete_sequences:
                snapshot = self.skills.snapshot(skill_name)
                self.repository.create_skill_review(
                    skill_name=skill_name,
                    batch_no=batch_no,
                    batch_size=self.batch_size,
                    base_skill_hash=snapshot.content_hash,
                    base_skill_content=snapshot.content,
                )
                return

    async def _run_review(self, review: SkillReview) -> bool:
        invocations = [
            item for item in self.repository.list_skill_invocations(review.skill_name)
            if review.from_sequence <= item.sequence_no <= review.to_sequence
        ]
        try:
            result, trace = await self.reviewer.review(review, invocations)
            try:
                self.repository.record_llm_call(trace)
            except Exception:
                pass
            report = result.model_dump(mode="json")
            if result.decision == "KEEP":
                saved = self.repository.finish_skill_review(
                    review.id,
                    status=SkillReviewStatus.ACCEPTED,
                    decision=SkillReviewDecision.KEEP,
                    review_report=report,
                )
                self._save_review_best_effort(saved)
                return True
            candidate = result.candidate_skill or ""
            candidate_hash = self._validate_candidate(review, invocations, result)
            snapshot = self.skills.snapshot(review.skill_name)
            if snapshot.content_hash != review.base_skill_hash:
                raise CandidateRejectedError(
                    "current Skill differs from the review base; refusing stale update"
                )
            old_registry = self.skills.registry
            reloaded = self.version_store.apply(snapshot, candidate, candidate_hash)
            self.skills.registry = reloaded
            try:
                saved = self.repository.finish_skill_review(
                    review.id,
                    status=SkillReviewStatus.ACCEPTED,
                    decision=SkillReviewDecision.UPDATE,
                    review_report=report,
                    candidate_skill_content=candidate,
                    candidate_skill_hash=candidate_hash,
                    applied=True,
                )
            except Exception:
                self.version_store.restore(snapshot)
                self.skills.registry = old_registry
                raise
            self._save_review_best_effort(saved)
            return True
        except CandidateRejectedError as error:
            saved = self.repository.finish_skill_review(
                review.id,
                status=SkillReviewStatus.REJECTED,
                decision=SkillReviewDecision.UPDATE,
                review_report=(
                    result.model_dump(mode="json") if "result" in locals() else {}
                ),
                candidate_skill_content=(
                    result.candidate_skill if "result" in locals() else None
                ),
                candidate_skill_hash=(
                    hashlib.sha256((result.candidate_skill or "").encode("utf-8")).hexdigest()
                    if "result" in locals() else None
                ),
                error_message=str(error),
            )
            self._save_review_best_effort(saved)
            return True
        except Exception as error:
            saved = self.repository.finish_skill_review(
                review.id,
                status=SkillReviewStatus.FAILED,
                decision=None,
                review_report={},
                error_message=f"{type(error).__name__}: {error}",
            )
            self._save_review_best_effort(saved)
            return False

    def _save_review_best_effort(self, review: SkillReview) -> None:
        try:
            self.version_store.save_review(review)
        except Exception:
            pass

    def _validate_candidate(
        self,
        review: SkillReview,
        invocations: list[SkillInvocation],
        result: SkillReviewResult,
    ) -> str:
        candidate = result.candidate_skill or ""
        if not candidate.strip():
            raise CandidateRejectedError("candidate Skill is empty")
        allowed_size = max(
            int(len(review.base_skill_content) * self.max_growth_ratio),
            len(review.base_skill_content) + self.max_growth_characters,
        )
        if len(candidate) > allowed_size:
            raise CandidateRejectedError("candidate Skill is excessively larger than its base")
        if not result.proposed_changes:
            raise CandidateRejectedError("UPDATE must contain at least one proposed change")
        for change in result.proposed_changes:
            evidence = set(change.evidence_invocations)
            if not evidence <= set(range(1, self.batch_size + 1)):
                raise CandidateRejectedError("change references an invocation outside the batch")
            if len(evidence) < 2:
                raise CandidateRejectedError(
                    "a Skill change requires repeated evidence from at least two invocations"
                )
        for invocation in invocations:
            objective = invocation.task_objective.strip()
            if len(objective) >= 24 and objective in candidate:
                raise CandidateRejectedError("candidate contains task-specific objective text")
        with tempfile.TemporaryDirectory() as directory:
            skill_dir = Path(directory) / review.skill_name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(candidate, encoding="utf-8")
            try:
                registry = SkillRegistry.discover(directory)
                metadata = registry.metadata(review.skill_name)
                loaded = registry.load(review.skill_name, [review.skill_name])
            except Exception as error:
                raise CandidateRejectedError(
                    f"candidate cannot be loaded by SkillRegistry: {error}"
                ) from error
        if metadata.name != review.skill_name or not metadata.description.strip():
            raise CandidateRejectedError("candidate changed name or removed description")
        body_parts = loaded.split("---", 2)
        if len(body_parts) < 3 or not body_parts[2].strip():
            raise CandidateRejectedError("candidate Markdown body is empty")
        return hashlib.sha256(candidate.encode("utf-8")).hexdigest()
