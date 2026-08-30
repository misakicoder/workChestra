from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SkillFailurePattern(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(min_length=1)
    evidence_invocations: list[int] = Field(min_length=1)
    root_cause: str = Field(min_length=1)


class SkillProposedChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1)
    old_instruction: str
    new_instruction: str = Field(min_length=1)
    evidence_invocations: list[int] = Field(min_length=1)


class SkillReviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["KEEP", "UPDATE"]
    summary: str = Field(min_length=1)
    successful_patterns: list[str]
    failure_patterns: list[SkillFailurePattern]
    proposed_changes: list[SkillProposedChange]
    confidence: float = Field(ge=0.0, le=1.0)
    candidate_skill: str | None = None

    @model_validator(mode="after")
    def candidate_matches_decision(self) -> "SkillReviewResult":
        if self.decision == "UPDATE" and not (self.candidate_skill or "").strip():
            raise ValueError("UPDATE requires a complete candidate_skill")
        if self.decision == "KEEP" and self.candidate_skill is not None:
            raise ValueError("KEEP requires candidate_skill to be null")
        return self
