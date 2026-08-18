from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AgentProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    allowed_skills: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)


class AgentProfileRegistry:
    def __init__(self, profiles: list[AgentProfile]) -> None:
        self._profiles = {profile.name: profile for profile in profiles}
        if len(self._profiles) != len(profiles):
            raise ValueError("agent profile names must be unique")

    def get(self, name: str) -> AgentProfile:
        try:
            return self._profiles[name]
        except KeyError as error:
            raise KeyError(f"unknown agent profile {name!r}") from error

    def list(self) -> list[AgentProfile]:
        return list(self._profiles.values())


def builtin_profiles() -> AgentProfileRegistry:
    shared = (
        "Work on exactly one assigned task. Use only the provided tools. "
        "Base conclusions on tool evidence and return a concise result for downstream tasks. "
        "Before claiming that a feature, test, document, or integration is missing, search "
        "the relevant paths and verify the absence. Clearly distinguish verified facts from "
        "inferences, and do not present an unverified gap as an improvement recommendation."
    )
    return AgentProfileRegistry([
        AgentProfile(
            name="general",
            description="Handles general knowledge-work tasks and synthesis.",
            system_prompt=f"You are GeneralAgent. {shared}",
            allowed_skills=["research", "document-summary"],
            allowed_tools=["load_skill", "list_directory", "read_file", "write_file", "search_files", "grep"],
        ),
        AgentProfile(
            name="research",
            description="Investigates a focused question and reports sourced findings.",
            system_prompt=f"You are ResearchAgent. {shared}",
            allowed_skills=["research"],
            allowed_tools=["load_skill", "list_directory", "read_file", "search_files", "grep", "write_file"],
        ),
        AgentProfile(
            name="document",
            description="Reads, compares, summarizes, and drafts documents.",
            system_prompt=f"You are DocumentAgent. {shared}",
            allowed_skills=["document-summary"],
            allowed_tools=["load_skill", "list_directory", "read_file", "search_files", "grep", "write_file"],
        ),
        AgentProfile(
            name="coding",
            description="Explores repositories, patches code, and validates changes.",
            system_prompt=(
                f"You are CodingAgent. {shared} Follow Search → Read → Patch → Test. "
                "Use find_tests or search before making claims about test coverage."
            ),
            allowed_skills=["code-review"],
            allowed_tools=[
                "load_skill", "list_directory", "read_file", "search_files", "grep",
                "write_file", "apply_patch", "run_command", "repository_map", "find_tests",
            ],
        ),
        AgentProfile(
            name="reviewer",
            description="Reviews outputs against objectives and constraints.",
            system_prompt=f"You are ReviewerAgent. {shared}",
            allowed_skills=["code-review", "document-summary", "research"],
            allowed_tools=["load_skill", "list_directory", "read_file", "search_files", "grep"],
        ),
    ])
