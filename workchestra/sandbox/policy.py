from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class SandboxPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: Path
    allowed_directories: list[Path] = Field(default_factory=list)
    allowed_commands: list[str] = Field(default_factory=list)
    timeout: float = Field(default=60, gt=0)
    max_output_bytes: int = Field(default=1_000_000, gt=0)
    working_directory: Path | None = None
