from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class SkillFormatError(ValueError):
    pass


class SkillMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    path: Path


class SkillLoader:
    """Reads only frontmatter during discovery; body loading is an explicit second step."""

    def read_metadata(self, path: str | Path) -> SkillMetadata:
        skill_path = Path(path)
        with skill_path.open("r", encoding="utf-8") as handle:
            if handle.readline().strip() != "---":
                raise SkillFormatError(f"{skill_path} must start with YAML frontmatter")
            values: dict[str, str] = {}
            for line in handle:
                stripped = line.strip()
                if stripped == "---":
                    break
                if ":" in line:
                    key, value = line.split(":", 1)
                    values[key.strip()] = value.strip().strip('"\'')
            else:
                raise SkillFormatError(f"{skill_path} has unclosed frontmatter")
        if not values.get("name") or not values.get("description"):
            raise SkillFormatError(f"{skill_path} requires name and description")
        return SkillMetadata(
            name=values["name"], description=values["description"], path=skill_path
        )

    def load_content(self, metadata: SkillMetadata) -> str:
        return metadata.path.read_text(encoding="utf-8")
