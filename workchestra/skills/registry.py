from __future__ import annotations

from pathlib import Path

from workchestra.skills.loader import SkillLoader, SkillMetadata


class SkillRegistry:
    def __init__(
        self, loader: SkillLoader | None = None, *, root: str | Path | None = None
    ) -> None:
        self.loader = loader or SkillLoader()
        self.root = Path(root) if root is not None else None
        self._skills: dict[str, SkillMetadata] = {}

    @classmethod
    def discover(cls, root: str | Path = "skills") -> SkillRegistry:
        root_path = Path(root)
        registry = cls(root=root_path)
        if not root_path.exists():
            return registry
        for path in sorted(root_path.glob("*/SKILL.md")):
            registry.register(registry.loader.read_metadata(path))
        return registry

    def register(self, metadata: SkillMetadata) -> None:
        if metadata.name in self._skills:
            raise ValueError(f"skill {metadata.name!r} is already registered")
        self._skills[metadata.name] = metadata

    def list(self, allowed_names: list[str] | None = None) -> list[SkillMetadata]:
        names = set(allowed_names) if allowed_names is not None else None
        return [
            skill for skill in self._skills.values()
            if names is None or skill.name in names
        ]

    def load(self, name: str, allowed_names: list[str]) -> str:
        if name not in allowed_names:
            raise PermissionError(f"skill {name!r} is not allowed for this agent")
        try:
            metadata = self._skills[name]
        except KeyError as error:
            raise KeyError(f"unknown skill {name!r}") from error
        return self.loader.load_content(metadata)

    def metadata(self, name: str) -> SkillMetadata:
        try:
            return self._skills[name]
        except KeyError as error:
            raise KeyError(f"unknown skill {name!r}") from error
