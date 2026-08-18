from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from workchestra.sandbox import LocalSandbox


DEFAULT_IGNORES = {
    ".git", ".hg", ".svn", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".tox", ".venv", "__pycache__", "build", "dist", "node_modules", "vendor",
}


class RepositoryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    type: str
    size: int | None = None


class RepositoryMap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: str
    entries: list[RepositoryEntry]
    truncated: bool = False


class RepositoryExplorer:
    def __init__(self, sandbox: LocalSandbox) -> None:
        self.sandbox = sandbox

    def build_map(
        self, path: str = ".", *, max_depth: int = 4, max_files: int = 500
    ) -> RepositoryMap:
        root = self.sandbox.resolve_path(path, must_exist=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        entries: list[RepositoryEntry] = []
        truncated = False

        def visit(directory: Path, depth: int) -> None:
            nonlocal truncated
            if truncated or depth > max_depth:
                return
            for child in sorted(directory.iterdir(), key=lambda item: item.name):
                if child.name in DEFAULT_IGNORES:
                    continue
                relative = child.relative_to(root).as_posix()
                if child.is_dir():
                    entries.append(RepositoryEntry(path=relative, type="directory"))
                    visit(child, depth + 1)
                elif child.is_file():
                    entries.append(RepositoryEntry(
                        path=relative, type="file", size=child.stat().st_size
                    ))
                if len(entries) >= max_files:
                    truncated = True
                    return

        visit(root, 1)
        return RepositoryMap(root=str(root), entries=entries, truncated=truncated)

    def find_tests(self, path: str = ".", *, max_results: int = 200) -> list[str]:
        root = self.sandbox.resolve_path(path, must_exist=True)
        patterns = (
            "test_", "_test.py", ".test.", ".spec.", "tests", "test", "spec",
        )
        results = []
        candidates = [root] if root.is_file() else root.rglob("*")
        for candidate in candidates:
            if not candidate.is_file() or any(part in DEFAULT_IGNORES for part in candidate.parts):
                continue
            lowered = candidate.name.lower()
            if any(pattern in lowered for pattern in patterns):
                results.append(str(candidate))
                if len(results) >= max_results:
                    break
        return results
