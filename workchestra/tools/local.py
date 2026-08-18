from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from workchestra.core.models import ToolExecutionContext
from workchestra.coding import RepositoryExplorer
from workchestra.llm.models import ToolDefinition
from workchestra.sandbox import LocalSandbox
from workchestra.tools.base import Tool


class LocalTool(Tool):
    name = ""
    description = ""
    input_schema: dict[str, Any] = {"type": "object"}

    def __init__(self, sandbox: LocalSandbox) -> None:
        self.sandbox = sandbox

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
        )


class ListDirectoryTool(LocalTool):
    name = "list_directory"
    description = "List direct children of an allowed directory."
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}},
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        path = self.sandbox.resolve_path(arguments.get("path", "."), must_exist=True)
        if not path.is_dir():
            raise NotADirectoryError(path)
        return [
            {"name": child.name, "path": str(child), "type": "directory" if child.is_dir() else "file"}
            for child in sorted(path.iterdir(), key=lambda item: item.name)
        ]


class ReadFileTool(LocalTool):
    name = "read_file"
    description = "Read a selected UTF-8 file range with 1-based line numbers."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "minimum": 1, "default": 1},
            "end_line": {"type": ["integer", "null"], "minimum": 1},
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        path = self.sandbox.resolve_path(arguments["path"], must_exist=True)
        if not path.is_file():
            raise IsADirectoryError(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        start = int(arguments.get("start_line", 1))
        end = arguments.get("end_line")
        selected = lines[start - 1 : int(end) if end is not None else None]
        content = "\n".join(f"{number}: {line}" for number, line in enumerate(selected, start))
        encoded = content.encode()
        if len(encoded) > self.sandbox.policy.max_output_bytes:
            content = encoded[: self.sandbox.policy.max_output_bytes].decode("utf-8", errors="ignore")
        return content


class WriteFileTool(LocalTool):
    name = "write_file"
    description = "Write UTF-8 content to an allowed path."
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        path = self.sandbox.resolve_path(arguments["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(arguments["content"], encoding="utf-8")
        return {"path": str(path), "bytes_written": len(arguments["content"].encode())}


class SearchFilesTool(LocalTool):
    name = "search_files"
    description = "Search file paths by a case-insensitive name fragment."
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}, "query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        root = self.sandbox.resolve_path(arguments.get("path", "."), must_exist=True)
        query = arguments["query"].lower()
        return [str(path) for path in root.rglob("*") if path.is_file() and query in path.name.lower()][:500]


class GrepTool(LocalTool):
    name = "grep"
    description = "Search UTF-8 text files with a regular expression."
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}, "pattern": {"type": "string"}},
        "required": ["pattern"],
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        root = self.sandbox.resolve_path(arguments.get("path", "."), must_exist=True)
        pattern = re.compile(arguments["pattern"])
        files = [root] if root.is_file() else root.rglob("*")
        matches = []
        for path in files:
            if not path.is_file():
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            for number, line in enumerate(lines, 1):
                if pattern.search(line):
                    matches.append({"path": str(path), "line": number, "text": line})
                    if len(matches) >= 500:
                        return matches
        return matches


class ApplyPatchTool(LocalTool):
    name = "apply_patch"
    description = "Replace one exact old context with new content and return a unified diff."
    input_schema = {
        "type": "object",
        "properties": {
            "target_file": {"type": "string"},
            "old_content": {"type": "string"},
            "new_content": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["target_file", "old_content", "new_content", "reason"],
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        path = self.sandbox.resolve_path(arguments["target_file"], must_exist=True)
        old_file = path.read_text(encoding="utf-8")
        old_content = arguments["old_content"]
        occurrences = old_file.count(old_content)
        if occurrences != 1:
            raise ValueError(f"old_content must occur exactly once; found {occurrences}")
        new_file = old_file.replace(old_content, arguments["new_content"], 1)
        diff = "".join(difflib.unified_diff(
            old_file.splitlines(keepends=True),
            new_file.splitlines(keepends=True),
            fromfile=str(path),
            tofile=str(path),
        ))
        path.write_text(new_file, encoding="utf-8")
        return {"path": str(path), "reason": arguments["reason"], "diff": diff}


class RunCommandTool(LocalTool):
    name = "run_command"
    description = "Run an allowlisted argv command without a shell."
    input_schema = {
        "type": "object",
        "properties": {
            "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "cwd": {"type": ["string", "null"]},
        },
        "required": ["argv"],
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        result = await self.sandbox.run(arguments["argv"], cwd=arguments.get("cwd"))
        return result.model_dump()


class RepositoryMapTool(LocalTool):
    name = "repository_map"
    description = "Build a bounded repository tree while ignoring generated/vendor directories."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "default": "."},
            "max_depth": {"type": "integer", "minimum": 1, "maximum": 10, "default": 4},
            "max_files": {"type": "integer", "minimum": 1, "maximum": 2000, "default": 500},
        },
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        return RepositoryExplorer(self.sandbox).build_map(
            arguments.get("path", "."),
            max_depth=int(arguments.get("max_depth", 4)),
            max_files=int(arguments.get("max_files", 500)),
        ).model_dump()


class FindTestsTool(LocalTool):
    name = "find_tests"
    description = "Locate likely test files without reading the entire repository."
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}},
        "additionalProperties": False,
    }

    async def execute(self, arguments, context=None):
        return RepositoryExplorer(self.sandbox).find_tests(arguments.get("path", "."))


def local_tools(sandbox: LocalSandbox) -> list[Tool]:
    return [
        ListDirectoryTool(sandbox), ReadFileTool(sandbox), WriteFileTool(sandbox),
        SearchFilesTool(sandbox), GrepTool(sandbox), ApplyPatchTool(sandbox),
        RunCommandTool(sandbox), RepositoryMapTool(sandbox), FindTestsTool(sandbox),
    ]
