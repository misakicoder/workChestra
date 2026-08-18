import asyncio

import pytest

from workchestra.sandbox import LocalSandbox, SandboxPolicy
from workchestra.sandbox.local import CommandTimeoutError, SandboxViolation
from workchestra.tools.local import ApplyPatchTool, GrepTool, ReadFileTool, WriteFileTool


def sandbox(tmp_path, **overrides) -> LocalSandbox:
    values = {
        "root": tmp_path,
        "allowed_commands": ["python3", "sleep", "printf"],
        "timeout": 5,
        "max_output_bytes": 1000,
    }
    values.update(overrides)
    return LocalSandbox(SandboxPolicy(**values))


@pytest.mark.parametrize("path", ["../escape", "../../etc/passwd", "/etc/passwd"])
def test_sandbox_rejects_path_escape(tmp_path, path) -> None:
    with pytest.raises(SandboxViolation):
        sandbox(tmp_path).resolve_path(path)


def test_sandbox_rejects_command_not_on_allowlist(tmp_path) -> None:
    with pytest.raises(SandboxViolation):
        asyncio.run(sandbox(tmp_path).run(["sh", "-c", "echo unsafe"]))


def test_sandbox_command_timeout(tmp_path) -> None:
    box = sandbox(tmp_path, timeout=0.05)
    with pytest.raises(CommandTimeoutError):
        asyncio.run(box.run(["sleep", "1"]))


def test_sandbox_truncates_command_output(tmp_path) -> None:
    box = sandbox(tmp_path, max_output_bytes=10)
    result = asyncio.run(box.run(["printf", "x" * 100]))
    assert result.truncated
    assert len(result.stdout.encode()) <= 10


def test_local_file_tools_and_structured_patch(tmp_path) -> None:
    box = sandbox(tmp_path)
    write = WriteFileTool(box)
    read = ReadFileTool(box)
    grep = GrepTool(box)
    patch = ApplyPatchTool(box)

    asyncio.run(write.execute({"path": "a.py", "content": "value = 1\nprint(value)\n"}))
    assert "1: value = 1" in asyncio.run(read.execute({"path": "a.py", "end_line": 1}))
    matches = asyncio.run(grep.execute({"path": ".", "pattern": "print"}))
    assert matches[0]["line"] == 2
    result = asyncio.run(patch.execute({
        "target_file": "a.py", "old_content": "value = 1",
        "new_content": "value = 2", "reason": "fix value",
    }))
    assert "-value = 1" in result["diff"]
    assert (tmp_path / "a.py").read_text() == "value = 2\nprint(value)\n"


def test_patch_requires_unique_old_context(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("same\nsame\n")
    patch = ApplyPatchTool(sandbox(tmp_path))
    with pytest.raises(ValueError, match="exactly once"):
        asyncio.run(patch.execute({
            "target_file": "a.txt", "old_content": "same",
            "new_content": "new", "reason": "ambiguous",
        }))
