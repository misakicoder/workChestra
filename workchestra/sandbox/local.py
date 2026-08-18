from __future__ import annotations

import asyncio
import shlex
import os
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from workchestra.sandbox.policy import SandboxPolicy


class SandboxViolation(PermissionError):
    pass


class CommandTimeoutError(TimeoutError):
    pass


class CommandResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    argv: list[str]
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool = False


class LocalSandbox:
    def __init__(self, policy: SandboxPolicy) -> None:
        self.policy = policy
        self.root = policy.root.resolve()
        directories = policy.allowed_directories or [self.root]
        self.allowed_directories = [directory.resolve() for directory in directories]
        self.working_directory = (
            policy.working_directory.resolve()
            if policy.working_directory else self.root
        )
        self.resolve_path(self.working_directory)
        self.allowed_commands = [tuple(shlex.split(item)) for item in policy.allowed_commands]

    def resolve_path(self, path: str | Path, *, must_exist: bool = False) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if not any(resolved.is_relative_to(directory) for directory in self.allowed_directories):
            raise SandboxViolation(f"path escapes allowed directories: {path}")
        if must_exist and not resolved.exists():
            raise FileNotFoundError(resolved)
        return resolved

    async def run(
        self, argv: list[str], *, cwd: str | Path | None = None
    ) -> CommandResult:
        if not argv or not all(isinstance(item, str) and item for item in argv):
            raise ValueError("argv must be a non-empty list of strings")
        command = tuple(argv)
        if not any(command[: len(prefix)] == prefix for prefix in self.allowed_commands):
            raise SandboxViolation(f"command is not allowed: {' '.join(argv)}")
        command_cwd = self.resolve_path(cwd or self.working_directory, must_exist=True)
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                argv,
                cwd=command_cwd,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
            )
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.policy.timeout
            output_limit_exceeded = False
            try:
                while process.poll() is None:
                    if loop.time() >= deadline:
                        process.kill()
                        process.wait()
                        raise CommandTimeoutError(
                            f"command exceeded {self.policy.timeout} seconds"
                        )
                    output_size = (
                        os.fstat(stdout_file.fileno()).st_size
                        + os.fstat(stderr_file.fileno()).st_size
                    )
                    if output_size > self.policy.max_output_bytes:
                        output_limit_exceeded = True
                        process.kill()
                        process.wait()
                        break
                    await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                raise
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read()
            stderr = stderr_file.read()
        limit = self.policy.max_output_bytes
        truncated = output_limit_exceeded or len(stdout) + len(stderr) > limit
        if truncated:
            stdout_budget = min(len(stdout), limit)
            stdout = stdout[:stdout_budget]
            stderr = stderr[: max(0, limit - stdout_budget)]
        return CommandResult(
            argv=argv,
            cwd=str(command_cwd),
            exit_code=process.returncode,
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            truncated=truncated,
        )
