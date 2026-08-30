from __future__ import annotations

import shlex
from pathlib import Path, PurePosixPath

from workchestra.sandbox.local import CommandResult, LocalSandbox, SandboxViolation
from workchestra.sandbox.policy import SandboxPolicy


class DockerCommandSandbox(LocalSandbox):
    """Use local files but execute non-git commands in a pinned container image."""

    def __init__(
        self,
        policy: SandboxPolicy,
        image: str,
        *,
        container_root: str = "/testbed",
    ) -> None:
        super().__init__(policy)
        self.image = image
        self.container_root = PurePosixPath(container_root)
        self._docker_runner = LocalSandbox(SandboxPolicy(
            root=self.root,
            allowed_commands=["docker run"],
            timeout=policy.timeout,
            max_output_bytes=policy.max_output_bytes,
        ))

    def container_invocation(
        self, argv: list[str], *, cwd: str | Path | None = None
    ) -> tuple[list[str], Path]:
        if not argv or not all(isinstance(item, str) and item for item in argv):
            raise ValueError("argv must be a non-empty list of strings")
        command = tuple(argv)
        if not any(
            command[: len(prefix)] == prefix for prefix in self.allowed_commands
        ):
            raise SandboxViolation(f"command is not allowed: {' '.join(argv)}")
        command_cwd = self.resolve_path(cwd or self.working_directory, must_exist=True)
        relative_cwd = command_cwd.relative_to(self.root)
        container_cwd = self.container_root.joinpath(*relative_cwd.parts)
        mapped_argv = [self._map_argument(item) for item in argv]
        invocation = [
            "docker", "run", "--rm", "--network", "none",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{self.root}:{self.container_root}",
            "-w", str(container_cwd), self.image,
            "/bin/bash", "-lc",
            (
                "command_args=(\"$@\"); set --; "
                "source /opt/miniconda3/bin/activate && conda activate testbed && "
                "exec \"${command_args[@]}\""
            ),
            "workchestra-command", *mapped_argv,
        ]
        return invocation, command_cwd

    async def run(
        self, argv: list[str], *, cwd: str | Path | None = None
    ) -> CommandResult:
        if argv and argv[0] == "git":
            return await super().run(argv, cwd=cwd)
        invocation, command_cwd = self.container_invocation(argv, cwd=cwd)
        result = await self._docker_runner.run(invocation, cwd=self.root)
        return CommandResult(
            argv=argv,
            cwd=str(command_cwd),
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            truncated=result.truncated,
        )

    def _map_argument(self, value: str) -> str:
        candidate = Path(value)
        if not candidate.is_absolute():
            return value
        try:
            relative = candidate.resolve().relative_to(self.root)
        except (OSError, ValueError):
            return value
        return str(self.container_root.joinpath(*relative.parts))
