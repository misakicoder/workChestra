from pathlib import Path

from workchestra.sandbox import DockerCommandSandbox, SandboxPolicy


def test_container_invocation_maps_workspace_paths(tmp_path: Path) -> None:
    source = tmp_path / "tests" / "test_example.py"
    source.parent.mkdir()
    source.write_text("", encoding="utf-8")
    sandbox = DockerCommandSandbox(
        SandboxPolicy(
            root=tmp_path,
            allowed_commands=["python", "git"],
            timeout=30,
        ),
        "example/test-image:latest",
    )

    invocation, cwd = sandbox.container_invocation(
        ["python", str(source)], cwd=source.parent
    )

    assert cwd == source.parent
    assert "example/test-image:latest" in invocation
    assert "/testbed/tests/test_example.py" in invocation
    assert invocation[invocation.index("-w") + 1] == "/testbed/tests"
    assert any("conda activate testbed" in item for item in invocation)


def test_container_invocation_enforces_original_allowlist(tmp_path: Path) -> None:
    sandbox = DockerCommandSandbox(
        SandboxPolicy(root=tmp_path, allowed_commands=["python"]),
        "example/test-image:latest",
    )

    try:
        sandbox.container_invocation(["bash", "-c", "echo unsafe"])
    except PermissionError as error:
        assert "command is not allowed" in str(error)
    else:
        raise AssertionError("disallowed command was accepted")
