from workchestra.coding import RepositoryExplorer
from workchestra.sandbox import LocalSandbox, SandboxPolicy


def test_repository_map_is_bounded_and_ignores_generated_directories(tmp_path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('app')\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_app(): pass\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "secret").write_text("ignored")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "package.js").write_text("ignored")
    explorer = RepositoryExplorer(LocalSandbox(SandboxPolicy(root=tmp_path)))

    repository_map = explorer.build_map(".")

    paths = {entry.path for entry in repository_map.entries}
    assert "src/app.py" in paths
    assert "tests/test_app.py" in paths
    assert not any(".git" in path or "node_modules" in path for path in paths)
    assert explorer.find_tests(".") == [str(tmp_path / "tests" / "test_app.py")]


def test_repository_map_reports_truncation(tmp_path) -> None:
    for number in range(10):
        (tmp_path / f"file_{number}.py").write_text("")
    explorer = RepositoryExplorer(LocalSandbox(SandboxPolicy(root=tmp_path)))

    repository_map = explorer.build_map(".", max_files=3)

    assert repository_map.truncated
    assert len(repository_map.entries) == 3
