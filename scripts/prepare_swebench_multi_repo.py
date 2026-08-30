from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def _source_overrides(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        repo, separator, path = value.partition("=")
        if not separator or not repo or not path:
            raise SystemExit(f"Invalid --source value: {value!r}; expected repo=/path")
        result[repo] = Path(path).resolve()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare clean worktrees for a multi-repository SWE-bench sample."
    )
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--instance", action="append")
    args = parser.parse_args()

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if args.instance:
        selected = set(args.instance)
        tasks = [task for task in tasks if task["instance_id"] in selected]
        missing = selected - {task["instance_id"] for task in tasks}
        if missing:
            raise SystemExit(f"Unknown instance IDs: {', '.join(sorted(missing))}")
    overrides = _source_overrides(args.source)
    cache_root = args.cache_root.resolve()
    output = args.output.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    sources = {}
    for repo in sorted({task["repo"] for task in tasks}):
        source = overrides.get(repo, cache_root / repo.replace("/", "__"))
        if not source.exists():
            subprocess.run(
                ["git", "clone", "--no-tags", f"https://github.com/{repo}.git", str(source)],
                check=True,
            )
        sources[repo] = source

    for task in tasks:
        target = output / task["instance_id"]
        if target.exists():
            raise SystemExit(f"Target already exists: {target}")
        subprocess.run(
            [
                "git", "-C", str(sources[task["repo"]]), "worktree", "add",
                "--detach", str(target), task["base_commit"],
            ],
            check=True,
        )
    print(f"Prepared {len(tasks)} worktrees in {output}")


if __name__ == "__main__":
    main()
