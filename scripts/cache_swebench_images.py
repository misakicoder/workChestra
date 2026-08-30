from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path


def _image_exists(image: str) -> bool:
    return subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import official SWE-bench images through skopeo when docker pull is unavailable."
    )
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--all-tasks", action="store_true",
        help="Cache every task image, including instances whose current patch is empty.",
    )
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path(tempfile.gettempdir()) / "swebench-oci-cache",
    )
    args = parser.parse_args()
    cache_dir = args.cache_dir.resolve()

    tasks = {
        item["instance_id"]: item
        for item in json.loads(args.tasks.read_text(encoding="utf-8"))
    }
    predictions = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    images = (
        [item["image"] for item in tasks.values()]
        if args.all_tasks
        else [
            tasks[item["instance_id"]]["image"]
            for item in predictions
            if item.get("model_patch")
        ]
    )
    env = dict(os.environ)
    env["GODEBUG"] = "http2client=0"
    for index, image in enumerate(dict.fromkeys(images), 1):
        if _image_exists(image):
            print(f"[{index}/{len(images)}] cached {image}", flush=True)
            continue
        archive = Path(tempfile.gettempdir()) / (
            "swebench-" + image.rsplit("/", 1)[-1].replace(":", "-") + ".tar"
        )
        cache_tag = image.rsplit("/", 1)[-1].split(":", 1)[0]
        if archive.exists():
            archive.unlink()
        print(f"[{index}/{len(images)}] downloading {image}", flush=True)
        last_error = None
        for attempt in range(1, 4):
            try:
                subprocess.run(
                    [
                        "skopeo", "copy", "--retry-times", "3",
                        f"docker://docker.io/{image}", f"oci:{cache_dir}:{cache_tag}",
                    ],
                    check=True,
                    env=env,
                )
                last_error = None
                break
            except subprocess.CalledProcessError as error:
                last_error = error
                print(f"  network attempt {attempt}/3 failed", flush=True)
        if last_error is not None:
            raise last_error
        subprocess.run(
            [
                "skopeo", "copy", f"oci:{cache_dir}:{cache_tag}",
                f"docker-archive:{archive}:{image}",
            ],
            check=True,
            env=env,
        )
        subprocess.run(["docker", "load", "-i", str(archive)], check=True)
        archive.unlink()
        print(f"[{index}/{len(images)}] imported {image}", flush=True)


if __name__ == "__main__":
    main()
