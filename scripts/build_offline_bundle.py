"""Build a transport archive that includes git-ignored local model weights."""

from __future__ import annotations

import argparse
import os
import tarfile


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_NAME = os.path.basename(PROJECT_DIR)
EXCLUDED_TOP_LEVEL = {
    ".git", ".client-venv311", "output", "runtime", "tmp", "tools", "__pycache__",
}


def should_include(path):
    relative = os.path.relpath(path, PROJECT_DIR)
    parts = relative.split(os.sep)
    generated_model_cache = (
        len(parts) >= 3
        and parts[0] == "client"
        and parts[1] == "model_cache"
        and parts[2] in {"models", ".lock", "matplotlib"}
    )
    return not (
        parts[0] in EXCLUDED_TOP_LEVEL
        or "__pycache__" in parts
        or path.endswith((".pyc", ".DS_Store"))
        or generated_model_cache
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(PROJECT_DIR), f"{PROJECT_NAME}-offline.tar"),
    )
    args = parser.parse_args()
    output = os.path.abspath(args.output)
    with tarfile.open(output, "w") as archive:
        for root, directories, files in os.walk(PROJECT_DIR):
            directories[:] = [
                item for item in directories if should_include(os.path.join(root, item))
            ]
            for filename in files:
                path = os.path.join(root, filename)
                if should_include(path) and os.path.abspath(path) != output:
                    arcname = os.path.join(PROJECT_NAME, os.path.relpath(path, PROJECT_DIR))
                    archive.add(path, arcname=arcname, recursive=False)
    print(f"离线源码+模型包已生成: {output}")
    print("目标Mac解压后创建Python 3.11虚拟环境并安装 client/requirements.txt。")


if __name__ == "__main__":
    main()
