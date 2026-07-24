"""Select the exact Rule-Based offline loop or the retained Qwen online loop."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


CLIENT_DIR = Path(__file__).resolve().parent
RULE_OFFLINE_DIR = CLIENT_DIR / "rule_offline"


def _cloud_enabled():
    return os.environ.get("BOMB_CLOUD_ENABLED", "1").strip().lower() in {
        "1", "true", "yes", "on"
    }


def main():
    # rule_offline保持与Rule-Based原项目逐字一致，其中用户库存储路径是相对路径。
    # 固定工作目录后，在线与离线无论从哪里启动都共享项目根目录下的user_library。
    os.chdir(CLIENT_DIR.parent)
    if _cloud_enabled():
        # Online enhancement remains isolated from the authoritative offline path.
        from qwen_live_demo import main as qwen_main

        return qwen_main()

    # The files in rule_offline are byte-for-byte copies of the Rule-Based
    # project.  Put that directory first so its B/C/D lines, decision engine and
    # user library cannot accidentally resolve to a Qwen compatibility module.
    sys.path.insert(0, str(RULE_OFFLINE_DIR))
    from offline_display_adapter import install

    install()
    runpy.run_path(str(RULE_OFFLINE_DIR / "bombu_live_demo.py"), run_name="__main__")


if __name__ == "__main__":
    main()
