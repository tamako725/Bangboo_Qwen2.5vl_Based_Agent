"""Regression check for persisted robot_viewer manual face targets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.robot_viewer_server import (
    FACE_CENTER_LOCAL,
    FACE_SCREEN_TOP_CENTER_LOCAL,
    MotionRuntime,
    face_reference_point_for_action,
)


def main() -> None:
    assert face_reference_point_for_action("M1U0I1E0") is FACE_SCREEN_TOP_CENTER_LOCAL
    assert face_reference_point_for_action("M2U0I1E0") is FACE_CENTER_LOCAL
    assert FACE_SCREEN_TOP_CENTER_LOCAL[2] > FACE_CENTER_LOCAL[2]

    with TemporaryDirectory() as directory:
        state_path = Path(directory) / "face_target.json"
        first = MotionRuntime(None, True, state_path)
        expected = first.set_manual_face_target([0.72, -0.18, 0.61])
        assert expected == [0.72, -0.18, 0.61]
        assert json.loads(state_path.read_text(encoding="utf-8"))["manual_face_target"] == expected

        reopened = MotionRuntime(None, True, state_path)
        assert reopened.manual_face_target is not None
        assert reopened.manual_face_target.tolist() == expected

        reopened.set_manual_face_target(None)
        follow_decision = MotionRuntime(None, True, state_path)
        assert follow_decision.manual_face_target is None
    print("robot_viewer face-target persistence check passed")


if __name__ == "__main__":
    main()
