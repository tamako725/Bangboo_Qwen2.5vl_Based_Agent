"""Regression checks for the animated phases used by the face-attention story."""

from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.action_motion_library import ActionMotionLibrary
from sim.robot_viewer_server import FACE_CENTER_LOCAL
from sim.spatial_attention import SpatialAttentionController


def advance(library: ActionMotionLibrary, code: str, start: float, seconds: float) -> tuple[float, list[tuple[str, int]]]:
    now = start
    seen: list[tuple[str, int]] = []
    for _ in range(round(seconds * 60)):
        library.get_targets(code, now)
        context = library.playback_context(now)
        signature = (library.phase, context["frame_count"])
        if not seen or seen[-1] != signature:
            seen.append(signature)
        now += 1 / 60
    return now, seen


def main() -> None:
    library = ActionMotionLibrary()
    gentle_response = library._motions["M2U0I1E0"]
    assert gentle_response.is_single and gentle_response.entry.n == 251, (
        "温柔回应必须完整播放原始 251 帧 BVH，不可切帧、重组循环或调整倍率"
    )
    now, phases = advance(library, "M2U0I1E0", 0.0, 10.0)
    assert all(phase == "single" and frame_count == 251 for phase, frame_count in phases), (
        "温柔回应在原始动作完成前不应进入人为 loop 或固定姿态"
    )
    raw_library = ActionMotionLibrary()
    raw_library.get_targets("M2U0I1E0", 0.0)
    direct = raw_library.get_targets("M2U0I1E0", 1.0)
    expected = raw_library._motions["M2U0I1E0"].entry.sample(1.0)
    assert np.allclose(direct, expected), "温柔回应的原始 BVH 帧不可经过速度限制器"

    transition_library = ActionMotionLibrary()
    for frame in range(120):
        transition_library.get_targets("M2U0I1E0", frame / 60)
    transition_library.get_targets("M4U0I1E0", 2.0)
    transition_context = transition_library.playback_context(4.5)
    assert transition_context["phase"] == "to_half_awake", "半梦半醒没有进入专属收束阶段"
    assert transition_context["code"] == "M4U0I1E0", "收束阶段没有向表情系统声明半梦半醒"
    assert 0.49 <= transition_context["transition_progress"] <= 0.51, "收束进度不正确"

    # M2 锁定人脸后进入半梦半醒时，收束的第一个采样必须承接“叠加空间
    # 注视后的最终显示姿态”，不能退回未注视的原始 M2 BVH 帧。
    attention_library = ActionMotionLibrary()
    attention = SpatialAttentionController(enabled=True)
    face_target = np.array((0.40, -0.25, 0.48), dtype=np.float64)
    previous_pose = None
    transition_step = None
    for frame in range(301):
        now = frame / 60.0
        code = "M2U0I1E0" if now < 5.0 else "M4U0I1E0"
        attention.update_target_vector(face_target - FACE_CENTER_LOCAL, now)
        pose = attention_library.get_targets(code, now, pose_modifier=attention.modify_pose)
        if now == 5.0:
            transition_step = float(np.rad2deg(np.abs(pose - previous_pose).max()))
        previous_pose = pose
    assert transition_step is not None and transition_step <= 1.0, (
        f"温柔回应注视->半梦半醒首帧跳变: {transition_step:.3f}°"
    )

    _, shy_phases = advance(library, "M1U1I1E0", now, 4.0)
    assert all(phase != "static" for phase, _ in shy_phases), "害羞偷看没有可播放 BVH，退化成固定姿态"

    # 关节目标应连续：60 FPS 采样下，剧本动作切换不允许出现肉眼可见的硬跳。
    library = ActionMotionLibrary()
    last = None
    max_step_deg = 0.0
    now = 0.0
    for code, duration in (("M2U1I1E0", 6.0), ("M1U1I1E0", 4.0)):
        for _ in range(round(duration * 60)):
            pose = library.get_targets(code, now)
            if last is not None:
                max_step_deg = max(max_step_deg, float(np.rad2deg(np.abs(pose - last).max())))
            last = pose
            now += 1 / 60
    assert max_step_deg <= 3.0, f"现场注视剧本切换跳变过大: {max_step_deg:.3f}°/帧"
    print(f"face-attention story check passed (max_step={max_step_deg:.3f}°/frame)")


if __name__ == "__main__":
    main()
