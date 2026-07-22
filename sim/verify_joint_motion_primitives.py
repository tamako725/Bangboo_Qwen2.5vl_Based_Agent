#!/usr/bin/env python3
"""Validate generated and parameterized head/ear joint primitives."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from parameterized_joint_primitives import ParameterizedJointPrimitiveLibrary


ROOT = Path(__file__).resolve().parent
ASSET_ROOT = ROOT / "assets" / "joint_motion_primitives"


def main() -> None:
    library = ParameterizedJointPrimitiveLibrary()
    errors: list[str] = []
    expected = {"head": 14, "ears": 5}

    for track, count in expected.items():
        ids = library.known_primitives(track)
        if ids != tuple(f"{index:03d}" for index in range(1, count + 1)):
            errors.append(f"{track}: 编号不连续")
        for primitive_id in ids:
            clip = library.clip(track, primitive_id)
            targets = np.asarray(clip["targets_radians"], dtype=np.float64)
            if targets.ndim != 2 or targets.shape[1] != len(clip["joints"]):
                errors.append(f"{track}/{primitive_id}: 目标矩阵尺寸错误")
                continue
            if not np.isfinite(targets).all():
                errors.append(f"{track}/{primitive_id}: 存在非有限目标")
            for joint_index, joint in enumerate(clip["joints"]):
                lower, upper = np.radians(clip["joint_limits_degrees"][joint])
                if np.any(targets[:, joint_index] < lower - 1e-9) or np.any(
                    targets[:, joint_index] > upper + 1e-9
                ):
                    errors.append(f"{track}/{primitive_id}: {joint} 超过限位")
            for elapsed in (0.0, clip["duration_seconds"] / 2, clip["duration_seconds"]):
                sample = library.sample(
                    track, primitive_id, elapsed, loop=False, blend_seconds=0
                )
                if not all(math.isfinite(value) for value in sample["values_radians"].values()):
                    errors.append(f"{track}/{primitive_id}: 参数化采样出现非有限值")
            if clip["mode"] == "oscillation":
                epsilon = 1e-5
                for seam in (clip["duration_seconds"], clip["duration_seconds"] * 2):
                    before = library.sample(
                        track, primitive_id, seam - epsilon, loop=True, blend_seconds=0
                    )["values_radians"]
                    after = library.sample(
                        track, primitive_id, seam + epsilon, loop=True, blend_seconds=0
                    )["values_radians"]
                    if max(abs(before[name] - after[name]) for name in before) > 1e-3:
                        errors.append(f"{track}/{primitive_id}: 循环接缝不连续")

    turn_duration = library.clip("head", "006")["duration_seconds"] * 2
    turn = library.sample(
        "head",
        "006",
        turn_duration,
        speed_scale=0.5,
        target_angle_degrees=-30,
        blend_seconds=0,
        loop=False,
    )
    if abs(math.degrees(turn["values_radians"]["yaw_link"]) + 30) > 1e-6:
        errors.append("head/006: 目标角控制错误")

    shake_clip = library.clip("head", "009")
    shake_duration = shake_clip["duration_seconds"] / 1.5
    shake_values = [
        math.degrees(
            library.sample(
                "head",
                "009",
                shake_duration * step / 200,
                speed_scale=1.5,
                amplitude_degrees=12,
                blend_seconds=0,
                loop=True,
            )["values_radians"]["yaw_link"]
        )
        for step in range(201)
    ]
    peak = max(abs(value) for value in shake_values)
    if peak < 10 or peak > 12.000001:
        errors.append(f"head/009: 幅度控制错误 {peak}")

    if errors:
        raise SystemExit("关节原语校验失败：\n- " + "\n- ".join(errors))
    print("关节原语校验通过：head=14 ears=5，速度/幅度/目标角/限位均有效。")


if __name__ == "__main__":
    main()
