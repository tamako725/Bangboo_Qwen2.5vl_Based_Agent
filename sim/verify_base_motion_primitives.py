#!/usr/bin/env python3
"""Validate the shared numbered swerve-base primitive catalog."""

from __future__ import annotations

import json
import math
from pathlib import Path

from base_motion_primitives import BaseMotionPrimitiveLibrary


ROOT = Path(__file__).resolve().parent
ACTION_SPEC = ROOT / "action_primitives.json"
SAMPLES_PER_PRIMITIVE = 4001


def _magnitude(*values: float) -> float:
    return math.sqrt(sum(value * value for value in values))


def main() -> None:
    library = BaseMotionPrimitiveLibrary()
    head_ear_spec = json.loads(ACTION_SPEC.read_text(encoding="utf-8"))
    errors: list[str] = []
    limits = library.limits

    for primitive_id, primitive in library.catalog.items():
        duration = float(primitive["duration_seconds"])
        required = library.required_duration(primitive_id)
        if duration + 1e-9 < required:
            errors.append(
                f"{primitive_id}: 标称时长 {duration:.3f}s 小于安全时长 {required:.3f}s"
            )
            continue

        samples = [
            library.sample(primitive_id, duration * index / (SAMPLES_PER_PRIMITIVE - 1))
            for index in range(SAMPLES_PER_PRIMITIVE)
        ]
        if any(
            not math.isfinite(value)
            for sample in samples
            for value in (
                sample.pose.x_m,
                sample.pose.y_m,
                sample.pose.yaw_rad,
                sample.twist.vx_mps,
                sample.twist.vy_mps,
                sample.twist.wz_radps,
            )
        ):
            errors.append(f"{primitive_id}: 采样中出现非有限值")
            continue

        max_linear_speed = max(
            _magnitude(sample.twist.vx_mps, sample.twist.vy_mps) for sample in samples
        )
        max_angular_speed = max(abs(sample.twist.wz_radps) for sample in samples)
        dt = duration / (SAMPLES_PER_PRIMITIVE - 1)
        max_linear_acceleration = max(
            _magnitude(
                (current.twist.vx_mps - previous.twist.vx_mps) / dt,
                (current.twist.vy_mps - previous.twist.vy_mps) / dt,
            )
            for previous, current in zip(samples, samples[1:])
        )
        max_angular_acceleration = max(
            abs(current.twist.wz_radps - previous.twist.wz_radps) / dt
            for previous, current in zip(samples, samples[1:])
        )
        checks = (
            ("线速度", max_linear_speed, limits["max_linear_speed_mps"]),
            ("角速度", max_angular_speed, limits["max_angular_speed_radps"]),
            ("线加速度", max_linear_acceleration, limits["max_linear_acceleration_mps2"]),
            ("角加速度", max_angular_acceleration, limits["max_angular_acceleration_radps2"]),
        )
        for label, measured, limit in checks:
            if measured > limit * 1.005 + 1e-6:
                errors.append(
                    f"{primitive_id}: 峰值{label} {measured:.4f} 超过上限 {limit:.4f}"
                )
        for endpoint, label in ((samples[0], "起点"), (samples[-1], "终点")):
            if _magnitude(
                endpoint.twist.vx_mps,
                endpoint.twist.vy_mps,
                endpoint.twist.wz_radps,
            ) > 1e-9:
                errors.append(f"{primitive_id}: {label}速度不为零")

        # Numerically integrate the emitted body twist and compare it with the
        # analytical SE(2) delta. This catches frame/sign mistakes independently
        # of the browser's swerve-module inverse kinematics.
        integrated_x = integrated_y = integrated_yaw = 0.0
        for index in range(SAMPLES_PER_PRIMITIVE - 1):
            midpoint = library.sample(primitive_id, (index + 0.5) * dt)
            midpoint_yaw = integrated_yaw + 0.5 * midpoint.twist.wz_radps * dt
            cosine = math.cos(midpoint_yaw)
            sine = math.sin(midpoint_yaw)
            integrated_x += (
                cosine * midpoint.twist.vx_mps - sine * midpoint.twist.vy_mps
            ) * dt
            integrated_y += (
                sine * midpoint.twist.vx_mps + cosine * midpoint.twist.vy_mps
            ) * dt
            integrated_yaw += midpoint.twist.wz_radps * dt
        final_pose = samples[-1].pose
        integration_error = max(
            abs(integrated_x - final_pose.x_m),
            abs(integrated_y - final_pose.y_m),
            abs(integrated_yaw - final_pose.yaw_rad),
        )
        if integration_error > 2e-5:
            errors.append(
                f"{primitive_id}: twist 积分与目标位姿不一致，最大误差 {integration_error:.6g}"
            )

    parameterized_forward = library.final_pose(
        "003", duration_seconds=3.0, target_distance_m=0.4
    )
    if abs(parameterized_forward.x_m - 0.4) > 1e-9:
        errors.append("003: target_distance_m 未达到请求距离")
    parameterized_displacement = library.final_pose(
        "003", duration_seconds=3.0, target_displacement_m=[0.3, -0.2]
    )
    if (
        abs(parameterized_displacement.x_m - 0.3) > 1e-9
        or abs(parameterized_displacement.y_m + 0.2) > 1e-9
    ):
        errors.append("003: target_displacement_m 未达到二维目标位移")
    parameterized_turn = library.final_pose(
        "011", duration_seconds=3.0, target_angle_degrees=45.0
    )
    if abs(math.degrees(parameterized_turn.yaw_rad) - 45.0) > 1e-9:
        errors.append("011: target_angle_degrees 未达到请求角度")
    slowed = library.sample("001", 1.9, speed_scale=0.5)
    if slowed.finished or abs(slowed.duration_seconds - 2.0) > 1e-9:
        errors.append("001: speed_scale 没有正确重定时")

    if library.spec.get("actions"):
        errors.append("base_motion_primitives.json 仍包含旧动作映射")
    if head_ear_spec.get("actions"):
        errors.append("action_primitives.json 仍包含旧动作映射")

    if errors:
        raise SystemExit("空间移动原语校验失败：\n- " + "\n- ".join(errors))

    print(
        f"空间移动原语校验通过：{len(library.catalog)} 个原语，"
        "旧动作映射=0。"
    )


if __name__ == "__main__":
    main()
