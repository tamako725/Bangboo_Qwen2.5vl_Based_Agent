"""Holonomic base-motion primitives for a swerve-drive robot.

The library is actuator-agnostic.  It emits a body-frame planar twist
``(vx, vy, wz)`` plus the expected SE(2) pose delta.  An operator only needs to
adapt these three values to its own velocity-command API.

Coordinate convention:

* +X: robot forward
* +Y: robot left
* +yaw / +wz: counter-clockwise (left turn)

Every moving primitive follows a quintic minimum-jerk position profile, so its
velocity and acceleration are zero at both ends.  Requested durations are
checked against the conservative speed/acceleration limits in
``base_motion_primitives.json`` before a command is returned.
"""

from __future__ import annotations

import json
import math
import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


SPEC_PATH = Path(__file__).with_name("base_motion_primitives.json")
MIN_JERK_PEAK_VELOCITY = 1.875
MIN_JERK_PEAK_ACCELERATION = 5.773502691896258


@dataclass(frozen=True)
class Pose2D:
    """Pose delta expressed in the primitive's start frame."""

    x_m: float = 0.0
    y_m: float = 0.0
    yaw_rad: float = 0.0


@dataclass(frozen=True)
class Twist2D:
    """Velocity command expressed in the robot's current body frame."""

    vx_mps: float = 0.0
    vy_mps: float = 0.0
    wz_radps: float = 0.0


@dataclass(frozen=True)
class MotionSample:
    primitive_id: str
    elapsed_seconds: float
    duration_seconds: float
    progress: float
    finished: bool
    pose: Pose2D
    twist: Twist2D

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pose"] = asdict(self.pose)
        payload["twist"] = asdict(self.twist)
        return payload


def _minimum_jerk(u: float) -> tuple[float, float]:
    """Return position scale s(u) and ds/du for u in [0, 1]."""
    u = min(max(float(u), 0.0), 1.0)
    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    ds_du = 30.0 * u * u * (1.0 - u) * (1.0 - u)
    return s, ds_du


def _body_twist(vx_start: float, vy_start: float, yaw: float, wz: float) -> Twist2D:
    """Rotate a start-frame translational velocity into the current body frame."""
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    return Twist2D(
        vx_mps=cosine * vx_start + sine * vy_start,
        vy_mps=-sine * vx_start + cosine * vy_start,
        wz_radps=wz,
    )


class BaseMotionPrimitiveLibrary:
    """Samples reusable SE(2) primitives as body-frame velocity commands."""

    def __init__(self, spec_path: Path | str = SPEC_PATH):
        self.spec_path = Path(spec_path)
        self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.catalog: dict[str, dict[str, Any]] = self.spec["primitive_catalog"]
        self.limits: dict[str, float] = self.spec["limits"]

    def known_primitives(self) -> tuple[str, ...]:
        return tuple(self.catalog)

    @staticmethod
    def _nominal_distance(primitive: dict[str, Any]) -> float:
        kind = primitive["kind"]
        if kind == "relative_pose":
            return math.hypot(float(primitive["delta"][0]), float(primitive["delta"][1]))
        if kind in {"arc", "orbit"}:
            return abs(float(primitive["radius_m"]) * math.radians(float(primitive["angle_degrees"])))
        if kind == "waypoints":
            points = [[0.0, 0.0], *[point[:2] for point in primitive["waypoints"]]]
            return sum(
                math.hypot(end[0] - start[0], end[1] - start[1])
                for start, end in zip(points, points[1:])
            )
        return 0.0

    @staticmethod
    def _nominal_angle_degrees(primitive: dict[str, Any]) -> float:
        kind = primitive["kind"]
        if kind == "relative_pose":
            return float(primitive["delta"][2])
        if kind in {"arc", "orbit"}:
            return float(primitive["angle_degrees"])
        if kind == "waypoints":
            return float(primitive["waypoints"][-1][2])
        return 0.0

    def parameterized_primitive(
        self,
        primitive_id: str,
        *,
        scale: float = 1.0,
        amplitude_scale: float | None = None,
        translation_scale: float | None = None,
        rotation_scale: float | None = None,
        target_distance_m: float | None = None,
        target_displacement_m: tuple[float, float] | list[float] | None = None,
        target_angle_degrees: float | None = None,
    ) -> dict[str, Any]:
        source = self.catalog[primitive_id]
        primitive = copy.deepcopy(source)
        global_scale = float(scale if amplitude_scale is None else amplitude_scale)
        translation = float(global_scale if translation_scale is None else translation_scale)
        rotation = float(global_scale if rotation_scale is None else rotation_scale)
        if not all(math.isfinite(value) for value in (translation, rotation)) or translation < 0.0:
            raise ValueError("底盘缩放必须是有限值，平移缩放不得为负")

        if target_distance_m is not None and target_displacement_m is not None:
            raise ValueError("target_distance_m 与 target_displacement_m 不能同时设置")

        if target_angle_degrees is not None:
            nominal_angle = self._nominal_angle_degrees(source)
            target_angle = float(target_angle_degrees)
            if not math.isfinite(target_angle):
                raise ValueError("target_angle_degrees 必须是有限值")
            if abs(nominal_angle) < 1e-9:
                raise ValueError(f"{primitive_id} 没有旋转分量")
            rotation = target_angle / nominal_angle

        def apply_scales() -> None:
            kind = primitive["kind"]
            if kind == "relative_pose":
                primitive["delta"] = [
                    float(source["delta"][0]) * translation,
                    float(source["delta"][1]) * translation,
                    float(source["delta"][2]) * rotation,
                ]
            elif kind in {"arc", "orbit"}:
                primitive["radius_m"] = float(source["radius_m"]) * translation
                primitive["angle_degrees"] = float(source["angle_degrees"]) * rotation
            elif kind == "waypoints":
                primitive["waypoints"] = [
                    [float(x) * translation, float(y) * translation, float(yaw) * rotation]
                    for x, y, yaw in source["waypoints"]
                ]

        apply_scales()
        if target_distance_m is not None:
            target_distance = float(target_distance_m)
            current_distance = self._nominal_distance(primitive)
            if not math.isfinite(target_distance) or target_distance < 0.0:
                raise ValueError("target_distance_m 必须是有限非负数")
            if current_distance < 1e-9:
                raise ValueError(f"{primitive_id} 没有平移分量")
            translation *= target_distance / current_distance
            apply_scales()
        if target_displacement_m is not None:
            if primitive["kind"] != "relative_pose":
                raise ValueError(f"{primitive_id} 不支持二维目标位移")
            if len(target_displacement_m) != 2:
                raise ValueError("target_displacement_m 必须是 [前, 左]")
            target_x, target_y = (float(value) for value in target_displacement_m)
            if not all(math.isfinite(value) for value in (target_x, target_y)):
                raise ValueError("target_displacement_m 必须是有限值")
            primitive["delta"][0] = target_x
            primitive["delta"][1] = target_y
        return primitive

    def _scaled_waypoints(self, primitive: dict[str, Any], scale: float) -> list[Pose2D]:
        return [
            Pose2D(float(x) * scale, float(y) * scale, math.radians(float(yaw_deg)) * scale)
            for x, y, yaw_deg in primitive["waypoints"]
        ]

    def _legs(self, primitive: dict[str, Any], scale: float) -> list[tuple[float, float, float, float]]:
        """Return (distance, |dyaw|, duration_fraction, signed_yaw) per jerk leg."""
        kind = primitive["kind"]
        if kind in {"hold", "stop"}:
            return []
        if kind == "relative_pose":
            dx, dy, yaw_deg = primitive["delta"]
            distance = math.hypot(float(dx) * scale, float(dy) * scale)
            dyaw = math.radians(float(yaw_deg)) * scale
            return [(distance, abs(dyaw), 1.0, dyaw)]
        if kind in {"arc", "orbit"}:
            angle = math.radians(float(primitive["angle_degrees"])) * scale
            distance = abs(float(primitive["radius_m"]) * angle)
            return [(distance, abs(angle), 1.0, angle)]
        if kind == "waypoints":
            points = [Pose2D(), *self._scaled_waypoints(primitive, scale)]
            weights = [float(value) for value in primitive.get("weights", [1.0] * (len(points) - 1))]
            if len(weights) != len(points) - 1 or any(weight <= 0.0 for weight in weights):
                raise ValueError("waypoints 的 weights 数量必须匹配且全部大于零")
            total_weight = sum(weights)
            legs = []
            for start, end, weight in zip(points, points[1:], weights):
                distance = math.hypot(end.x_m - start.x_m, end.y_m - start.y_m)
                dyaw = end.yaw_rad - start.yaw_rad
                legs.append((distance, abs(dyaw), weight / total_weight, dyaw))
            return legs
        raise ValueError(f"未知空间原语类型: {kind}")

    def required_duration(self, primitive_id: str, scale: float = 1.0, **parameters: Any) -> float:
        primitive = self.parameterized_primitive(primitive_id, scale=scale, **parameters)
        limits = self.limits
        required_total = 0.0
        for distance, angle, fraction, _ in self._legs(primitive, 1.0):
            leg_required = max(
                MIN_JERK_PEAK_VELOCITY * distance / limits["max_linear_speed_mps"],
                math.sqrt(
                    MIN_JERK_PEAK_ACCELERATION
                    * distance
                    / limits["max_linear_acceleration_mps2"]
                ),
                MIN_JERK_PEAK_VELOCITY * angle / limits["max_angular_speed_radps"],
                math.sqrt(
                    MIN_JERK_PEAK_ACCELERATION
                    * angle
                    / limits["max_angular_acceleration_radps2"]
                ),
            )
            required_total = max(required_total, leg_required / fraction)
        return required_total

    def _validate_request(
        self, primitive_id: str, duration: float, scale: float, **parameters: Any
    ) -> None:
        if primitive_id not in self.catalog:
            raise KeyError(f"未知空间移动原语: {primitive_id}")
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("原语时长必须是有限正数")
        required = self.required_duration(primitive_id, scale, **parameters)
        if duration + 1e-9 < required:
            raise ValueError(
                f"{primitive_id} 在 scale={scale:g} 时至少需要 {required:.3f}s，"
                f"当前只给了 {duration:.3f}s，会超过底盘速度或加速度上限"
            )

    def _sample_relative_pose(
        self, primitive: dict[str, Any], elapsed: float, duration: float, scale: float
    ) -> tuple[Pose2D, Twist2D]:
        dx, dy, yaw_deg = (float(value) for value in primitive["delta"])
        dx *= scale
        dy *= scale
        dyaw = math.radians(yaw_deg) * scale
        s, ds_du = _minimum_jerk(elapsed / duration)
        ds_dt = ds_du / duration
        pose = Pose2D(dx * s, dy * s, dyaw * s)
        twist = _body_twist(dx * ds_dt, dy * ds_dt, pose.yaw_rad, dyaw * ds_dt)
        return pose, twist

    def _sample_arc(
        self, primitive: dict[str, Any], elapsed: float, duration: float, scale: float
    ) -> tuple[Pose2D, Twist2D]:
        radius = float(primitive["radius_m"])
        total_angle = math.radians(float(primitive["angle_degrees"])) * scale
        s, ds_du = _minimum_jerk(elapsed / duration)
        angle = total_angle * s
        angle_rate = total_angle * ds_du / duration
        if abs(total_angle) < 1e-12:
            return Pose2D(), Twist2D()
        signed_radius = math.copysign(radius, total_angle)
        pose = Pose2D(
            signed_radius * math.sin(angle),
            signed_radius * (1.0 - math.cos(angle)),
            angle,
        )
        return pose, Twist2D(signed_radius * angle_rate, 0.0, angle_rate)

    def _sample_orbit(
        self, primitive: dict[str, Any], elapsed: float, duration: float, scale: float
    ) -> tuple[Pose2D, Twist2D]:
        radius = float(primitive["radius_m"])
        total_orbit_angle = math.radians(float(primitive["angle_degrees"])) * scale
        s, ds_du = _minimum_jerk(elapsed / duration)
        orbit_angle = total_orbit_angle * s
        orbit_rate = total_orbit_angle * ds_du / duration
        # The target starts radius metres straight ahead.  Positive orbit angle
        # moves the robot to its left while yawing right to keep facing it.
        pose = Pose2D(
            radius * (1.0 - math.cos(orbit_angle)),
            radius * math.sin(orbit_angle),
            -orbit_angle,
        )
        return pose, Twist2D(0.0, radius * orbit_rate, -orbit_rate)

    def _sample_waypoints(
        self, primitive: dict[str, Any], elapsed: float, duration: float, scale: float
    ) -> tuple[Pose2D, Twist2D]:
        points = [Pose2D(), *self._scaled_waypoints(primitive, scale)]
        weights = [float(value) for value in primitive.get("weights", [1.0] * (len(points) - 1))]
        total_weight = sum(weights)
        boundaries = [0.0]
        for weight in weights:
            boundaries.append(boundaries[-1] + duration * weight / total_weight)

        leg_index = len(weights) - 1
        for candidate in range(len(weights)):
            if elapsed <= boundaries[candidate + 1]:
                leg_index = candidate
                break
        leg_start = boundaries[leg_index]
        leg_duration = boundaries[leg_index + 1] - leg_start
        start = points[leg_index]
        end = points[leg_index + 1]
        s, ds_du = _minimum_jerk((elapsed - leg_start) / leg_duration)
        ds_dt = ds_du / leg_duration
        dx = end.x_m - start.x_m
        dy = end.y_m - start.y_m
        dyaw = end.yaw_rad - start.yaw_rad
        pose = Pose2D(
            start.x_m + dx * s,
            start.y_m + dy * s,
            start.yaw_rad + dyaw * s,
        )
        twist = _body_twist(dx * ds_dt, dy * ds_dt, pose.yaw_rad, dyaw * ds_dt)
        return pose, twist

    def sample(
        self,
        primitive_id: str,
        elapsed_seconds: float,
        *,
        duration_seconds: float | None = None,
        scale: float = 1.0,
        speed_scale: float = 1.0,
        amplitude_scale: float | None = None,
        translation_scale: float | None = None,
        rotation_scale: float | None = None,
        target_distance_m: float | None = None,
        target_displacement_m: tuple[float, float] | list[float] | None = None,
        target_angle_degrees: float | None = None,
    ) -> MotionSample:
        source = self.catalog[primitive_id]
        if not math.isfinite(speed_scale) or speed_scale <= 0.0:
            raise ValueError("speed_scale 必须是有限正数")
        parameters = {
            "amplitude_scale": amplitude_scale,
            "translation_scale": translation_scale,
            "rotation_scale": rotation_scale,
            "target_distance_m": target_distance_m,
            "target_displacement_m": target_displacement_m,
            "target_angle_degrees": target_angle_degrees,
        }
        parameters = {key: value for key, value in parameters.items() if value is not None}
        primitive = self.parameterized_primitive(primitive_id, scale=scale, **parameters)
        duration = (
            float(source["duration_seconds"]) / speed_scale
            if duration_seconds is None
            else float(duration_seconds)
        )
        scale = float(scale)
        self._validate_request(primitive_id, duration, scale, **parameters)
        elapsed = min(max(float(elapsed_seconds), 0.0), duration)
        finished = float(elapsed_seconds) >= duration
        kind = primitive["kind"]

        if kind in {"hold", "stop"}:
            pose, twist = Pose2D(), Twist2D()
        elif kind == "relative_pose":
            pose, twist = self._sample_relative_pose(primitive, elapsed, duration, 1.0)
        elif kind == "arc":
            pose, twist = self._sample_arc(primitive, elapsed, duration, 1.0)
        elif kind == "orbit":
            pose, twist = self._sample_orbit(primitive, elapsed, duration, 1.0)
        elif kind == "waypoints":
            pose, twist = self._sample_waypoints(primitive, elapsed, duration, 1.0)
        else:
            raise ValueError(f"未知空间原语类型: {kind}")

        if finished:
            twist = Twist2D()
        return MotionSample(
            primitive_id=primitive_id,
            elapsed_seconds=elapsed,
            duration_seconds=duration,
            progress=elapsed / duration,
            finished=finished,
            pose=pose,
            twist=twist,
        )

    def final_pose(
        self,
        primitive_id: str,
        *,
        duration_seconds: float | None = None,
        scale: float = 1.0,
        **parameters: Any,
    ) -> Pose2D:
        primitive = self.catalog[primitive_id]
        duration = float(primitive["duration_seconds"] if duration_seconds is None else duration_seconds)
        return self.sample(
            primitive_id,
            duration,
            duration_seconds=duration,
            scale=scale,
            **parameters,
        ).pose


if __name__ == "__main__":
    library = BaseMotionPrimitiveLibrary()
    print(f"空间移动原语: {len(library.known_primitives())} 个")
    for primitive_id in library.known_primitives():
        primitive = library.catalog[primitive_id]
        duration = float(primitive["duration_seconds"])
        required = library.required_duration(primitive_id)
        final = library.final_pose(primitive_id)
        print(
            f"{primitive_id:<4} 时长={duration:4.2f}s 最低安全时长={required:4.2f}s "
            f"终点=({final.x_m:+.3f}, {final.y_m:+.3f}, {math.degrees(final.yaw_rad):+.1f}°)"
        )
