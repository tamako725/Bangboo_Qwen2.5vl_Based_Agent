"""Sample numbered head/ear primitives with speed, amplitude, and angle controls."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


SIM_ROOT = Path(__file__).resolve().parent
ASSET_ROOT = SIM_ROOT / "assets" / "joint_motion_primitives"


def _minimum_jerk(value: float) -> float:
    u = min(max(float(value), 0.0), 1.0)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


class ParameterizedJointPrimitiveLibrary:
    def __init__(self, asset_root: Path | str = ASSET_ROOT):
        self.asset_root = Path(asset_root)
        self.index = json.loads((self.asset_root / "index.json").read_text(encoding="utf-8"))
        self._clips: dict[tuple[str, str], dict[str, Any]] = {}

    def known_primitives(self, track: str) -> tuple[str, ...]:
        return tuple(self.index["tracks"][track]["primitives"])

    def clip(self, track: str, primitive_id: str) -> dict[str, Any]:
        key = (track, primitive_id)
        if key not in self._clips:
            record = self.index["tracks"][track]["primitives"][primitive_id]
            self._clips[key] = json.loads(
                (self.asset_root / record["file"]).read_text(encoding="utf-8")
            )
        return self._clips[key]

    def _validate(self, track: str, name: str, value: float) -> float:
        lower, upper, *_ = self.index["tracks"][track]["parameters"][name]
        value = float(value)
        if not math.isfinite(value) or value < lower or value > upper:
            raise ValueError(f"{track}.{name} 必须位于 [{lower}, {upper}]")
        return value

    @staticmethod
    def _row(clip: dict[str, Any], source_frame: float) -> np.ndarray:
        rows = np.asarray(clip["targets_radians"], dtype=np.float64)
        lower = int(math.floor(min(max(source_frame, 0.0), len(rows) - 1)))
        upper = min(lower + 1, len(rows) - 1)
        alpha = min(max(source_frame - lower, 0.0), 1.0)
        return rows[lower] + (rows[upper] - rows[lower]) * alpha

    def sample(
        self,
        track: str,
        primitive_id: str,
        elapsed_seconds: float,
        *,
        start_values_radians: dict[str, float] | None = None,
        speed_scale: float = 1.0,
        amplitude_scale: float = 1.0,
        amplitude_degrees: float | None = None,
        amplitudes_degrees: dict[str, float] | None = None,
        target_angle_degrees: float | None = None,
        target_angles_degrees: dict[str, float] | None = None,
        blend_seconds: float | None = None,
        loop: bool | None = None,
    ) -> dict[str, Any]:
        clip = self.clip(track, primitive_id)
        ranges = self.index["tracks"][track]["parameters"]
        speed_scale = self._validate(track, "speed_scale", speed_scale)
        amplitude_scale = self._validate(track, "amplitude_scale", amplitude_scale)
        blend_seconds = self._validate(
            track,
            "blend_seconds",
            ranges["blend_seconds"][2] if blend_seconds is None else blend_seconds,
        )
        if target_angle_degrees is not None and not clip.get("primary_joint"):
            raise ValueError(f"{track}/{primitive_id} 需要按关节传 target_angles_degrees")

        start_values_radians = start_values_radians or {}
        target_angles_degrees = target_angles_degrees or {}
        amplitudes_degrees = amplitudes_degrees or {}
        amplitude_values = [
            value
            for value in [amplitude_degrees, *amplitudes_degrees.values()]
            if value is not None
        ]
        amplitude_lower, amplitude_upper, *_ = ranges["amplitude_degrees"]
        if any(
            not math.isfinite(float(value))
            or float(value) < amplitude_lower
            or float(value) > amplitude_upper
            for value in amplitude_values
        ):
            raise ValueError(
                f"{track}.amplitude_degrees 必须位于 "
                f"[{amplitude_lower}, {amplitude_upper}]"
            )
        target_values = [
            value for value in [
                target_angle_degrees,
                *target_angles_degrees.values(),
            ]
            if value is not None
        ]
        if any(not math.isfinite(float(value)) for value in target_values):
            raise ValueError(f"{track} 目标角必须是有限值")
        loop = (
            clip["mode"] in {"oscillation", "hold", "neutral"}
            if loop is None
            else bool(loop)
        )
        elapsed = max(float(elapsed_seconds), 0.0)
        duration = float(clip["duration_seconds"]) / speed_scale
        source_seconds = elapsed * speed_scale
        if loop and clip["duration_seconds"] > 0:
            if clip["mode"] == "oscillation":
                ping_pong_duration = float(clip["duration_seconds"]) * 2.0
                source_seconds %= ping_pong_duration
                if source_seconds > float(clip["duration_seconds"]):
                    source_seconds = ping_pong_duration - source_seconds
            else:
                source_seconds %= float(clip["duration_seconds"])
        else:
            source_seconds = min(source_seconds, float(clip["duration_seconds"]))
        source_frame = source_seconds * float(clip["fps"])
        raw = self._row(clip, source_frame)
        rows = np.asarray(clip["targets_radians"], dtype=np.float64)
        first, last = rows[0], rows[-1]
        values: dict[str, float] = {}

        for index, joint in enumerate(clip["joints"]):
            start = float(start_values_radians.get(joint, 0.0))
            if clip["mode"] == "neutral":
                value = 0.0
            elif clip["mode"] == "hold":
                value = start
            else:
                value = start + (raw[index] - first[index]) * amplitude_scale

            scalar_target = (
                target_angle_degrees
                if joint == clip.get("primary_joint")
                else None
            )
            target = target_angles_degrees.get(joint, scalar_target)
            if target is not None:
                total = last[index] - first[index]
                progress = (
                    (raw[index] - first[index]) / total
                    if abs(total) > 1e-9
                    else source_seconds / max(float(clip["duration_seconds"]), 1e-9)
                )
                value = start + progress * (math.radians(float(target)) - start)

            if clip["mode"] == "oscillation":
                scalar_amplitude = (
                    amplitude_degrees
                    if not clip.get("primary_joint") or joint == clip.get("primary_joint")
                    else None
                )
                amplitude = amplitudes_degrees.get(joint, scalar_amplitude)
                if amplitude is not None:
                    max_delta = max(float(np.max(np.abs(rows[:, index] - first[index]))), 1e-9)
                    value = start + (raw[index] - first[index]) / max_delta * math.radians(float(amplitude))

            if clip["mode"] in {"hold", "neutral"} and joint in target_angles_degrees:
                value = math.radians(float(target_angles_degrees[joint]))

            lower, upper = (
                math.radians(float(limit))
                for limit in clip["joint_limits_degrees"][joint]
            )
            blend = _minimum_jerk(elapsed / blend_seconds) if blend_seconds > 0 else 1.0
            values[joint] = min(max(start + (value - start) * blend, lower), upper)

        return {
            "track": track,
            "primitive_id": primitive_id,
            "elapsed_seconds": elapsed,
            "duration_seconds": duration,
            "source_frame": source_frame,
            "finished": not loop and elapsed >= duration,
            "values_radians": values,
        }


if __name__ == "__main__":
    library = ParameterizedJointPrimitiveLibrary()
    print(
        f"head={len(library.known_primitives('head'))} "
        f"ears={len(library.known_primitives('ears'))}"
    )
