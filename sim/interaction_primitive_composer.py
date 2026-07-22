"""Compose numbered base/head/ear primitives on arousal-constrained timelines.

The numbered primitive supplies the continuous trajectory. Arousal caps speed
and expressive excursion, while explicit geometric parameters (for example a
fixed target angle supplied by the caller) pass through unchanged. This module
does not own, locate, or track people or other scene objects.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


SPEC_PATH = Path(__file__).with_name("interaction_primitive_composition.json")
TRACKS = ("base", "head", "ears")


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(float(value), float(lower)), float(upper))


def _smoothstep(value: float) -> float:
    u = _clamp(value, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _lerp(bounds: list[float], value: float) -> float:
    return float(bounds[0]) + (float(bounds[1]) - float(bounds[0])) * value


class ArousalEnvelope:
    """Smooth normalized arousal and expose per-track parameter ceilings."""

    def __init__(self, spec: dict[str, Any], initial: float = 0.0):
        self.spec = spec
        lower, upper = spec["range"]
        self.current = _clamp(initial, lower, upper)
        self.target = self.current

    def set_target(self, value: float) -> None:
        if not math.isfinite(float(value)):
            raise ValueError("arousal 必须是有限值")
        lower, upper = self.spec["range"]
        self.target = _clamp(value, lower, upper)

    def update(self, dt_seconds: float) -> float:
        dt = max(float(dt_seconds), 0.0)
        seconds = (
            float(self.spec["rise_seconds"])
            if self.target > self.current
            else float(self.spec["fall_seconds"])
        )
        alpha = 1.0 - math.exp(-dt / max(seconds, 1e-9)) if dt > 0.0 else 0.0
        self.current += alpha * (self.target - self.current)
        return self.current

    def caps(self, track: str) -> dict[str, float]:
        if track not in TRACKS:
            raise KeyError(f"未知轨道: {track}")
        u = _smoothstep(self.current)
        return {
            name.removesuffix("_cap"): _lerp(bounds, u)
            for name, bounds in self.spec["tracks"][track].items()
        }

    def constrain(self, track: str, requested: dict[str, Any] | None = None) -> dict[str, float]:
        requested = requested or {}
        caps = self.caps(track)
        result: dict[str, float] = {}
        for name, cap in caps.items():
            value = float(requested.get(name, 1.0 if name.endswith("scale") else cap))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{track}.{name} 必须是有限非负数")
            result[name] = min(value, cap)
        return result


class InteractionPrimitiveComposer:
    """Evaluate non-overlapping cues on three independently timed tracks."""

    def __init__(self, spec_path: Path | str = SPEC_PATH, initial_arousal: float = 0.0):
        self.spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        self.arousal = ArousalEnvelope(self.spec["arousal"], initial_arousal)
        self.sequence: dict[str, Any] | None = None
        self.started_at = 0.0
        self.last_time: float | None = None
        self.active: dict[str, int] = {}

    def set_arousal(self, value: float) -> None:
        self.arousal.set_target(value)

    @staticmethod
    def _validate_sequence(sequence: dict[str, Any]) -> None:
        tracks = sequence.get("tracks", {})
        for track in TRACKS:
            previous_end = -math.inf
            for cue in sorted(tracks.get(track, []), key=lambda item: item["start_seconds"]):
                primitive_id = str(cue.get("primitive_id", ""))
                start = float(cue.get("start_seconds", 0.0))
                duration = float(cue.get("duration_seconds", 0.0))
                if len(primitive_id) != 3 or not primitive_id.isdigit():
                    raise ValueError(f"{track} primitive_id 必须是三位数字")
                if start < 0.0 or duration <= 0.0:
                    raise ValueError(f"{track} 时间必须满足 start>=0 且 duration>0")
                if start < previous_end - 1e-9:
                    raise ValueError(f"{track} 同轨道 cue 不得重叠")
                previous_end = start + duration

    def play(self, sequence: dict[str, Any], now_seconds: float = 0.0) -> None:
        self._validate_sequence(sequence)
        self.sequence = sequence
        self.started_at = float(now_seconds)
        self.last_time = float(now_seconds)
        self.active.clear()

    def stop(self) -> list[dict[str, Any]]:
        commands = [{"phase": "stop", "track": track} for track in tuple(self.active)]
        self.sequence = None
        self.active.clear()
        return commands

    def update(self, now_seconds: float) -> dict[str, Any]:
        now = float(now_seconds)
        dt = 0.0 if self.last_time is None else max(now - self.last_time, 0.0)
        self.last_time = now
        arousal = self.arousal.update(dt)
        if self.sequence is None:
            return {"elapsed_seconds": 0.0, "arousal": arousal, "commands": []}

        elapsed = max(now - self.started_at, 0.0)
        commands: list[dict[str, Any]] = []
        tracks = self.sequence.get("tracks", {})
        for track in TRACKS:
            cues = tracks.get(track, [])
            active_index = next((
                index for index, cue in enumerate(cues)
                if float(cue["start_seconds"]) <= elapsed
                < float(cue["start_seconds"]) + float(cue["duration_seconds"])
            ), None)
            previous = self.active.get(track)
            if active_index is None:
                if previous is not None:
                    commands.append({"phase": "stop", "track": track})
                    self.active.pop(track, None)
                continue

            cue = cues[active_index]
            parameters = dict(cue.get("parameters", {}))
            requested_envelope = {
                key: parameters[key]
                for key in ("speed_scale", "amplitude_scale", "amplitude_degrees")
                if key in parameters
            }
            parameters.update(self.arousal.constrain(track, requested_envelope))
            if "amplitudes_degrees" in parameters and "amplitude_degrees" in parameters:
                cap = float(parameters["amplitude_degrees"])
                parameters["amplitudes_degrees"] = {
                    joint: min(max(float(value), 0.0), cap)
                    for joint, value in parameters["amplitudes_degrees"].items()
                }
            phase = "start" if previous != active_index else "update"
            if previous is not None and previous != active_index:
                commands.append({"phase": "stop", "track": track})
            self.active[track] = active_index
            commands.append({
                "phase": phase,
                "track": track,
                "primitive_id": str(cue["primitive_id"]),
                "cue_index": active_index,
                "parameters": parameters,
            })

        return {"elapsed_seconds": elapsed, "arousal": arousal, "commands": commands}


if __name__ == "__main__":
    composer = InteractionPrimitiveComposer(initial_arousal=0.5)
    print(json.dumps({
        "arousal_caps": {track: composer.arousal.caps(track) for track in TRACKS}
    }, ensure_ascii=False, indent=2))
