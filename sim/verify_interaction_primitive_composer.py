#!/usr/bin/env python3
"""Validate arousal-constrained, target-agnostic primitive composition."""

from __future__ import annotations

from interaction_primitive_composer import InteractionPrimitiveComposer


def close(actual: float, expected: float, tolerance: float = 1e-6) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"{actual} != {expected}")


def main() -> None:
    composer = InteractionPrimitiveComposer(initial_arousal=0.0)
    low_head = composer.arousal.caps("head")
    composer.set_arousal(1.0)
    composer.arousal.update(10.0)
    high_head = composer.arousal.caps("head")
    if not (
        high_head["speed_scale"] > low_head["speed_scale"]
        and high_head["amplitude_scale"] > low_head["amplitude_scale"]
    ):
        raise AssertionError("兴奋度没有提高速度/幅度上限")

    composer = InteractionPrimitiveComposer(initial_arousal=0.0)
    sequence = {
        "tracks": {
            "base": [{
                "primitive_id": "011",
                "start_seconds": 0.0,
                "duration_seconds": 4.0,
                "parameters": {
                    "speed_scale": 3.0,
                    "amplitude_scale": 2.0,
                    "target_angle_degrees": 20.0,
                },
            }],
            "head": [{
                "primitive_id": "009",
                "start_seconds": 0.0,
                "duration_seconds": 4.0,
                "parameters": {"speed_scale": 3.0, "amplitude_degrees": 60.0},
            }],
            "ears": [{
                "primitive_id": "003",
                "start_seconds": 0.0,
                "duration_seconds": 4.0,
                "parameters": {"speed_scale": 4.0, "amplitude_degrees": 75.0},
            }],
        },
    }
    composer.play(sequence, 0.0)
    initial = composer.update(0.0)
    if {(command["phase"], command["track"]) for command in initial["commands"]} != {
        ("start", "base"), ("start", "head"), ("start", "ears")
    }:
        raise AssertionError("三条轨道没有在同一时间启动")
    commands = {command["track"]: command for command in initial["commands"]}
    close(commands["base"]["parameters"]["target_angle_degrees"], 20.0)
    close(commands["base"]["parameters"]["speed_scale"], 0.45)
    close(commands["head"]["parameters"]["speed_scale"], 0.5)
    close(commands["head"]["parameters"]["amplitude_degrees"], 8.0)
    close(commands["ears"]["parameters"]["speed_scale"], 0.6)

    composer.set_arousal(1.0)
    raised = composer.update(1.0)
    raised_head = next(command for command in raised["commands"] if command["track"] == "head")
    if raised_head["parameters"]["speed_scale"] <= 0.5:
        raise AssertionError("活动原语没有随兴奋度提高速度上限")
    if "relation" in raised_head["parameters"] or "anchor_angles_degrees" in raised_head["parameters"]:
        raise AssertionError("组合器仍在生成目标追踪参数")

    stopped = composer.update(4.1)
    if {command["track"] for command in stopped["commands"]} != {"base", "head", "ears"}:
        raise AssertionError("轨道没有按时间线停止")

    print("交互原语组合器校验通过：三轨时间组合与兴奋度上限有效，未生成目标追踪参数。")


if __name__ == "__main__":
    main()
