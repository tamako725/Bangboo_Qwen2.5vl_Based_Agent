#!/usr/bin/env python3
"""Validate natural durations, exact counts, and random-access decoding."""

from __future__ import annotations

import random
from fractions import Fraction

from generate_full_action_library import (
    MAX_TRACK_SECONDS,
    MIN_TRACK_SECONDS,
    TRACK_ORDER,
    load_space,
)


EXPECTED_TRACK_COUNTS = {
    "base": 1_129_619,
    "head": 216_713,
    "ears": 22,
    "expression": 1_574_154_587_268,
}
EXPECTED_TOTAL = 8_477_875_076_441_308_834_515_912


def _fraction(value: int | float) -> Fraction:
    return Fraction(str(value))


def main() -> None:
    space = load_space()
    if space.track_sequence_counts != EXPECTED_TRACK_COUNTS:
        raise AssertionError(f"单轨序列数量错误: {space.track_sequence_counts}")
    if space.total_count != EXPECTED_TOTAL:
        raise AssertionError(f"全集数量错误: {space.total_count}")

    sample_indices = {0, space.total_count - 1}
    rng = random.Random(20260721)
    sample_indices.update(rng.randrange(space.total_count) for _ in range(100))

    for global_index in sample_indices:
        action_id, action = space.action(global_index)
        if not action_id.isdigit() or len(action_id) != len(str(space.total_count)):
            raise AssertionError("动作编号不是固定宽度纯数字")
        if tuple(action["tracks"]) != TRACK_ORDER:
            raise AssertionError("动作轨道集合或顺序错误")

        measured_durations: dict[str, Fraction] = {}
        for track, segments in action["tracks"].items():
            cursor = Fraction(0)
            natural_durations = space.tracks[track].durations
            for segment in segments:
                if _fraction(segment["start_seconds"]) != cursor:
                    raise AssertionError(f"{track} 轨道不连续")
                primitive_id = segment["primitive_id"]
                if primitive_id not in natural_durations:
                    raise AssertionError(f"{track} 出现未知原语")
                duration = _fraction(segment["duration_seconds"])
                if duration != natural_durations[primitive_id]:
                    raise AssertionError(f"{track}/{primitive_id} 未使用自然时长")
                cursor += duration

            if not MIN_TRACK_SECONDS <= cursor <= MAX_TRACK_SECONDS:
                raise AssertionError(f"{track} 总长不在5至6秒")
            if _fraction(action["track_duration_seconds"][track]) != cursor:
                raise AssertionError(f"{track} 声明总长与片段之和不一致")
            measured_durations[track] = cursor

        if _fraction(action["duration_seconds"]) != max(measured_durations.values()):
            raise AssertionError("动作容器时长不是四轨最大值")

    # For each track, at least one primitive can repeat by itself until its
    # natural accumulated duration reaches the valid 5--6 second window.
    for track, track_space in space.tracks.items():
        repetition_exists = any(
            MIN_TRACK_SECONDS <= primitive.duration * repetitions <= MAX_TRACK_SECONDS
            for primitive in track_space.primitives
            for repetitions in range(2, 32)
        )
        if not repetition_exists:
            raise AssertionError(f"{track} 没有包含重复原语的有效序列")

    if space.primitive_counts != {"base": 20, "head": 14, "ears": 5, "expression": 25}:
        raise AssertionError("四轨原语数量错误")

    print(
        "全动作生成器校验通过："
        f"{space.total_count} 条，每轨自然时长5–6秒、轨内串行、允许重复、四轨可不等长。"
    )


if __name__ == "__main__":
    main()
