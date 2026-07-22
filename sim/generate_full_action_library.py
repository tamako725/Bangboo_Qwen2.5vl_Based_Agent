#!/usr/bin/env python3
"""Index-addressable exhaustive generator for natural-duration actions.

Each track is a gap-free serial sequence of numbered primitives. Every segment
keeps the natural duration stored in its source asset, repetitions are allowed,
and each track independently totals between 5 and 6 seconds. The four track
totals may differ; the action container lasts until its longest track ends.

The complete Cartesian product is too large to materialize. This script
therefore supports exact counting and direct generation of any global-index
shard without enumerating preceding actions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
ACTION_PRIMITIVES_PATH = ROOT / "action_primitives.json"
BASE_PRIMITIVES_PATH = ROOT / "base_motion_primitives.json"
EXPRESSION_PRIMITIVES_PATH = ROOT / "expression_primitives.json"
JOINT_PRIMITIVES_INDEX_PATH = ROOT / "assets" / "joint_motion_primitives" / "index.json"
EXPRESSION_ASSET_ROOT = ROOT / "assets" / "expression_primitives"
TRACK_ORDER = ("base", "head", "ears", "expression")
MIN_TRACK_SECONDS = Fraction(5)
MAX_TRACK_SECONDS = Fraction(6)
JOINT_DURATION_QUANTUM = Decimal("0.000001")


def _fraction(value: Any) -> Fraction:
    return Fraction(Decimal(str(value)))


def _seconds_number(value: Fraction) -> int | float:
    if value.denominator == 1:
        return value.numerator
    return float(round(value.numerator / value.denominator, 9))


@dataclass(frozen=True)
class PrimitiveDuration:
    primitive_id: str
    duration: Fraction
    ticks: int


@dataclass(frozen=True)
class TrackSpace:
    name: str
    ticks_per_second: int
    primitives: tuple[PrimitiveDuration, ...]

    @property
    def min_ticks(self) -> int:
        return int(MIN_TRACK_SECONDS * self.ticks_per_second)

    @property
    def max_ticks(self) -> int:
        return int(MAX_TRACK_SECONDS * self.ticks_per_second)

    @property
    def primitive_ids(self) -> tuple[str, ...]:
        return tuple(item.primitive_id for item in self.primitives)

    @property
    def durations(self) -> dict[str, Fraction]:
        return {item.primitive_id: item.duration for item in self.primitives}

    @lru_cache(maxsize=None)
    def count_from(self, elapsed_ticks: int) -> int:
        """Count all valid ordered continuations from one exact elapsed time."""
        elapsed = int(elapsed_ticks)
        result = int(self.min_ticks <= elapsed <= self.max_ticks)
        for primitive in self.primitives:
            next_elapsed = elapsed + primitive.ticks
            if next_elapsed <= self.max_ticks:
                result += self.count_from(next_elapsed)
        return result

    @property
    def sequence_count(self) -> int:
        return self.count_from(0)

    def unrank(self, variant_index: int) -> tuple[list[dict[str, Any]], Fraction]:
        """Decode one natural-duration sequence without enumerating predecessors."""
        index = int(variant_index)
        if index < 0 or index >= self.sequence_count:
            raise IndexError(f"{self.name} 轨道序号超出范围")

        elapsed_ticks = 0
        segments: list[dict[str, Any]] = []
        while True:
            if elapsed_ticks >= self.min_ticks:
                if index == 0:
                    break
                index -= 1

            selected: PrimitiveDuration | None = None
            for primitive in self.primitives:
                next_elapsed = elapsed_ticks + primitive.ticks
                if next_elapsed > self.max_ticks:
                    continue
                branch_count = self.count_from(next_elapsed)
                if index < branch_count:
                    selected = primitive
                    break
                index -= branch_count
            if selected is None:
                raise AssertionError(f"{self.name} 轨道解码失败")

            start = Fraction(elapsed_ticks, self.ticks_per_second)
            segments.append({
                "primitive_id": selected.primitive_id,
                "start_seconds": _seconds_number(start),
                "duration_seconds": _seconds_number(selected.duration),
            })
            elapsed_ticks += selected.ticks

        duration = Fraction(elapsed_ticks, self.ticks_per_second)
        return segments, duration


def _build_track(name: str, durations: Iterable[tuple[str, Fraction]]) -> TrackSpace:
    values = tuple(durations)
    ids = tuple(primitive_id for primitive_id, _ in values)
    expected = tuple(f"{index:03d}" for index in range(1, len(ids) + 1))
    if ids != expected:
        raise ValueError(f"{name} 原语必须是从001开始的连续三位数字编号")
    if any(duration <= 0 for _, duration in values):
        raise ValueError(f"{name} 原语自然时长必须为正数")

    ticks_per_second = math.lcm(*(duration.denominator for _, duration in values))
    primitives = tuple(
        PrimitiveDuration(
            primitive_id=primitive_id,
            duration=duration,
            ticks=int(duration * ticks_per_second),
        )
        for primitive_id, duration in values
    )
    return TrackSpace(name, ticks_per_second, primitives)


@dataclass(frozen=True)
class ExhaustiveSpace:
    tracks: dict[str, TrackSpace]

    @property
    def primitive_counts(self) -> dict[str, int]:
        return {track: len(space.primitives) for track, space in self.tracks.items()}

    @property
    def track_sequence_counts(self) -> dict[str, int]:
        return {track: space.sequence_count for track, space in self.tracks.items()}

    @property
    def total_count(self) -> int:
        return math.prod(self.track_sequence_counts.values())

    def action(self, global_index: int) -> tuple[str, dict[str, Any]]:
        index = int(global_index)
        if index < 0 or index >= self.total_count:
            raise IndexError(f"全局序号必须位于 [0, {self.total_count - 1}]")

        track_indices: dict[str, int] = {}
        remainder = index
        for track in reversed(TRACK_ORDER):
            radix = self.tracks[track].sequence_count
            track_indices[track] = remainder % radix
            remainder //= radix
        if remainder:
            raise AssertionError("动作笛卡尔积解码溢出")

        decoded = {
            track: self.tracks[track].unrank(track_indices[track])
            for track in TRACK_ORDER
        }
        tracks = {track: value[0] for track, value in decoded.items()}
        track_durations = {track: value[1] for track, value in decoded.items()}
        action_duration = max(track_durations.values())
        action_id = str(index + 1).zfill(len(str(self.total_count)))
        return action_id, {
            "duration_seconds": _seconds_number(action_duration),
            "track_duration_seconds": {
                track: _seconds_number(duration)
                for track, duration in track_durations.items()
            },
            "tracks": tracks,
        }

    def shard(self, start_index: int, count: int) -> dict[str, Any]:
        start = int(start_index)
        count = int(count)
        if start < 0 or count <= 0 or start + count > self.total_count:
            raise ValueError(
                f"分片必须满足 start>=0、count>0、start+count<={self.total_count}"
            )
        return {
            "schema_version": 2,
            "total_action_count": self.total_count,
            "range": [start, start + count],
            "track_duration_seconds": [
                _seconds_number(MIN_TRACK_SECONDS),
                _seconds_number(MAX_TRACK_SECONDS),
            ],
            "primitive_counts": self.primitive_counts,
            "track_sequence_counts": self.track_sequence_counts,
            "actions": dict(
                self.action(index) for index in range(start, start + count)
            ),
        }


def load_space() -> ExhaustiveSpace:
    action_spec = json.loads(ACTION_PRIMITIVES_PATH.read_text(encoding="utf-8"))
    base_spec = json.loads(BASE_PRIMITIVES_PATH.read_text(encoding="utf-8"))
    joint_index = json.loads(JOINT_PRIMITIVES_INDEX_PATH.read_text(encoding="utf-8"))
    expression_spec = json.loads(EXPRESSION_PRIMITIVES_PATH.read_text(encoding="utf-8"))

    base_durations = tuple(
        (primitive_id, _fraction(primitive["duration_seconds"]))
        for primitive_id, primitive in base_spec["primitive_catalog"].items()
    )

    joint_durations: dict[str, tuple[tuple[str, Fraction], ...]] = {}
    for track in ("head", "ears"):
        declared_ids = tuple(action_spec["tracks"][track]["primitive_ids"])
        indexed = joint_index["tracks"][track]["primitives"]
        if declared_ids != tuple(indexed):
            raise ValueError(f"{track} 清单与关节轨迹索引不一致")
        joint_durations[track] = tuple(
            (
                primitive_id,
                Fraction(
                    Decimal(str(primitive["duration_seconds"])).quantize(
                        JOINT_DURATION_QUANTUM,
                        rounding=ROUND_HALF_UP,
                    )
                ),
            )
            for primitive_id, primitive in indexed.items()
        )

    expression_durations = []
    for primitive_id in expression_spec["primitive_catalog"]:
        asset_path = EXPRESSION_ASSET_ROOT / f"{primitive_id}.json"
        asset = json.loads(asset_path.read_text(encoding="utf-8"))
        duration = (_fraction(asset["op"]) - _fraction(asset["ip"])) / _fraction(asset["fr"])
        expression_durations.append((primitive_id, duration))

    return ExhaustiveSpace({
        "base": _build_track("base", base_durations),
        "head": _build_track("head", joint_durations["head"]),
        "ears": _build_track("ears", joint_durations["ears"]),
        "expression": _build_track("expression", expression_durations),
    })


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        Path(temporary_name).replace(path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def count_payload(space: ExhaustiveSpace) -> dict[str, Any]:
    return {
        "total_action_count": space.total_count,
        "track_sequence_counts": space.track_sequence_counts,
        "track_duration_seconds": [
            _seconds_number(MIN_TRACK_SECONDS),
            _seconds_number(MAX_TRACK_SECONDS),
        ],
        "primitive_counts": space.primitive_counts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按原语自然时长穷举四轨动作；每轨独立限制在5至6秒"
    )
    parser.add_argument("--count-only", action="store_true", help="只输出精确数量")
    parser.add_argument("--start-index", type=int, default=0, help="分片起始全局序号，零基")
    parser.add_argument("--count", type=int, help="要生成的连续动作数量；无默认值")
    parser.add_argument("--output", type=Path, help="分片JSON输出路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    space = load_space()
    if args.count_only:
        print(json.dumps(count_payload(space), ensure_ascii=False, indent=2))
        return
    if args.count is None or args.output is None:
        raise SystemExit("生成分片时必须同时提供 --count 和 --output；脚本不设默认数量")
    payload = space.shard(args.start_index, args.count)
    write_json_atomic(args.output, payload)
    print(
        f"动作分片已生成：{args.output.resolve()}，"
        f"范围=[{args.start_index}, {args.start_index + args.count})"
    )


if __name__ == "__main__":
    main()
