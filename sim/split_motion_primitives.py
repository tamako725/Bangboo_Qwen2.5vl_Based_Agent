#!/usr/bin/env python3
"""Split every authored BVH action into independent head and ear primitives.

The curated semantic ranges live in ``sim/action_primitives.json``.  Input BVHs
that were delivered as entry/loop/exit files are first reassembled into one
global timeline; the duplicated boundary frame of every later file is removed.

Two isolated tracks are emitted for every action:

* ``head`` keeps the root/head channels and freezes every ear channel at rest.
* ``ears`` keeps both ears (including their upper elastic bones) and freezes the
  root/head channels at rest.  Left/right asymmetry is deliberately preserved.

This makes an ear primitive reusable without inheriting the source head pose,
and vice versa.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
MOTION_DIR = REPO_ROOT / "sim" / "assets" / "motion"
SPEC_PATH = REPO_ROOT / "sim" / "action_primitives.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "sim" / "assets" / "motion_primitives"
REFERENCE_BVH = (
    MOTION_DIR
    / "M4-U0-I0-E1 常态待机循环"
    / "邦布M4-U0-I0-E1待机渐入状态0~5帧.bvh"
)


@dataclass(frozen=True)
class BvhData:
    hierarchy: tuple[str, ...]
    frames: np.ndarray
    frame_time: float
    channel_ranges: dict[str, tuple[int, int]]


def _range_start(path: Path) -> int:
    match = re.search(r"(\d+)\s*[~～]\s*(\d+)", path.name)
    return int(match.group(1)) if match else 0


def _read_bvh(path: Path) -> BvhData:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        frames_line = next(i for i, line in enumerate(lines) if line.strip().startswith("Frames:"))
        time_line = next(
            i for i, line in enumerate(lines[frames_line + 1 :], frames_line + 1)
            if line.strip().startswith("Frame Time:")
        )
    except StopIteration as exc:
        raise ValueError(f"{path}: 缺少 BVH MOTION 头") from exc

    declared_frames = int(lines[frames_line].split(":", 1)[1].strip())
    frame_time = float(lines[time_line].split(":", 1)[1].strip())
    hierarchy = tuple(lines[:frames_line])

    channel_ranges: dict[str, tuple[int, int]] = {}
    current_joint: str | None = None
    channel_offset = 0
    for line in hierarchy:
        parts = line.strip().split()
        if parts and parts[0] in {"ROOT", "JOINT"}:
            current_joint = parts[1]
        elif parts and parts[0] == "CHANNELS":
            if current_joint is None:
                raise ValueError(f"{path}: CHANNELS 前没有 ROOT/JOINT")
            count = int(parts[1])
            channel_ranges[current_joint] = (channel_offset, channel_offset + count)
            channel_offset += count

    raw_values = " ".join(lines[time_line + 1 :]).split()
    values = np.asarray([float(value) for value in raw_values], dtype=np.float64)
    expected_values = declared_frames * channel_offset
    if values.size != expected_values:
        raise ValueError(
            f"{path}: 声明 {declared_frames} 帧×{channel_offset} 通道，"
            f"实际有 {values.size} 个数值"
        )
    frames = values.reshape(declared_frames, channel_offset)
    return BvhData(hierarchy, frames, frame_time, channel_ranges)


def _write_bvh(path: Path, template: BvhData, frames: np.ndarray) -> None:
    lines = [*template.hierarchy, f"Frames: {len(frames)}", f"Frame Time: {template.frame_time:.6f}"]
    lines.extend(" ".join(f"{value:.6f}" for value in frame) for frame in frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_action(action_dir: Path) -> tuple[BvhData, list[dict[str, object]]]:
    paths = sorted(action_dir.glob("*.bvh"), key=lambda path: (_range_start(path), path.name))
    if not paths:
        raise ValueError(f"{action_dir}: 没有 BVH 文件")

    chunks: list[np.ndarray] = []
    sources: list[dict[str, object]] = []
    template: BvhData | None = None
    global_end = -1
    for index, path in enumerate(paths):
        current = _read_bvh(path)
        if template is None:
            template = current
        else:
            if current.hierarchy != template.hierarchy:
                raise ValueError(f"{path}: BVH 骨架与同动作首文件不一致")
            if current.channel_ranges != template.channel_ranges:
                raise ValueError(f"{path}: BVH 通道布局与同动作首文件不一致")
            if not math.isclose(current.frame_time, template.frame_time, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"{path}: BVH 帧率与同动作首文件不一致")

        if index == 0:
            global_start = 0
            global_end = len(current.frames) - 1
            chunks.append(current.frames)
        else:
            global_start = global_end
            global_end += len(current.frames) - 1
            chunks.append(current.frames[1:])
        sources.append(
            {
                "file": str(path.relative_to(REPO_ROOT)),
                "local_frames": [0, len(current.frames) - 1],
                "global_frames": [global_start, global_end],
                "boundary_frame_deduplicated": index > 0,
            }
        )

    assert template is not None
    return BvhData(
        template.hierarchy,
        np.concatenate(chunks, axis=0),
        template.frame_time,
        template.channel_ranges,
    ), sources


def _catalogs(spec: dict[str, object]) -> tuple[dict[str, object], dict[str, set[str]]]:
    tracks = spec.get("tracks")
    if not isinstance(tracks, dict) or set(tracks) != {"head", "ears"}:
        raise ValueError("tracks 必须且只能定义 head 与 ears 两条独立轨道")

    catalogs: dict[str, set[str]] = {}
    for track, track_spec in tracks.items():
        primitive_ids = track_spec.get("primitive_ids")
        if not isinstance(primitive_ids, list) or not primitive_ids:
            raise ValueError(f"{track}: primitive_ids 不能为空")
        if len(primitive_ids) != len(set(primitive_ids)):
            raise ValueError(f"{track}: primitive_ids 存在重复编号")
        if any(not re.fullmatch(r"\d{3}", primitive_id) for primitive_id in primitive_ids):
            raise ValueError(f"{track}: 原语编号必须是三位数字字符串")
        catalogs[track] = set(primitive_ids)
    return tracks, catalogs


def _validate_source_and_spec(spec: dict[str, object]) -> dict[str, tuple[BvhData, list[dict[str, object]]]]:
    _, catalogs = _catalogs(spec)
    actions = spec["actions"]
    source_by_code = {
        path.name.split(" ", 1)[0].replace("-", ""): path
        for path in MOTION_DIR.iterdir()
        if path.is_dir()
    }
    source_names = set(source_by_code)
    spec_names = set(actions)
    if source_names != spec_names:
        missing = sorted(source_names - spec_names)
        extra = sorted(spec_names - source_names)
        raise ValueError(f"动作目录与标注不一致；未标注={missing}，无目录={extra}")

    loaded: dict[str, tuple[BvhData, list[dict[str, object]]]] = {}
    for action_name, action_spec in actions.items():
        data, sources = _load_action(source_by_code[action_name])
        expected_frames = int(action_spec["expected_frames"])
        if len(data.frames) != expected_frames:
            raise ValueError(
                f"{action_name}: 拼接后 {len(data.frames)} 帧，标注期望 {expected_frames} 帧"
            )

        if set(action_spec.get("tracks", {})) != {"head", "ears"}:
            raise ValueError(f"{action_name}: 必须分别定义 head 与 ears 轨道")
        for track in ("head", "ears"):
            cursor = 0
            for segment_index, segment in enumerate(action_spec["tracks"][track]):
                start, end = (int(value) for value in segment["frames"])
                if start != cursor or end < start:
                    raise ValueError(
                        f"{action_name}.{track}: 第 {segment_index + 1} 段 {start}~{end} "
                        f"没有从期望帧 {cursor} 连续开始"
                    )
                for primitive in segment["primitives"]:
                    if primitive not in catalogs[track]:
                        raise ValueError(f"{action_name}.{track}: 未定义编号 {primitive}")
                cursor = end + 1
            if cursor != expected_frames:
                raise ValueError(
                    f"{action_name}.{track}: 标注只覆盖到 {cursor - 1}，"
                    f"应覆盖到 {expected_frames - 1}"
                )
        loaded[action_name] = data, sources
    return loaded


def _isolate_track(
    source_frames: np.ndarray,
    channel_ranges: dict[str, tuple[int, int]],
    reference: BvhData,
    track: str,
) -> np.ndarray:
    # One delivered action (M4-U1-I0-E0) intentionally omits the optional
    # Bone.002_end/Bone.003_end elastic ear bones.  Build its rest row by joint
    # name instead of requiring the global reference to have the same width.
    rest_row = np.zeros(source_frames.shape[1], dtype=np.float64)
    for joint_name, (start, end) in channel_ranges.items():
        if joint_name not in reference.channel_ranges:
            raise ValueError(f"全局参考 BVH 中没有关节 {joint_name}")
        ref_start, ref_end = reference.channel_ranges[joint_name]
        if end - start != ref_end - ref_start:
            raise ValueError(f"关节 {joint_name} 的通道数与全局参考 BVH 不一致")
        rest_row[start:end] = reference.frames[0, ref_start:ref_end]

    isolated = np.repeat(rest_row[np.newaxis, :], len(source_frames), axis=0)
    root_name = next(iter(channel_ranges))
    moving_joints = {root_name} if track == "head" else set(channel_ranges) - {root_name}
    for joint_name in moving_joints:
        start, end = channel_ranges[joint_name]
        isolated[:, start:end] = source_frames[:, start:end]
    return isolated


def _safe_output_dir(path: Path) -> Path:
    resolved = path.resolve()
    if resolved in {Path("/").resolve(), REPO_ROOT.resolve(), MOTION_DIR.resolve()}:
        raise ValueError(f"拒绝使用过宽的输出目录: {resolved}")
    return resolved


def _generate(
    spec: dict[str, object],
    loaded: dict[str, tuple[BvhData, list[dict[str, object]]]],
    output_dir: Path,
    replace: bool,
) -> dict[str, object]:
    output_dir = _safe_output_dir(output_dir)
    if output_dir.exists() and not replace:
        raise FileExistsError(f"{output_dir} 已存在；确认要重建时请加 --replace")

    reference = _read_bvh(REFERENCE_BVH)
    track_specs, _ = _catalogs(spec)
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=parent))
    try:
        generated_actions: dict[str, object] = {}
        total_clips = 0
        track_clip_counts = {"head": 0, "ears": 0}
        for action_name, action_spec in spec["actions"].items():
            data, sources = loaded[action_name]
            action_result: dict[str, object] = {
                "frame_count": len(data.frames),
                "fps": 1.0 / data.frame_time,
                "duration_seconds": (len(data.frames) - 1) * data.frame_time,
                "source_files": sources,
                "tracks": {},
            }
            for track in ("head", "ears"):
                isolated = _isolate_track(
                    data.frames, data.channel_ranges, reference, track
                )
                track_segments = action_spec["tracks"][track]
                records: list[dict[str, object]] = []
                for index, segment in enumerate(track_segments, start=1):
                    start, end = segment["frames"]
                    primitive_slug = "+".join(segment["primitives"])
                    filename = f"{index:03d}_{primitive_slug}_{start:03d}-{end:03d}.bvh"
                    relative_path = Path(action_name) / track / filename
                    _write_bvh(staging / relative_path, data, isolated[start : end + 1])
                    records.append({**segment, "file": str(relative_path)})
                    total_clips += 1
                    track_clip_counts[track] += 1
                action_result["tracks"][track] = records
            generated_actions[action_name] = action_result

        index = {
            "schema_version": 3,
            "generated_from": str(SPEC_PATH.relative_to(REPO_ROOT)),
            "frame_ranges": "inclusive",
            "tracks": {
                "head": {
                    "primitive_count": len(track_specs["head"]["primitive_ids"]),
                    "clip_count": track_clip_counts["head"],
                    "primitive_ids": track_specs["head"]["primitive_ids"],
                },
                "ears": {
                    "primitive_count": len(track_specs["ears"]["primitive_ids"]),
                    "clip_count": track_clip_counts["ears"],
                    "primitive_ids": track_specs["ears"]["primitive_ids"],
                },
            },
            "action_count": len(generated_actions),
            "clip_count": total_clips,
            "actions": generated_actions,
        }
        (staging / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _validate_generated(staging, index)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging.replace(output_dir)
        return index
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _validate_generated(output_dir: Path, index: dict[str, object]) -> None:
    reference = _read_bvh(REFERENCE_BVH)

    if set(index.get("tracks", {})) != {"head", "ears"}:
        raise ValueError("生成索引必须包含且只包含 head 与 ears 两条轨道")
    for track in ("head", "ears"):
        track_spec = index["tracks"][track]
        primitive_ids = track_spec.get("primitive_ids", [])
        if int(track_spec.get("primitive_count", -1)) != len(primitive_ids):
            raise ValueError(f"{track}: 原语目录数量错误")
        if any(not re.fullmatch(r"\d{3}", primitive) for primitive in primitive_ids):
            raise ValueError(f"{track}: 原语目录含非数字编号")

    found = 0
    found_by_track = {"head": 0, "ears": 0}
    for action_name, action in index["actions"].items():
        source_dir = next(
            path for path in MOTION_DIR.iterdir()
            if path.is_dir() and path.name.split(" ", 1)[0].replace("-", "") == action_name
        )
        source, _ = _load_action(source_dir)
        for track, segments in action["tracks"].items():
            cursor = 0
            track_catalog = set(index["tracks"][track]["primitive_ids"])
            for segment in segments:
                clip = _read_bvh(output_dir / segment["file"])
                start, end = segment["frames"]
                if start != cursor or end < start:
                    raise ValueError(f"{segment['file']}: {track} 轨道帧范围不连续")
                cursor = end + 1
                if any(primitive not in track_catalog for primitive in segment["primitives"]):
                    raise ValueError(f"{segment['file']}: 混入其他轨道原语")
                expected_frames = end - start + 1
                if len(clip.frames) != expected_frames:
                    raise ValueError(f"{segment['file']}: 生成帧数错误")
                root_name = next(iter(clip.channel_ranges))
                if clip.channel_ranges != source.channel_ranges:
                    raise ValueError(f"{segment['file']}: 生成通道布局与源动作不一致")
                if track == "head":
                    root_start, root_end = clip.channel_ranges[root_name]
                    if not np.allclose(
                        clip.frames[:, root_start:root_end],
                        source.frames[start : end + 1, root_start:root_end],
                        atol=1e-6,
                    ):
                        raise ValueError(f"{segment['file']}: 头部源运动没有完整保留")
                    for joint_name, (ear_start, ear_end) in clip.channel_ranges.items():
                        if joint_name == root_name:
                            continue
                        ref_start, ref_end = reference.channel_ranges[joint_name]
                        expected = reference.frames[0, ref_start:ref_end]
                        if not np.allclose(
                            clip.frames[:, ear_start:ear_end], expected, atol=1e-6
                        ):
                            raise ValueError(f"{segment['file']}: 头部片段中耳朵没有锁定")
                else:
                    root_start, root_end = clip.channel_ranges[root_name]
                    ref_start, ref_end = reference.channel_ranges[root_name]
                    expected = reference.frames[0, ref_start:ref_end]
                    if not np.allclose(
                        clip.frames[:, root_start:root_end], expected, atol=1e-6
                    ):
                        raise ValueError(f"{segment['file']}: 耳朵片段中头部没有锁定")
                    for joint_name, (ear_start, ear_end) in clip.channel_ranges.items():
                        if joint_name == root_name:
                            continue
                        if not np.allclose(
                            clip.frames[:, ear_start:ear_end],
                            source.frames[start : end + 1, ear_start:ear_end],
                            atol=1e-6,
                        ):
                            raise ValueError(f"{segment['file']}: 耳朵源运动没有完整保留")
                found += 1
                found_by_track[track] += 1
            if cursor != len(source.frames):
                raise ValueError(f"{action_name}: {track} 轨道没有覆盖完整时间线")
    if found != int(index["clip_count"]):
        raise ValueError(f"索引声明 {index['clip_count']} 个片段，实际验证 {found} 个")
    for track, count in found_by_track.items():
        declared = int(index["tracks"][track]["clip_count"])
        if count != declared:
            raise ValueError(f"{track}: 索引声明 {declared} 个片段，实际验证 {count} 个")


def _check_existing(output_dir: Path) -> dict[str, object]:
    index_path = output_dir / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"{index_path} 不存在")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    _validate_generated(output_dir, index)
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--replace", action="store_true", help="替换已存在的生成目录")
    parser.add_argument("--check", action="store_true", help="只校验标注、源 BVH 和已有输出")
    args = parser.parse_args()

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    loaded = _validate_source_and_spec(spec)
    if args.check:
        index = _check_existing(args.output.resolve())
        print(
            f"校验通过：{index['action_count']} 个动作，{index['clip_count']} 个独立原语片段"
        )
        return 0

    index = _generate(spec, loaded, args.output, args.replace)
    print(
        f"生成完成：{index['action_count']} 个动作，{index['clip_count']} 个独立原语片段；"
        f"输出 {args.output.resolve()}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
