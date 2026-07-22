#!/usr/bin/env python3
"""Verify lossless continuous Lottie expression primitive generation."""

from __future__ import annotations

import copy
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any, Iterator


SIM_ROOT = Path(__file__).resolve().parent
SPEC_PATH = SIM_ROOT / "expression_primitives.json"
OUTPUT = SIM_ROOT / "assets" / "expression_primitives"


def _load_source(source: dict[str, Any]) -> dict[str, Any]:
    path = SIM_ROOT / source["file"]
    member = source.get("archive_member")
    if member:
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read(member))
    return json.loads(path.read_text(encoding="utf-8"))


def _animated(
    value: Any, path: str = ""
) -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(value, dict):
        keyframes = value.get("k")
        if (
            value.get("a") == 1
            and isinstance(keyframes, list)
            and keyframes
            and isinstance(keyframes[0], dict)
            and "t" in keyframes[0]
        ):
            yield path, value
            return
        for key, child in value.items():
            yield from _animated(child, f"{path}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _animated(child, f"{path}/{index}")


def _curve_map(animation: dict[str, Any], time_offset: float = 0.0) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for path, prop in _animated(animation):
        keyframes = copy.deepcopy(prop["k"])
        for keyframe in keyframes:
            keyframe["t"] = float(keyframe["t"]) + time_offset
        result[path] = keyframes
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    index = json.loads((OUTPUT / "index.json").read_text(encoding="utf-8"))
    sources = {
        source_id: _load_source(source)
        for source_id, source in spec["sources"].items()
    }
    errors: list[str] = []
    total_curves = 0
    total_keys = 0

    if index["primitive_count"] != len(spec["primitive_catalog"]):
        errors.append("index 中的原语数量与配置不一致")

    for primitive_id, primitive in spec["primitive_catalog"].items():
        path = OUTPUT / f"{primitive_id}.json"
        if not path.is_file():
            errors.append(f"{primitive_id}: 缺少生成文件")
            continue
        clip = json.loads(path.read_text(encoding="utf-8"))
        source = sources[primitive["source"]]
        start, end = (float(frame) for frame in primitive["frames"])
        expected_duration_frames = end - start

        if float(clip["ip"]) != 0 or float(clip["op"]) != expected_duration_frames:
            errors.append(f"{primitive_id}: 片段播放区间不正确")
        for key in ("fr", "w", "h", "v", "ddd"):
            if clip.get(key) != source.get(key):
                errors.append(f"{primitive_id}: Lottie 字段 {key} 与源不一致")

        source_curves = _curve_map(source, -start)
        clip_curves = _curve_map(clip)
        if source_curves.keys() != clip_curves.keys():
            errors.append(f"{primitive_id}: 动画属性集合发生变化")
            continue
        for curve_path, source_keys in source_curves.items():
            clip_keys = clip_curves[curve_path]
            if source_keys != clip_keys:
                errors.append(f"{primitive_id}: 曲线 {curve_path} 未被无损保留")
        total_curves += len(clip_curves)
        total_keys += sum(len(keys) for keys in clip_curves.values())

        record = index["primitives"].get(primitive_id)
        if not record:
            errors.append(f"{primitive_id}: index 中缺少记录")
        else:
            if record["sha256"] != _sha256(path):
                errors.append(f"{primitive_id}: 文件哈希与 index 不一致")
            expected_seconds = expected_duration_frames / float(source["fr"])
            if abs(float(record["duration_seconds"]) - expected_seconds) > 1e-12:
                errors.append(f"{primitive_id}: 时长计算错误")
            if record["temporal_keyframe_count"] != sum(
                len(keys) for keys in clip_curves.values()
            ):
                errors.append(f"{primitive_id}: 时间关键点计数错误")

    for source_id, source in sources.items():
        ranges = sorted(
            tuple(float(value) for value in primitive["frames"])
            for primitive in spec["primitive_catalog"].values()
            if primitive["source"] == source_id
        )
        cursor = float(source["ip"])
        for start, end in ranges:
            if start != cursor:
                errors.append(f"{source_id}: 原语区间在 {cursor}~{start} 存在缺口或重叠")
            cursor = end
        if cursor != float(source["op"]):
            errors.append(f"{source_id}: 原语未覆盖完整源时间线")

    for category, program in spec["category_programs"].items():
        if not program.get("loop"):
            errors.append(f"{category}: 没有持续播放的循环原语")
        for phase, primitive_ids in program.items():
            for primitive_id in primitive_ids:
                if primitive_id not in spec["primitive_catalog"]:
                    errors.append(f"{category}.{phase}: 未定义 {primitive_id}")

    if errors:
        raise SystemExit("连续表情原语校验失败：\n- " + "\n- ".join(errors))
    print(
        f"连续表情原语校验通过：{len(sources)} 条源时间线，"
        f"{len(spec['primitive_catalog'])} 个原语，完整保留 "
        f"{total_curves} 条动画属性副本和 {total_keys} 个时间关键点。"
    )


if __name__ == "__main__":
    main()
