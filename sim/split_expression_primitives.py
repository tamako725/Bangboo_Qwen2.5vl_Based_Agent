#!/usr/bin/env python3
"""Split the delivered Lottie timelines into lossless continuous primitives.

No representative frames are selected. Every generated clip keeps all source
vector layers, temporal keyframes, Bezier easing handles, spatial tangents and
subframe interpolation data. Keyframe times are only translated so that the
selected source interval starts at frame zero; keys outside the visible clip
remain present because they are needed to evaluate the exact boundary curve.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterator


SIM_ROOT = Path(__file__).resolve().parent
SPEC_PATH = SIM_ROOT / "expression_primitives.json"
DEFAULT_OUTPUT = SIM_ROOT / "assets" / "expression_primitives"


def _load_json(path: Path, archive_member: str | None = None) -> dict[str, Any]:
    if archive_member:
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read(archive_member))
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _animated_properties(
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
            yield from _animated_properties(child, f"{path}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _animated_properties(child, f"{path}/{index}")


def _shift_layer_times(value: Any, start_frame: float) -> None:
    if isinstance(value, dict):
        # Lottie layers have numeric `ty`, transform `ks`, and timeline fields.
        # Shape operators also use `ty`, but use string values and have no ks.
        if isinstance(value.get("ty"), int) and "ks" in value:
            for key in ("ip", "op", "st"):
                if isinstance(value.get(key), (int, float)):
                    value[key] -= start_frame
        for child in value.values():
            _shift_layer_times(child, start_frame)
    elif isinstance(value, list):
        for child in value:
            _shift_layer_times(child, start_frame)


def _strip_display_names(value: Any) -> None:
    if isinstance(value, dict):
        value.pop("nm", None)
        for child in value.values():
            _strip_display_names(child)
    elif isinstance(value, list):
        for child in value:
            _strip_display_names(child)


def _make_clip(
    source: dict[str, Any], primitive_id: str, primitive: dict[str, Any]
) -> dict[str, Any]:
    start, end = (float(frame) for frame in primitive["frames"])
    clip = copy.deepcopy(source)
    _strip_display_names(clip)
    for _, animated in _animated_properties(clip):
        for keyframe in animated["k"]:
            keyframe["t"] = float(keyframe["t"]) - start
    _shift_layer_times(clip.get("layers", []), start)
    _shift_layer_times(clip.get("assets", []), start)
    for marker in clip.get("markers", []):
        if isinstance(marker.get("tm"), (int, float)):
            marker["tm"] -= start

    clip["ip"] = 0
    clip["op"] = end - start
    clip["nm"] = primitive_id
    metadata = clip.setdefault("meta", {})
    metadata["expression_primitive"] = {
        "id": primitive_id,
        "source_frames": [start, end],
        "playback": primitive["playback"],
    }
    return clip


def _validate_spec(
    spec: dict[str, Any], sources: dict[str, dict[str, Any]]
) -> None:
    catalog = spec["primitive_catalog"]
    grouped: dict[str, list[tuple[float, float, str]]] = {
        source_id: [] for source_id in sources
    }
    for primitive_id, primitive in catalog.items():
        source_id = primitive["source"]
        if source_id not in sources:
            raise ValueError(f"{primitive_id}: 未定义源 {source_id}")
        start, end = (float(frame) for frame in primitive["frames"])
        source = sources[source_id]
        if start < float(source["ip"]) or end > float(source["op"]) or end <= start:
            raise ValueError(
                f"{primitive_id}: 区间 [{start}, {end}) 超出源 "
                f"[{source['ip']}, {source['op']})"
            )
        if primitive["playback"] not in {"once", "loop"}:
            raise ValueError(f"{primitive_id}: playback 只能是 once 或 loop")
        grouped[source_id].append((start, end, primitive_id))

    for source_id, ranges in grouped.items():
        source = sources[source_id]
        ranges.sort()
        cursor = float(source["ip"])
        for start, end, primitive_id in ranges:
            if abs(start - cursor) > 1e-9:
                raise ValueError(
                    f"{source_id}: {primitive_id} 从 {start} 开始，期望连续从 {cursor} 开始"
                )
            cursor = end
        if abs(cursor - float(source["op"])) > 1e-9:
            raise ValueError(f"{source_id}: 原语只覆盖到 {cursor}，源结束于 {source['op']}")

    for category, program in spec["category_programs"].items():
        for phase in ("entry", "loop", "accents", "exit"):
            for primitive_id in program.get(phase, []):
                if primitive_id not in catalog:
                    raise ValueError(f"{category}.{phase}: 未定义原语 {primitive_id}")
                if phase == "loop" and catalog[primitive_id]["playback"] != "loop":
                    raise ValueError(f"{category}.{phase}: {primitive_id} 不是循环原语")


def generate(spec_path: Path, output: Path, replace: bool) -> dict[str, Any]:
    spec_path = spec_path.resolve()
    output = output.resolve()
    if output in {Path("/").resolve(), SIM_ROOT.resolve(), (SIM_ROOT / "assets").resolve()}:
        raise ValueError(f"拒绝使用过宽的输出目录: {output}")
    if output.exists() and not replace:
        raise FileExistsError(f"{output} 已存在；确认重建时请加 --replace")

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    sources: dict[str, dict[str, Any]] = {}
    source_records: dict[str, dict[str, Any]] = {}
    for source_id, source_spec in spec["sources"].items():
        path = SIM_ROOT / source_spec["file"]
        source = _load_json(path, source_spec.get("archive_member"))
        required = ("fr", "ip", "op", "w", "h", "layers")
        if any(key not in source for key in required):
            raise ValueError(f"{source_id}: 不是完整 Lottie 动画")
        if float(source["fr"]) <= 0 or float(source["op"]) <= float(source["ip"]):
            raise ValueError(f"{source_id}: 帧率或时间范围无效")
        properties = list(_animated_properties(source))
        sources[source_id] = source
        source_records[source_id] = {
            **source_spec,
            "fps": float(source["fr"]),
            "frames": [float(source["ip"]), float(source["op"])],
            "duration_seconds": (float(source["op"]) - float(source["ip"])) / float(source["fr"]),
            "size": [int(source["w"]), int(source["h"])],
            "animated_property_count": len(properties),
            "temporal_keyframe_count": sum(len(prop["k"]) for _, prop in properties),
            "source_sha256": _sha256(path),
        }
    _validate_spec(spec, sources)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        primitive_records: dict[str, dict[str, Any]] = {}
        for primitive_id, primitive in spec["primitive_catalog"].items():
            source_id = primitive["source"]
            source = sources[source_id]
            clip = _make_clip(source, primitive_id, primitive)
            clip_path = staging / f"{primitive_id}.json"
            clip_path.write_text(
                json.dumps(clip, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            start, end = (float(frame) for frame in primitive["frames"])
            properties = list(_animated_properties(clip))
            primitive_records[primitive_id] = {
                **primitive,
                "category": spec["sources"][source_id]["category"],
                "file": clip_path.name,
                "source_frames": [start, end],
                "fps": float(source["fr"]),
                "duration_seconds": (end - start) / float(source["fr"]),
                "animated_property_count": len(properties),
                "temporal_keyframe_count": sum(len(prop["k"]) for _, prop in properties),
                "sha256": _sha256(clip_path),
            }

        index = {
            "schema_version": 2,
            "generated_from": str(spec_path.relative_to(SIM_ROOT.parent)),
            "representation": "continuous_lottie_clips",
            "time_ranges": "start_inclusive_end_exclusive",
            "fidelity": spec["fidelity"],
            "source_count": len(source_records),
            "primitive_count": len(primitive_records),
            "sources": source_records,
            "category_programs": spec["category_programs"],
            "primitives": primitive_records,
        }
        (staging / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists():
            shutil.rmtree(output)
        staging.rename(output)
        return index
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    index = generate(args.spec, args.output, args.replace)
    print(
        f"连续表情原语生成完成：{index['source_count']} 条源时间线，"
        f"{index['primitive_count']} 个 Lottie 动画片段。"
    )


if __name__ == "__main__":
    main()
