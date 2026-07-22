#!/usr/bin/env python3
"""Build parameterizable robot-joint trajectories from numbered BVH primitives."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sim.bvh_motion import (
        JOINT_LIMITS,
        JOINT_NAMES,
        REFERENCE_BVH,
        load_bvh_motion,
        load_reference,
    )
except ImportError:
    from bvh_motion import (
        JOINT_LIMITS,
        JOINT_NAMES,
        REFERENCE_BVH,
        load_bvh_motion,
        load_reference,
    )


SIM_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = SIM_ROOT / "joint_primitive_parameterization.json"
ACTION_SPEC_PATH = SIM_ROOT / "action_primitives.json"
BACKUP_ROOT = SIM_ROOT / "backups" / "primitives_semantic_20260720_before_numeric_ids"
MAPPING_PATH = BACKUP_ROOT / "numeric_id_mapping.json"
MOTION_ROOT = BACKUP_ROOT / "motion_primitives"
OUTPUT_ROOT = SIM_ROOT / "assets" / "joint_motion_primitives"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidates(index: dict[str, Any], track: str, semantic_id: str) -> list[dict[str, Any]]:
    result = []
    for action_code, action in index["actions"].items():
        for segment in action["tracks"][track]:
            if semantic_id in segment["primitives"]:
                result.append({"action": action_code, **segment})
    return result


def _score(
    targets: np.ndarray,
    mode: str,
    exact: bool,
    fps: float,
) -> tuple[int, float, float]:
    spans = np.ptp(targets, axis=0)
    endpoint = targets[-1] - targets[0]
    duration = max((len(targets) - 1) / fps, 0.0)
    if mode == "target":
        motion_score = float(np.linalg.norm(endpoint))
    elif mode == "oscillation":
        motion_score = float(np.linalg.norm(spans)) * math.sqrt(max(duration, 1e-6))
    elif mode == "hold":
        motion_score = float(np.linalg.norm(np.mean(targets, axis=0)))
    else:
        motion_score = duration
    return int(exact), motion_score, duration


def _select(
    index: dict[str, Any],
    track: str,
    primitive_id: str,
    semantic_id: str,
    primitive: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    joint_indices = [JOINT_NAMES.index(name) for name in primitive["joints"]]
    selections = []
    for candidate in _candidates(index, track, semantic_id):
        motion = load_bvh_motion(MOTION_ROOT / candidate["file"], reference=reference)
        targets = motion["targets"][:, joint_indices]
        if motion["clipped_frames"]:
            continue
        selections.append(
            (
                _score(
                    targets,
                    primitive["mode"],
                    candidate["primitives"] == [semantic_id],
                    float(motion["fps"]),
                ),
                candidate,
                motion,
                targets,
            )
        )
    if not selections:
        raise ValueError(f"{track}/{primitive_id}: 没有未裁剪的 BVH 候选")
    _, candidate, motion, targets = max(selections, key=lambda item: item[0])
    return candidate, motion, targets


def generate(output: Path, replace: bool) -> dict[str, Any]:
    output = output.resolve()
    if output in {Path("/").resolve(), SIM_ROOT.resolve(), (SIM_ROOT / "assets").resolve()}:
        raise ValueError(f"拒绝使用过宽的输出目录: {output}")
    if output.exists() and not replace:
        raise FileExistsError(f"{output} 已存在；确认重建时请加 --replace")

    config = _load(CONFIG_PATH)
    action_spec = _load(ACTION_SPEC_PATH)
    mapping = _load(MAPPING_PATH)
    motion_index = _load(MOTION_ROOT / "index.json")
    reference = load_reference(REFERENCE_BVH)
    semantic_ids = {
        track: {
            entry["numeric_id"]: entry["semantic_id"]
            for entry in mapping["tracks"][track]["entries"]
        }
        for track in ("head", "ears")
    }

    for track in ("head", "ears"):
        configured = list(config["tracks"][track]["primitives"])
        declared = action_spec["tracks"][track]["primitive_ids"]
        if configured != declared:
            raise ValueError(f"{track}: 参数配置编号与动作原语编号不一致")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        tracks: dict[str, Any] = {}
        for track in ("head", "ears"):
            track_config = config["tracks"][track]
            records: dict[str, Any] = {}
            (staging / track).mkdir(parents=True)
            for primitive_id, primitive in track_config["primitives"].items():
                candidate, motion, targets = _select(
                    motion_index,
                    track,
                    primitive_id,
                    semantic_ids[track][primitive_id],
                    primitive,
                    reference,
                )
                joint_limits = {
                    name: [
                        math.degrees(JOINT_LIMITS[name][0]),
                        math.degrees(JOINT_LIMITS[name][1]),
                    ]
                    for name in primitive["joints"]
                }
                duration = max((len(targets) - 1) / float(motion["fps"]), 0.0)
                filename = f"{primitive_id}.json"
                payload = {
                    "schema_version": 1,
                    "track": track,
                    "primitive_id": primitive_id,
                    "mode": primitive["mode"],
                    "joints": primitive["joints"],
                    "joint_limits_degrees": joint_limits,
                    "fps": float(motion["fps"]),
                    "duration_seconds": duration,
                    "targets_radians": np.round(targets, decimals=9).tolist(),
                }
                if primitive.get("primary_joint"):
                    payload["primary_joint"] = primitive["primary_joint"]
                (staging / track / filename).write_text(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                )
                records[primitive_id] = {
                    "file": f"{track}/{filename}",
                    "mode": primitive["mode"],
                    "joints": primitive["joints"],
                    "primary_joint": primitive.get("primary_joint"),
                    "fps": float(motion["fps"]),
                    "frame_count": len(targets),
                    "duration_seconds": duration,
                }
            tracks[track] = {
                "parameters": track_config["parameters"],
                "primitive_count": len(records),
                "primitives": records,
            }

        index = {
            "schema_version": 1,
            "angle_unit": config["angle_unit"],
            "tracks": tracks,
        }
        (staging / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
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
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    index = generate(args.output, args.replace)
    print(
        "关节原语生成完成："
        f"head={index['tracks']['head']['primitive_count']} "
        f"ears={index['tracks']['ears']['primitive_count']}"
    )


if __name__ == "__main__":
    main()
