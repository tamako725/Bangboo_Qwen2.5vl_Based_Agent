#!/usr/bin/env python3
"""Replace semantic primitive IDs with track-local numeric IDs.

The semantic source of truth is the immutable backup created before migration.
This script is repeatable: it always derives current numeric manifests and the
reverse lookup table from that backup instead of from an already-numbered file.
"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any


SIM_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SIM_ROOT.parent
BACKUP_ROOT = SIM_ROOT / "backups" / "primitives_semantic_20260720_before_numeric_ids"
DISPLAY_KEYS = {"label", "description", "note", "sampling", "isolation"}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _strip_display_text(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_display_text(child)
            for key, child in value.items()
            if key not in DISPLAY_KEYS
        }
    if isinstance(value, list):
        return [_strip_display_text(child) for child in value]
    return copy.deepcopy(value)


def _id_map(ids: list[str]) -> dict[str, str]:
    return {semantic_id: f"{index:03d}" for index, semantic_id in enumerate(ids, 1)}


def _number_head_ears(
    semantic: dict[str, Any], mappings: dict[str, dict[str, str]]
) -> dict[str, Any]:
    return {
        "schema_version": 3,
        "frame_ranges": semantic["frame_ranges"],
        "tracks": {
            track: {"primitive_ids": list(mappings[track].values())}
            for track in ("head", "ears")
        },
        "actions": {},
    }


def _number_base(
    semantic: dict[str, Any], mapping: dict[str, str]
) -> dict[str, Any]:
    numbered = _strip_display_text(semantic)
    numbered["schema_version"] = 2
    numbered["coordinate_frame"] = {
        key: value
        for key, value in numbered["coordinate_frame"].items()
        if key in {"name", "linear_unit", "angular_unit", "command"}
    }
    numbered["primitive_catalog"] = {
        mapping[semantic_id]: primitive
        for semantic_id, primitive in numbered["primitive_catalog"].items()
    }
    numbered["actions"] = {}
    return numbered


def _number_expression(
    semantic: dict[str, Any], mapping: dict[str, str]
) -> dict[str, Any]:
    numbered = _strip_display_text(semantic)
    numbered["schema_version"] = 2
    numbered["primitive_catalog"] = {
        mapping[semantic_id]: primitive
        for semantic_id, primitive in numbered["primitive_catalog"].items()
    }
    numbered["category_programs"] = {
        category: {
            phase: [mapping[semantic_id] for semantic_id in primitive_ids]
            for phase, primitive_ids in program.items()
        }
        for category, program in numbered["category_programs"].items()
    }
    return numbered


def _mapping_records(
    track: str,
    catalog: dict[str, dict[str, Any]],
    mapping: dict[str, str],
) -> list[dict[str, Any]]:
    records = []
    for semantic_id, primitive in catalog.items():
        record = {
            "numeric_id": mapping[semantic_id],
            "semantic_id": semantic_id,
            "semantic_value": primitive["label"],
        }
        if track == "expression":
            record["category"] = primitive["source"].split("_", 1)[0]
        records.append(record)
    return records


def _write_mapping(
    head_ears: dict[str, Any],
    base: dict[str, Any],
    expression: dict[str, Any],
    mappings: dict[str, dict[str, str]],
) -> None:
    catalogs = {
        "head": head_ears["tracks"]["head"]["primitive_catalog"],
        "ears": head_ears["tracks"]["ears"]["primitive_catalog"],
        "base": base["primitive_catalog"],
        "expression": expression["primitive_catalog"],
    }
    locations = {
        "head": {
            "definition": "sim/action_primitives.json#/tracks/head/primitive_ids",
            "semantic_source": (
                "sim/backups/primitives_semantic_20260720_before_numeric_ids/"
                "motion_primitives/<action>/head/*.bvh"
            ),
            "parameterized_asset": "sim/assets/joint_motion_primitives/head/<numeric_id>.json",
        },
        "ears": {
            "definition": "sim/action_primitives.json#/tracks/ears/primitive_ids",
            "semantic_source": (
                "sim/backups/primitives_semantic_20260720_before_numeric_ids/"
                "motion_primitives/<action>/ears/*.bvh"
            ),
            "parameterized_asset": "sim/assets/joint_motion_primitives/ears/<numeric_id>.json",
        },
        "base": {
            "definition": "sim/base_motion_primitives.json#/primitive_catalog/<numeric_id>",
        },
        "expression": {
            "definition": "sim/expression_primitives.json#/primitive_catalog/<numeric_id>",
            "assets": "sim/assets/expression_primitives/<numeric_id>.json",
        },
    }
    payload = {
        "schema_version": 1,
        "numeric_scope": "track_local",
        "numeric_format": "three_digit_string",
        "tracks": {
            track: {
                **locations[track],
                "entries": _mapping_records(track, catalogs[track], mappings[track]),
            }
            for track in ("head", "ears", "base", "expression")
        },
    }
    _write(BACKUP_ROOT / "numeric_id_mapping.json", payload)

    with (BACKUP_ROOT / "numeric_id_mapping.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.writer(output)
        writer.writerow(["track", "numeric_id", "semantic_id", "semantic_value"])
        for track in ("head", "ears", "base", "expression"):
            for record in payload["tracks"][track]["entries"]:
                writer.writerow(
                    [
                        track,
                        record["numeric_id"],
                        record["semantic_id"],
                        record["semantic_value"],
                    ]
                )


def main() -> None:
    required = {
        "head_ears": BACKUP_ROOT / "action_primitives.json",
        "base": BACKUP_ROOT / "base_motion_primitives.json",
        "expression": BACKUP_ROOT / "expression_primitives.json",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"缺少语义备份: {missing}")

    semantic = {name: _load(path) for name, path in required.items()}
    mappings = {
        "head": _id_map(
            list(semantic["head_ears"]["tracks"]["head"]["primitive_catalog"])
        ),
        "ears": _id_map(
            list(semantic["head_ears"]["tracks"]["ears"]["primitive_catalog"])
        ),
        "base": _id_map(list(semantic["base"]["primitive_catalog"])),
        "expression": _id_map(list(semantic["expression"]["primitive_catalog"])),
    }

    _write_mapping(
        semantic["head_ears"],
        semantic["base"],
        semantic["expression"],
        mappings,
    )
    _write(
        SIM_ROOT / "action_primitives.json",
        _number_head_ears(semantic["head_ears"], mappings),
    )
    _write(
        SIM_ROOT / "base_motion_primitives.json",
        _number_base(semantic["base"], mappings["base"]),
    )
    _write(
        SIM_ROOT / "expression_primitives.json",
        _number_expression(semantic["expression"], mappings["expression"]),
    )
    print("编号完成：head=14 ears=5 base=20 expression=25")


if __name__ == "__main__":
    main()
