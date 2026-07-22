"""校验动作表情归档是否完整且与 emotion_frames 源帧逐字节一致。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ASSET_ROOT = Path(__file__).resolve().parent / "assets"
SOURCE_ROOT = ASSET_ROOT / "emotion_frames"
ARCHIVE_ROOT = ASSET_ROOT / "emotion"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if "source_frames" in manifest:
        assert manifest["schema_version"] == 1
        assert manifest["playback"] == "bvh_frame_bound"
        for item in manifest["source_frames"]:
            source_path = SOURCE_ROOT / item["category"] / f"frame_{item['frame']:02d}.png"
            archived_path = directory / item["file"]
            assert source_path.is_file(), f"缺少源帧: {source_path}"
            assert archived_path.is_file(), f"缺少归档帧: {archived_path}"
            assert sha256(source_path) == sha256(archived_path), f"归档帧不等于源帧: {archived_path}"

        timeline = manifest["bvh"]["timeline"]
        assert manifest["bvh"]["frame_count"] == 142
        open_sequence = ["open.png", "open_01.png", "open_02.png", "open_03.png"]
        closed_sequence = ["closed.png", "closed_08.png", "closed_09.png", "closed_10.png", "closed_11.png", "closed_12.png", "closed_13.png", "closed_14.png"]
        assert timeline == [
            {"start_frame": 0, "end_frame": 32, "faces": open_sequence, "playback": "loop"},
            {"start_frame": 33, "end_frame": 51, "faces": closed_sequence, "playback": "loop"},
            {"start_frame": 52, "end_frame": 141, "faces": open_sequence, "playback": "loop"},
        ]
        print(f"{manifest['action_code']}: {manifest['action_name']} · BVH 帧绑定 · {len(manifest['source_frames'])} 个表情源帧")
        return

    source = manifest["source"]
    frame_numbers = source["frames"]
    archived_frames = manifest["frames"]

    assert manifest["schema_version"] == 1
    assert manifest["playback"] == "loop"
    assert manifest["fps"] == 4.0
    assert len(frame_numbers) == len(archived_frames) > 0
    assert frame_numbers == sorted(frame_numbers), f"{directory.name}: 源帧顺序必须递增"

    for number, filename in zip(frame_numbers, archived_frames, strict=True):
        expected_name = f"frame_{number:02d}.png"
        assert filename == expected_name, f"{directory.name}: 清单顺序与源帧不一致"
        source_path = SOURCE_ROOT / source["category"] / filename
        archived_path = directory / filename
        assert source_path.is_file(), f"缺少源帧: {source_path}"
        assert archived_path.is_file(), f"缺少归档帧: {archived_path}"
        assert sha256(source_path) == sha256(archived_path), f"归档帧不等于源帧: {archived_path}"

    print(f"{manifest['action_code']}: {manifest['action_name']} · {len(archived_frames)} 帧 · {source['category']}")


def main() -> None:
    metadata = json.loads((ARCHIVE_ROOT / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["source_frame_library"]["fps"] == 4.0
    expected = {
        "M1-U0-I1-E0 温和找人": None,
        "M4-U0-I0-E0 睡觉": list(range(7, 15)),
        "M4-U0-I1-E0 半梦半醒": list(range(16)),
    }
    for directory_name, expected_frames in expected.items():
        directory = ARCHIVE_ROOT / directory_name
        verify_archive(directory)
        if expected_frames is None:
            continue
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["source"]["frames"] == expected_frames
    print("表情动作归档自检通过")


if __name__ == "__main__":
    main()
