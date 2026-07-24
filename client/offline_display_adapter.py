"""Display-only adapter for the byte-identical Rule-Based offline runtime."""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HEADER_HEIGHT = 72
_ORIGINAL_PUT_TEXT = cv2.putText
_ORIGINAL_IMSHOW = cv2.imshow
_INSTALLED = False


@lru_cache(maxsize=16)
def _font(size):
    candidates = (
        os.environ.get("BOMB_UI_FONT_PATH", ""),
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    )
    for path in candidates:
        if path and os.path.isfile(path):
            return ImageFont.truetype(path, int(size))
    return ImageFont.load_default()


def _unicode_put_text(image, text, origin, font_face, font_scale, color,
                      thickness=1, line_type=None, bottom_left_origin=False):
    if not any(ord(char) > 127 for char in str(text)):
        args = (image, text, origin, font_face, font_scale, color, thickness)
        if line_type is not None:
            args += (line_type,)
        if bottom_left_origin:
            args += (bottom_left_origin,)
        return _ORIGINAL_PUT_TEXT(*args)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    size = max(12, int(round(25 * float(font_scale))))
    x, baseline_y = origin
    draw.text(
        (int(x), int(baseline_y - size)), str(text), font=_font(size),
        fill=(int(color[2]), int(color[1]), int(color[0])),
        stroke_width=max(0, int(thickness) - 1),
    )
    image[...] = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    return image


def _fresh_json(path, max_age=3.0):
    try:
        if time.time() - os.path.getmtime(path) > max_age:
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _status_lines():
    try:
        version = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        version = "unknown"
    audio_path = os.environ.get("BOMBU_AUDIO_STATE_PATH", "bombu_audio_state.json")
    dline_path = os.environ.get("BOMBU_DLINE_STATE_PATH", "bombu_dline_state.json")
    audio = _fresh_json(audio_path)
    dline = _fresh_json(dline_path)
    physical = (dline or {}).get("physical_state", {})
    dline_receiving = physical.get("body_posture", "unknown") != "unknown"

    available = ["摄像头/B线"]
    unavailable = []
    if audio is not None:
        available.append("麦克风/C线")
    else:
        unavailable.append("麦克风/C线(等待状态)")
    if dline_receiving:
        available.append("触觉+IMU/D线")
    else:
        unavailable.append("触觉+IMU/D线(未收到硬件数据)")
    return (
        f"邦布版本 v{version} | 当前模式：规则系统纯离线 | 未接入大模型",
        f"可用输入：{'、'.join(available)}",
        f"不可用输入：{'、'.join(unavailable) if unavailable else '无'}",
    )


def _imshow_with_header(name, frame):
    output = np.zeros((frame.shape[0] + HEADER_HEIGHT, frame.shape[1], 3), dtype=frame.dtype)
    output[HEADER_HEIGHT:] = frame
    for index, (text, color) in enumerate(zip(
        _status_lines(), ((80, 255, 80), (120, 255, 180), (140, 180, 255))
    )):
        _unicode_put_text(
            output, text, (10, 21 + index * 22), cv2.FONT_HERSHEY_SIMPLEX,
            0.68, color, 1, cv2.LINE_AA,
        )
    return _ORIGINAL_IMSHOW(name, output)


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    cv2.putText = _unicode_put_text
    cv2.imshow = _imshow_with_header
    _INSTALLED = True
