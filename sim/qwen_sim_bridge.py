"""Bridge Qwen WebSocket inference results into the simulator decision file."""

from __future__ import annotations

import base64
import json
import os
import threading
from pathlib import Path
from typing import Callable

from sim.decision_command_io import (
    DECISION_STATE_PATH,
    DecisionReader,
    write_decision,
)


DEFAULT_QWEN_URL = os.environ.get("BOMBU_QWEN_URL", "ws://127.0.0.1:6008/ws")
DEFAULT_TIMEOUT_SECONDS = float(os.environ.get("BOMBU_QWEN_TIMEOUT_SECONDS", "120"))
EUI_EVENT_SCALE = float(os.environ.get("BOMBU_SIM_EUI_EVENT_SCALE", "12"))
EUI_UP_THRESHOLD = float(os.environ.get("BOMBU_SIM_EUI_UP_THRESHOLD", "50"))
EUI_DOWN_THRESHOLD = float(os.environ.get("BOMBU_SIM_EUI_DOWN_THRESHOLD", "35"))
MAX_IMAGE_BYTES = int(os.environ.get("BOMBU_SIM_MAX_IMAGE_BYTES", str(6 * 1024 * 1024)))

ACTION_NAMES = {
    "M1": "主动注意",
    "M2": "非接触反馈",
    "M3": "接触反馈",
    "M4": "休息待机",
    "COMMAND_STOP": "语音急停",
    "SAFETY_OVERRIDE": "安全保护",
}
VALID_ACTIONS = {"M1", "M2", "M3", "M4"}


class QwenSimBridgeError(RuntimeError):
    """A user-facing inference or response validation failure."""


Transport = Callable[[str, dict, float], dict]


def _default_transport(url: str, payload: dict, timeout: float) -> dict:
    try:
        from websockets.sync.client import connect
    except ImportError as exc:  # pragma: no cover - depends on launch environment
        raise QwenSimBridgeError(
            "缺少 websockets；请用 .client-venv311/bin/python 启动仿真查看器"
        ) from exc

    try:
        with connect(
            url,
            open_timeout=min(timeout, 10.0),
            close_timeout=2.0,
            max_size=8 * 1024 * 1024,
        ) as websocket:
            websocket.send(json.dumps(payload, ensure_ascii=False))
            raw_response = websocket.recv(timeout=timeout)
    except Exception as exc:
        raise QwenSimBridgeError(f"无法连接大模型服务 {url}: {exc}") from exc

    if isinstance(raw_response, bytes):
        raw_response = raw_response.decode("utf-8")
    try:
        response = json.loads(raw_response)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as exc:
        raise QwenSimBridgeError("大模型服务返回了无效 JSON") from exc
    if not isinstance(response, dict):
        raise QwenSimBridgeError("大模型服务响应必须是 JSON 对象")
    return response


def _bounded_number(value, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


def _next_bit(value: float, previous: int) -> int:
    if previous:
        return 0 if value <= EUI_DOWN_THRESHOLD else 1
    return 1 if value >= EUI_UP_THRESHOLD else 0


def _normalize_image(image: object) -> str | None:
    if image in (None, ""):
        return None
    if not isinstance(image, str):
        raise QwenSimBridgeError("image 必须是 base64 字符串")
    encoded = image.split(",", 1)[1] if image.startswith("data:") and "," in image else image
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise QwenSimBridgeError("image 不是有效的 base64 数据") from exc
    if not decoded:
        raise QwenSimBridgeError("image 不能为空")
    if len(decoded) > MAX_IMAGE_BYTES:
        raise QwenSimBridgeError(
            f"image 超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MiB 限制"
        )
    return encoded


class QwenSimBridge:
    """Synchronous, thread-safe adapter used by the viewer HTTP server."""

    def __init__(
        self,
        url: str = DEFAULT_QWEN_URL,
        *,
        state_path: str | os.PathLike[str] = DECISION_STATE_PATH,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: Transport | None = None,
    ) -> None:
        self.url = url
        self.state_path = str(Path(state_path))
        self.timeout = max(1.0, float(timeout))
        self._transport = transport or _default_transport
        self._reader = DecisionReader(self.state_path)
        self._lock = threading.Lock()
        self._last_result: dict | None = None

    def status(self) -> dict:
        with self._lock:
            return {
                "enabled": True,
                "url": self.url,
                "timeout_seconds": self.timeout,
                "decision": self._reader.read(),
                "last_result": self._last_result,
            }

    def infer(self, request: dict) -> dict:
        if not isinstance(request, dict):
            raise QwenSimBridgeError("推理请求必须是 JSON 对象")

        with self._lock:
            previous = self._reader.read()
            payload = self._build_payload(request, previous)
            response = self._transport(self.url, payload, self.timeout)
            decision = self._decision_from_response(response, previous)
            write_decision(decision, path=self.state_path)
            result = {
                "qwen_url": self.url,
                "model_response": response,
                "decision": decision,
            }
            self._last_result = result
            return result

    @staticmethod
    def _build_payload(request: dict, previous: dict) -> dict:
        image = _normalize_image(request.get("image"))
        speech_text = request.get("speech_text", "")
        if not isinstance(speech_text, str):
            raise QwenSimBridgeError("speech_text 必须是字符串")
        speech_text = speech_text.strip()
        speech_detected = bool(request.get("speech_detected", speech_text))
        if image is None and not speech_text and not speech_detected:
            raise QwenSimBridgeError("请提供 speech_text、image 或 speech_detected")

        vision_context = request.get("vision_context") or {}
        if not isinstance(vision_context, dict):
            raise QwenSimBridgeError("vision_context 必须是 JSON 对象")
        vision_context = {
            "camera_active": image is not None,
            "person_detected": False,
            "visual_mode": "simulation_upload" if image is not None else "no_camera",
            **vision_context,
        }

        payload = {
            "speech_detected": speech_detected,
            "prev_E": _bounded_number(previous.get("E"), 35.0, 0.0, 100.0),
            "prev_U": _bounded_number(previous.get("U"), 15.0, 0.0, 100.0),
            "prev_I": _bounded_number(previous.get("I"), 40.0, 0.0, 100.0),
            "vision_context": vision_context,
        }
        if image is not None:
            payload["image"] = image
        if speech_text:
            payload["speech_text"] = speech_text
        for key in ("speech_emotion", "keyword", "intent"):
            value = request.get(key)
            if value not in (None, ""):
                if not isinstance(value, str):
                    raise QwenSimBridgeError(f"{key} 必须是字符串")
                payload[key] = value
        return payload

    @staticmethod
    def _decision_from_response(response: dict, previous: dict) -> dict:
        if response.get("error"):
            detail = response.get("detail") or response["error"]
            raise QwenSimBridgeError(f"大模型推理失败: {detail}")

        action = response.get("action") or response.get("action_class")
        if action not in VALID_ACTIONS:
            raise QwenSimBridgeError(f"大模型返回了未知动作通道: {action!r}")
        confidence = _bounded_number(response.get("confidence"), 0.8, 0.0, 1.0)

        state = {}
        for axis in ("E", "U", "I"):
            previous_value = _bounded_number(
                previous.get(axis), {"E": 35.0, "U": 15.0, "I": 40.0}[axis], 0.0, 100.0
            )
            delta = _bounded_number(response.get(f"delta_{axis}"), 0.0, -2.0, 2.0)
            state[axis] = round(
                _bounded_number(previous_value + delta * confidence * EUI_EVENT_SCALE, previous_value, 0.0, 100.0),
                1,
            )
            state[f"{axis}_bit"] = _next_bit(
                round(state[axis]), int(bool(previous.get(f"{axis}_bit", 0)))
            )

        scene_cue = response.get("scene_cue", "unclear_scene")
        if scene_cue == "command_stop":
            action_code = "COMMAND_STOP"
            m_channel = "COMMAND_STOP"
        elif scene_cue == "safety_risk":
            action_code = "SAFETY_OVERRIDE"
            m_channel = "SAFETY_OVERRIDE"
        else:
            m_channel = action
            action_code = (
                f"{action}U{state['U_bit']}I{state['I_bit']}E{state['E_bit']}"
            )

        return {
            "action_code": action_code,
            "action_name": ACTION_NAMES[m_channel],
            "M": m_channel,
            **state,
            "debug": {
                "source": "qwen3_vl_sim_bridge",
                "scene_cue": scene_cue,
                "confidence": confidence,
                "reason": response.get("reason", ""),
                "timing": response.get("timing", {}),
                "model_response": response,
            },
        }
