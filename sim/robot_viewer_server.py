#!/usr/bin/env python3
"""Serve the Bangboo robot_viewer motion preview without Isaac Sim.

The browser renders the existing URDF, while this process keeps ownership of
the validated Python BVH motion library.
It is deliberately kinematic: unlike Isaac Sim it does not add PhysX/PD lag.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from sim.action_motion_library import ActionMotionLibrary
from sim.bvh_motion import JOINT_NAMES
from sim.decision_command_io import DECISION_STATE_PATH, DecisionReader
from sim.qwen_sim_bridge import DEFAULT_QWEN_URL, QwenSimBridge, QwenSimBridgeError
from sim.spatial_attention import SpatialAttentionController


VIEWER_DIST = REPO_ROOT / "sim" / "robot_viewer" / "dist"
HEAD_ASSET_ROOT = REPO_ROOT / "sim" / "assets" / "small_head_ear"
EMOTION_ASSET_ROOT = REPO_ROOT / "sim" / "assets" / "emotion_frames"
EMOTION_ARCHIVE_ROOT = REPO_ROOT / "sim" / "assets" / "emotion"
EXPRESSION_MAPPING_PATH = EMOTION_ARCHIVE_ROOT / "index.json"
MAX_REQUEST_BODY_BYTES = 9 * 1024 * 1024
DEFAULT_FACE_TARGET = (0.65, 0.0, 0.48)
FACE_CENTER_LOCAL = np.array((0.095, -0.015, 0.161), dtype=np.float64)
# FaceDisplay.js 使用 0.148 m 宽、640:262 的屏幕。温和找人锁定时以
# 屏幕上沿中心对准目标，使整个面屏自然落在用户视线稍下方。
FACE_SCREEN_HEIGHT_M = 0.148 * 262.0 / 640.0
FACE_SCREEN_TOP_CENTER_LOCAL = FACE_CENTER_LOCAL + np.array(
    (0.0, 0.0, FACE_SCREEN_HEIGHT_M / 2.0), dtype=np.float64
)
FACE_TARGET_BOUNDS = ((0.25, 1.50), (-0.80, 0.80), (0.15, 1.20))
FACE_TARGET_STATE_PATH = REPO_ROOT / "sim" / ".robot_viewer_face_target.json"


def face_reference_point_for_action(code: str) -> np.ndarray:
    """Return the robot point that should coincide with the face target."""
    return FACE_SCREEN_TOP_CENTER_LOCAL if code == "M1U0I1E0" else FACE_CENTER_LOCAL


class MotionRuntime:
    """Thread-safe adapter from the decision JSON file to joint targets."""

    def __init__(
        self,
        fixed_code: str | None,
        enable_face_target: bool,
        face_target_state_path: Path = FACE_TARGET_STATE_PATH,
    ):
        self.motion = ActionMotionLibrary()
        self.reader = DecisionReader()
        self.attention = SpatialAttentionController(enabled=enable_face_target)
        self.fixed_code = fixed_code
        self.manual_code: str | None = fixed_code
        self.enable_face_target = enable_face_target
        self.scripted_face_target = np.array(DEFAULT_FACE_TARGET, dtype=np.float64)
        self.face_target_state_path = Path(face_target_state_path)
        self.manual_face_target = self._load_manual_face_target()
        self.started_at = monotonic()
        self.lock = Lock()

        if fixed_code and fixed_code not in self.motion.known_codes():
            raise ValueError(f"未知动作码: {fixed_code}")

    def _load_manual_face_target(self) -> np.ndarray | None:
        """Restore the last explicit browser target; ignore invalid local state."""
        try:
            payload = json.loads(self.face_target_state_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("manual_face_target") is None:
                return None
            return self._coerce_face_target(payload["manual_face_target"])
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def _save_manual_face_target(self) -> None:
        payload = {
            "schema_version": 1,
            "manual_face_target": (
                None
                if self.manual_face_target is None
                else self.manual_face_target.tolist()
            ),
        }
        temporary_path = self.face_target_state_path.with_suffix(".tmp")
        try:
            self.face_target_state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            temporary_path.replace(self.face_target_state_path)
        except OSError as exc:
            print(f"[robot-viewer] 无法保存人脸目标: {exc}", file=sys.stderr)

    def set_manual_code(self, code: str | None) -> str | None:
        with self.lock:
            if self.fixed_code:
                return self.fixed_code
            if code is not None and code not in self.motion.known_codes():
                raise ValueError(f"未知动作码: {code}")
            self.manual_code = code
            return self.manual_code

    @staticmethod
    def _coerce_face_target(candidate: object) -> np.ndarray:
        if not isinstance(candidate, (list, tuple)) or len(candidate) != 3:
            raise ValueError("face_target 必须是 [x, y, z] 三个坐标")
        try:
            values = [
                min(max(float(value), lower), upper)
                for value, (lower, upper) in zip(candidate, FACE_TARGET_BOUNDS)
            ]
        except (TypeError, ValueError) as exc:
            raise ValueError("face_target 的坐标必须是数字") from exc
        return np.array(values, dtype=np.float64)

    def set_manual_face_target(self, target: object | None) -> list[float] | None:
        with self.lock:
            self.manual_face_target = (
                None if target is None else self._coerce_face_target(target)
            )
            self._save_manual_face_target()
            return (
                None
                if self.manual_face_target is None
                else self.manual_face_target.tolist()
            )

    def _update_face_target(self, decision: dict) -> None:
        scripted = decision.get("face_target")
        if scripted is None:
            return
        try:
            self.scripted_face_target = self._coerce_face_target(scripted)
        except (TypeError, ValueError):
            return

    def _active_face_target(self) -> np.ndarray:
        return (
            self.manual_face_target
            if self.manual_face_target is not None
            else self.scripted_face_target
        )

    def sample(self) -> dict:
        with self.lock:
            now = monotonic() - self.started_at
            decision = self.reader.read()
            self._update_face_target(decision)
            face_target = self._active_face_target()
            source_code = decision.get("action_code", "M4U0I0E1")
            code = self.fixed_code or self.manual_code or source_code
            pose_modifier = None
            if self.enable_face_target:
                self.attention.update_target_vector(
                    face_target - face_reference_point_for_action(code), now
                )
                pose_modifier = self.attention.modify_pose
            targets = self.motion.get_targets(code, now, pose_modifier=pose_modifier)
            active_code = self.motion.active_code or code
            context = self.motion.playback_context(now)
            return {
                "targets": [float(value) for value in targets],
                "joint_names": JOINT_NAMES,
                "requested_code": code,
                "source_code": source_code,
                "active_code": active_code,
                "target_code": self.motion.target_code or code,
                "phase": self.motion.phase,
                "phase_cn": self.motion.phase_cn,
                "kind_cn": self.motion.motion_kind_cn(active_code),
                "frame": context.get("frame"),
                "frame_count": context.get("frame_count"),
                "fps": context.get("fps"),
                "transition_progress": context.get("transition_progress"),
                "face_target": face_target.tolist() if self.enable_face_target else None,
                "manual_face_target": (
                    self.manual_face_target.tolist()
                    if self.enable_face_target and self.manual_face_target is not None
                    else None
                ),
                "attention": self.attention.debug_state(),
                "manual_code": self.manual_code,
                "fixed_code": self.fixed_code,
                "decision_path": str(Path(DECISION_STATE_PATH).resolve()),
            }


class ViewerRequestHandler(SimpleHTTPRequestHandler):
    """Serve the Vite build and the local motion/asset endpoints."""

    runtime: MotionRuntime
    static_root: Path
    expression_mapping: dict
    qwen_bridge: QwenSimBridge | None

    def log_message(self, format: str, *args) -> None:
        """Keep the console useful while the browser polls animation state at 60 Hz."""
        if urlparse(self.path).path == "/api/motion" and len(args) >= 2 and args[1] == "200":
            return
        super().log_message(format, *args)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/motion":
            self._send_json(HTTPStatus.OK, self.runtime.sample())
            return
        if path == "/api/config":
            self._send_json(HTTPStatus.OK, {
                "codes": self.runtime.motion.known_codes(),
                "decision_path": str(Path(DECISION_STATE_PATH).resolve()),
                "expression_mapping": self.expression_mapping,
                "qwen": {
                    "enabled": self.qwen_bridge is not None,
                    "url": self.qwen_bridge.url if self.qwen_bridge else None,
                },
            })
            return
        if path == "/api/inference":
            if self.qwen_bridge is None:
                self._send_json(HTTPStatus.OK, {"enabled": False})
            else:
                self._send_json(HTTPStatus.OK, self.qwen_bridge.status())
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/inference":
            self._handle_inference()
            return
        if path != "/api/control":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown API endpoint")
            return
        try:
            payload = self._read_json_payload()
            result = {}
            if "manual_code" in payload:
                code = payload["manual_code"]
                if code is not None and not isinstance(code, str):
                    raise ValueError("manual_code 必须是动作码或 null")
                result["manual_code"] = self.runtime.set_manual_code(code)
            if "face_target" in payload:
                result["manual_face_target"] = self.runtime.set_manual_face_target(
                    payload["face_target"]
                )
            if not result:
                raise ValueError("控制命令需要 manual_code 或 face_target")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)

    def _handle_inference(self) -> None:
        if self.qwen_bridge is None:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "查看器启动时已关闭大模型桥"},
            )
            return
        try:
            payload = self._read_json_payload()
            result = self.qwen_bridge.infer(payload)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except QwenSimBridgeError as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"仿真推理桥异常: {exc}"},
            )
            return
        self.runtime.set_manual_code(None)
        self._send_json(HTTPStatus.OK, result)

    def _read_json_payload(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Content-Length 无效") from exc
        if length < 0 or length > MAX_REQUEST_BODY_BYTES:
            raise ValueError(
                f"请求体超过 {MAX_REQUEST_BODY_BYTES // (1024 * 1024)} MiB 限制"
            )
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("请求必须是 JSON 对象")
        return payload

    def translate_path(self, path: str) -> str:
        requested = unquote(urlparse(path).path)
        if requested.startswith("/bangboo-assets/"):
            candidate = (HEAD_ASSET_ROOT / requested.removeprefix("/bangboo-assets/")).resolve()
            if candidate == HEAD_ASSET_ROOT or HEAD_ASSET_ROOT in candidate.parents:
                return str(candidate)
        if requested.startswith("/bangboo-emotions/"):
            candidate = (EMOTION_ASSET_ROOT / requested.removeprefix("/bangboo-emotions/")).resolve()
            if candidate == EMOTION_ASSET_ROOT or EMOTION_ASSET_ROOT in candidate.parents:
                return str(candidate)

        relative = Path(requested.lstrip("/") or "index.html")
        candidate = (self.static_root / relative).resolve()
        if candidate == self.static_root or self.static_root in candidate.parents:
            return str(candidate)
        return str(self.static_root / "index.html")

    def _send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _open_browser(browser_url: str) -> None:
    """Open the local viewer without making a missing desktop browser fatal."""
    try:
        if not webbrowser.open_new_tab(browser_url):
            print("[robot-viewer] 未找到可用浏览器；请手动打开上述地址")
    except Exception as exc:
        print(f"[robot-viewer] 自动打开浏览器失败：{exc}；请手动打开上述地址")


def _load_expression_mapping() -> dict:
    """Load the single source of truth consumed by both archive and browser."""
    try:
        mapping = json.loads(EXPRESSION_MAPPING_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"无法读取表情映射 {EXPRESSION_MAPPING_PATH}: {exc}") from exc
    required = {"display", "sequence_definitions", "motion_mappings"}
    if not isinstance(mapping, dict) or not required <= mapping.keys():
        raise SystemExit(f"表情映射格式无效: {EXPRESSION_MAPPING_PATH}")
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="基于 robot_viewer 的邦布运动查看器")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--fixed-code", help="固定播放一个动作码，不读取决策文件")
    parser.add_argument("--disable-face-target", action="store_true", help="关闭空间注视叠加")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    parser.add_argument(
        "--qwen-url",
        default=DEFAULT_QWEN_URL,
        help=f"本地大模型 WebSocket 地址（默认 {DEFAULT_QWEN_URL}）",
    )
    parser.add_argument(
        "--qwen-timeout",
        type=float,
        default=float(os.environ.get("BOMBU_QWEN_TIMEOUT_SECONDS", "120")),
        help="单次大模型推理超时秒数（默认 120）",
    )
    parser.add_argument("--no-qwen", action="store_true", help="关闭查看器的大模型推理入口")
    args = parser.parse_args()

    if not VIEWER_DIST.is_dir():
        raise SystemExit(
            "找不到 sim/robot_viewer/dist。请先执行：\n"
            "  cd sim/robot_viewer && pnpm install && pnpm build"
        )
    if not (HEAD_ASSET_ROOT / "small_head_ear.urdf").is_file():
        raise SystemExit(f"找不到机器人 URDF: {HEAD_ASSET_ROOT / 'small_head_ear.urdf'}")

    ViewerRequestHandler.static_root = VIEWER_DIST
    ViewerRequestHandler.expression_mapping = _load_expression_mapping()
    ViewerRequestHandler.runtime = MotionRuntime(
        args.fixed_code, enable_face_target=not args.disable_face_target
    )
    ViewerRequestHandler.qwen_bridge = (
        None
        if args.no_qwen
        else QwenSimBridge(args.qwen_url, timeout=args.qwen_timeout)
    )
    server = ThreadingHTTPServer((args.host, args.port), ViewerRequestHandler)
    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    browser_url = f"http://{browser_host}:{args.port}"
    print(f"[robot-viewer] 打开 {browser_url}")
    print(f"[robot-viewer] 决策文件: {Path(DECISION_STATE_PATH).resolve()}")
    if ViewerRequestHandler.qwen_bridge:
        print(f"[robot-viewer] 大模型桥: {ViewerRequestHandler.qwen_bridge.url}")
    else:
        print("[robot-viewer] 大模型桥: 已关闭")
    if not args.no_browser:
        _open_browser(browser_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[robot-viewer] 已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
