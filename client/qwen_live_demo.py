"""Local OpenCV UI for the complete offline perception and decision system."""

from __future__ import annotations

import os
import queue
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import bomb_client as runtime
from decision_fusion import LocalDecisionFusion


WINDOW_NAME = "Bombu Live Demo"
PANEL_WIDTH = 1040
PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    APP_VERSION = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
except OSError:
    APP_VERSION = "unknown"

FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
)


@lru_cache(maxsize=16)
def _ui_font(size):
    configured = os.environ.get("BOMB_UI_FONT_PATH", "").strip()
    for path in ((configured,) if configured else ()) + FONT_CANDIDATES:
        if path and os.path.isfile(path):
            return ImageFont.truetype(path, int(size))
    return ImageFont.load_default()


class MicrophoneRuntime:
    """Feed desktop microphone chunks into the existing speech state machine."""

    def __init__(self, sample_rate=16000, block_ms=100):
        self.sample_rate = int(sample_rate)
        self.block_size = max(1, int(self.sample_rate * block_ms / 1000))
        self._chunks = queue.Queue(maxsize=40)
        self._stop = threading.Event()
        self._stream = None
        self.status = "disabled"

    def start(self):
        try:
            import sounddevice as sd

            def callback(indata, _frames, _time_info, status):
                if status:
                    self.status = f"warning:{status}"
                chunk = np.asarray(indata[:, 0], dtype=np.float32).copy()
                try:
                    self._chunks.put_nowait(chunk)
                except queue.Full:
                    try:
                        self._chunks.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._chunks.put_nowait(chunk)
                    except queue.Full:
                        pass

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.block_size,
                callback=callback,
            )
            self._stream.start()
            self.status = "running"
            threading.Thread(target=self._run, daemon=True, name="desktop-microphone").start()
        except Exception as exc:
            self.status = f"error:{type(exc).__name__}:{exc}"
            print(f"[麦克风] 启动失败，视觉和决策仍会运行: {exc}")

    def _run(self):
        while not self._stop.is_set():
            try:
                chunk = self._chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            runtime.audio_callback((self.sample_rate, chunk))

    def close(self):
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def _safe_text(value, limit=100):
    text = str(value if value not in (None, "") else "-")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _format_interaction_time(seconds):
    total = max(0, int(float(seconds or 0.0)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _relationship_lines(relationship):
    friendliness = relationship.get("friendliness_score")
    friendliness_text = (
        f"{float(friendliness):.1f}" if friendliness is not None else "-"
    )
    return [
        (f">>> 用户关系：user={relationship.get('display_label') or 'unknown'}  "
         f"好感度={friendliness_text} "
         f"[{relationship.get('friendliness_tier') or '-'}]  "
         f"熟悉度={float(relationship.get('familiarity_coefficient', 1.0)):.1f} "
         f"[{relationship.get('familiarity_tier') or '-'}]  "
         f"累计存在时长={_format_interaction_time(relationship.get('cumulative_interaction_seconds'))}",
         (150, 255, 150), 14, False),
    ]


def _reason_line(decision, dimension, category, hide_qwen=False):
    by_dimension = decision.get("eui_reasons_by_dimension") or {}
    items = (by_dimension.get(dimension) or {}).get(category) or []
    if hide_qwen:
        items = [item for item in items if not str(item).startswith("qwen:")]
    return ", ".join(str(item) for item in items[:3]) if items else "none"


def _cloud_notice_lines(snapshot, retry_seconds=0, cloud_status="local_only"):
    """Keep only the reconnect notice; model decisions live in reason fields."""
    cloud_enabled = os.environ.get("BOMB_CLOUD_ENABLED", "1").lower() in {
        "1", "true", "yes", "on"
    }
    if not cloud_enabled or snapshot.get("cloud_available"):
        return ()
    if cloud_status in {"probing", "verifying"}:
        text = "大模型离线：正在尝试重新连接……"
    else:
        text = f"大模型离线：{max(0, int(retry_seconds))}秒后重新尝试连接"
    return ((text, (0, 190, 255), 14, True),)


def _availability_summary(microphone_status):
    cloud_enabled = os.environ.get("BOMB_CLOUD_ENABLED", "1").lower() in {
        "1", "true", "yes", "on"
    }
    cloud_healthy = runtime.cloud_model_healthy()
    if cloud_healthy:
        mode = "在线增强"
        model_status = "Qwen负责感知与M；EUI全部由本地离线规则负责"
    elif runtime.ws_connected:
        mode = "本地规则（云端验证中）"
        model_status = "云端已连接，等待有效推理"
    elif cloud_enabled:
        mode = "本地规则（云端等待连接）"
        model_status = "大模型已启用但当前不可用"
    else:
        mode = "纯离线"
        model_status = "未接入大模型"

    gesture_status = runtime.local_gesture_runtime.status
    available = ["摄像头"]
    unavailable = []
    if microphone_status == "running":
        available.append("麦克风/本地语音")
    else:
        unavailable.append(f"麦克风({microphone_status})")
    if gesture_status in {"ready", "ready_without_pose", "running"}:
        available.append(
            "本地表情EUI/对视门控/停止手势" if cloud_healthy else "手势/人脸/表情"
        )
    else:
        unavailable.append(f"手势/人脸/表情({gesture_status})")

    tactile_connected = str(runtime.tactile_status).startswith("connected:")
    if tactile_connected:
        available.append("触觉")
    else:
        unavailable.append(f"触觉({runtime.tactile_status})")
    imu_enabled = bool(
        runtime.tactile_runtime is not None
        and getattr(runtime.tactile_runtime, "imu_enabled", False)
    )
    if tactile_connected and imu_enabled:
        available.append("IMU")
    else:
        unavailable.append("IMU(未启用或未连接)")
    if runtime.head_pose_provider is not None and runtime.latest_head_pose is not None:
        available.append("头部姿态")
    else:
        unavailable.append("头部姿态(未配置)")

    return (
        f"邦布版本 v{APP_VERSION}  |  当前模式：{mode}  |  {model_status}",
        f"可用输入：{'、'.join(available) if available else '无'}",
        f"不可用输入：{'、'.join(unavailable) if unavailable else '无'}",
    )


def _draw_unicode_text_lines(frame, lines, line_height=24):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for index, (text, color, font_size, emphasis) in enumerate(lines):
        red, green, blue = color[2], color[1], color[0]
        draw.text(
            (10, 5 + index * line_height),
            str(text),
            font=_ui_font(font_size),
            fill=(red, green, blue),
            stroke_width=1 if emphasis else 0,
            stroke_fill=(20, 20, 20),
        )
    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _draw_people(frame, vision, relationship, show_relationship=True):
    for person in vision.get("detected_persons", []):
        bbox = person.get("bbox")
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(value) for value in bbox]
        is_primary = bool(person.get("is_primary"))
        color = (0, 0, 255) if is_primary else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_primary else 1)
        if is_primary:
            label = "primary_user"
            if show_relationship and relationship.get("display_label"):
                label += f" {relationship['display_label']}"
                score = relationship.get("friendliness_score")
                familiarity = relationship.get("familiarity_coefficient")
                if score is not None:
                    label += f"  affection={float(score):.1f} familiarity={float(familiarity):.1f}"
            label_y = y1 - 10 if y1 > 25 else y1 + 22
            cv2.putText(
                frame, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (0, 0, 255), 2,
            )
        face_bbox = person.get("face_bbox")
        if face_bbox:
            fx1, fy1, fx2, fy2 = [int(value) for value in face_bbox]
            cv2.rectangle(
                frame, (fx1, fy1), (fx2, fy2),
                (0, 255, 255) if is_primary else (255, 255, 0),
                2 if is_primary else 1,
            )


def _draw_panel(frame, snapshot, microphone_status, fps):
    vision = snapshot.get("vision", {})
    audio = snapshot.get("audio", {})
    tactile = snapshot.get("tactile", {})
    physical = snapshot.get("physical", {})
    relationship = snapshot.get("user_relationship", {})
    decision = snapshot.get("fused_decision", {})
    _draw_people(frame, vision, relationship, show_relationship=True)

    transcript = (
        audio.get("asr_text") or audio.get("text")
        or getattr(runtime, "latest_transcript_display", "") or ""
    )
    version_line, available_line, unavailable_line = _availability_summary(microphone_status)
    lines = [
        (version_line, (80, 255, 80), 16, True),
        (available_line, (120, 255, 180), 14, False),
        (unavailable_line, (140, 180, 255), 14, False),
        *_cloud_notice_lines(
            snapshot,
            retry_seconds=runtime.cloud_retry_seconds(),
            cloud_status=runtime.cloud_status,
        ),
        (f"person_present={vision.get('person_present', False)}  "
         f"primary_user_detected={vision.get('primary_user_detected', False)}  "
         f"face_area={float(vision.get('primary_user_face_area_ratio', 0.0) or 0.0):.4f}",
         (255, 255, 255), 14, False),
        (f"distance_trend={vision.get('distance_trend', 'unknown')}  "
         f"distance_level={vision.get('distance_level', 'unknown')}  "
         f"gesture={vision.get('gesture', 'none')}  "
         f"hand_gesture={vision.get('hand_gesture', 'none')}"
         f"({float(vision.get('hand_gesture_score', 0.0) or 0.0):.2f})",
         (0, 255, 255), 14, False),
        (f"face_emotion={vision.get('face_emotion', 'unknown')}  "
         f"eye_contact={vision.get('eye_contact', False)}",
         (0, 200, 255), 14, False),
        (f"speech_detected={audio.get('speech_detected', False)}  "
         f"keyword={audio.get('keyword', 'none')}  "
         f"semantic_intent={audio.get('semantic_intent', 'unknown')}  "
         f"speech_emotion={audio.get('speech_emotion', 'unknown')}",
         (200, 200, 0), 14, False),
        (f">>> ASR文本：{_safe_text(transcript, 72)}", (180, 180, 180), 14, False),
        (f"touch={tactile.get('touch_type', 'none')}({tactile.get('touch_area', 'unknown')})  "
         f"posture={physical.get('body_posture', 'unknown')}  "
         f"physical_state={physical.get('physical_state', 'idle')}  "
         f"mic={microphone_status}  fps={fps:.1f}",
         (200, 150, 255), 14, False),
        (f">>> M={decision.get('M', 'M4')}[{_safe_text(decision.get('m_reason'), 72)}]  "
         f"action={decision.get('action_code', '-')} ({decision.get('action_name', '-')})",
         (0, 255, 0), 16, True),
        (f">>> E={float(decision.get('E', 36.0)):5.1f}(bit={decision.get('E_bit', 0)})  "
         f"U={float(decision.get('U', 15.0)):5.1f}(bit={decision.get('U_bit', 0)})  "
         f"I={float(decision.get('I', 40.0)):5.1f}(bit={decision.get('I_bit', 0)})",
         (0, 255, 0), 16, True),
        (f">>> 基准 E={runtime.decision_fusion.rules.E_BASELINE:.0f} "
         f"U={runtime.decision_fusion.rules.U_BASELINE:.0f} "
         f"I={runtime.decision_fusion.rules.I_BASELINE:.0f}  阈值(上/下) "
         f"E={runtime.decision_fusion.rules.E_HYSTERESIS_UP:.1f}/"
         f"{runtime.decision_fusion.rules.E_HYSTERESIS_DOWN:.1f} "
         f"U={runtime.decision_fusion.rules.U_HYSTERESIS_UP:.1f}/"
         f"{runtime.decision_fusion.rules.U_HYSTERESIS_DOWN:.1f} "
         f"I={runtime.decision_fusion.rules.I_HYSTERESIS_UP:.1f}/"
         f"{runtime.decision_fusion.rules.I_HYSTERESIS_DOWN:.1f}",
         (180, 180, 180), 13, False),
        (f">>> 已播放 {float(decision.get('duration_so_far', 0.0)):.1f}s",
         (150, 255, 150), 14, False),
    ]

    lines.extend(_relationship_lines(relationship))
    for dim in ("E", "U", "I"):
        lines.extend([
            (f"{dim} 氛围: {_safe_text(_reason_line(decision, dim, 'ambient'), 92)}",
             (150, 200, 255), 14, False),
            (f"{dim} 事件: {_safe_text(_reason_line(decision, dim, 'impulse'), 92)}",
             (255, 220, 150), 14, False),
        ])

    lines = [
        (text, color, min(font_size, 14) if not emphasis else min(font_size, 16), emphasis)
        for text, color, font_size, emphasis in lines
    ]
    line_height = 20
    panel_height = 8 + len(lines) * line_height
    overlay = frame.copy()
    cv2.rectangle(
        overlay, (0, 0), (min(PANEL_WIDTH, frame.shape[1]), min(panel_height, frame.shape[0])),
        (0, 0, 0), -1,
    )
    cv2.addWeighted(overlay, 0.58, frame, 0.42, 0, frame)
    _draw_unicode_text_lines(frame, lines, line_height=line_height)

    if decision.get("M") == "SAFETY_OVERRIDE":
        cv2.putText(
            frame, "!! SAFETY_OVERRIDE !!", (10, panel_height + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
        )


def _start_local_runtime():
    runtime.decision_fusion = LocalDecisionFusion()
    runtime.publish_fused_result(runtime.decision_fusion.snapshot())
    runtime.local_gesture_runtime.start()
    if os.environ.get("BOMB_OFFLINE_AUDIO_WARMUP", "1").lower() not in {
        "0", "false", "no", "off"
    }:
        print("预加载本地 SenseVoice、BGE、DeepFace备用模型；云端健康时BGE不推理...")
        runtime.warmup_offline_audio_models()
    threading.Thread(target=runtime.local_decision_loop, daemon=True).start()

    if os.environ.get("BOMB_TACTILE_ENABLED", "1").lower() not in {
        "0", "false", "no", "off"
    }:
        runtime.tactile_runtime = runtime.TactileRuntime(
            on_state=runtime.handle_tactile_state,
            on_status=runtime.handle_tactile_status,
        )
        runtime.tactile_runtime.start()
        runtime.tactile_status = "connecting"

    if os.environ.get("BOMB_CLOUD_ENABLED", "1").lower() in {"1", "true", "yes", "on"}:
        threading.Thread(target=runtime.start_ws_thread, daemon=True).start()


def main():
    _start_local_runtime()
    microphone = MicrophoneRuntime(
        sample_rate=int(os.environ.get("BOMB_MIC_SAMPLE_RATE", "16000")),
        block_ms=int(os.environ.get("BOMB_MIC_BLOCK_MS", "100")),
    )
    microphone.start()

    camera_index = int(os.environ.get("BOMB_CAMERA_INDEX", "0"))
    capture = cv2.VideoCapture(camera_index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(os.environ.get("BOMB_CAMERA_WIDTH", "1280")))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(os.environ.get("BOMB_CAMERA_HEIGHT", "720")))
    if not capture.isOpened():
        microphone.close()
        raise RuntimeError(f"摄像头打不开，请检查权限或 BOMB_CAMERA_INDEX={camera_index}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    print("OpenCV本地窗口已启动；按 q 或 Esc 退出。")
    previous_frame_at = time.monotonic()
    smoothed_fps = 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("摄像头读取失败，1秒后重试...")
                time.sleep(1.0)
                continue
            now = time.monotonic()
            instantaneous_fps = 1.0 / max(1e-6, now - previous_frame_at)
            previous_frame_at = now
            smoothed_fps = instantaneous_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instantaneous_fps

            runtime.video_callback(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            snapshot = runtime.decision_fusion.snapshot()
            _draw_panel(frame, snapshot, microphone.status, smoothed_fps)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在退出...")
    finally:
        microphone.close()
        if runtime.tactile_runtime is not None:
            runtime.tactile_runtime.stop()
        runtime.local_gesture_runtime.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
