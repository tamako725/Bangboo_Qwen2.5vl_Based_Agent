import sys
import json
import base64
import time
import numpy as np
import asyncio
import websockets
import threading
import gradio as gr
import cv2
import os
import tempfile
import warnings
from collections import deque
from cloud_resilience import CloudResilienceState
from cloud_speech_gate import EyeContactDuringSpeechGate
from decision_fusion import LocalDecisionFusion
from head_pose_stabilizer import HeadPoseStabilizer, JsonHeadPoseProvider
from json_compat import dumps as json_dumps
from local_gesture_runtime import LocalGestureRuntime
from primary_user_cropper import PrimaryUserCropper
from speech_processor import SpeechProcessor, warmup_offline_audio_models
from tactile_runtime import TactileRuntime

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CACHE_DIR = os.path.join(PROJECT_DIR, "model_cache")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
YOLO_MODEL_PATH = os.path.join(MODEL_CACHE_DIR, "yolov8n.pt")

os.environ["TRANSFORMERS_CACHE"] = MODEL_CACHE_DIR
os.environ["HF_HOME"] = MODEL_CACHE_DIR
os.environ["MODELSCOPE_CACHE"] = MODEL_CACHE_DIR
os.environ["FUNASR_CACHE_DIR"] = MODEL_CACHE_DIR

SERVER_URL = os.environ.get(
    "BOMB_SERVER_URL",
    "wss://uu1083020-eeac-8c6f4038.weste.seetacloud.com:8443/ws",
)

latest_frame = None
pending_speech_events = deque()
latest_transcript_display = ""
latest_keyword_display = ""
latest_result_display = "等待首次推理..."
latest_timing_display = "等待首次推理..."
tactile_status = "disabled"
frame_lock = threading.Lock()
audio_lock = threading.Lock()
ws_connected = False
cloud_status = "local_only"
cloud_retry_at = 0.0
frame_id = 0
primary_user_cropper = PrimaryUserCropper(YOLO_MODEL_PATH)
local_gesture_runtime = LocalGestureRuntime()
head_pose_stabilizer = HeadPoseStabilizer.from_environment()
HEAD_POSE_FILE = os.environ.get("BOMB_HEAD_POSE_FILE", "").strip()
head_pose_provider = (
    JsonHeadPoseProvider(
        HEAD_POSE_FILE,
        max_age_seconds=float(os.environ.get("BOMB_HEAD_POSE_MAX_AGE_SECONDS", "0.25")),
        angles_in_degrees=os.environ.get("BOMB_HEAD_POSE_RADIANS", "0").lower()
        not in {"1", "true", "yes", "on"},
    )
    if HEAD_POSE_FILE else None
)
speech_processor = SpeechProcessor(
    min_rms=int(os.environ.get("BOMB_VAD_MIN_RMS", "1200")),
    end_silence_ms=int(os.environ.get("BOMB_VAD_END_SILENCE_MS", "400")),
    min_voiced_ms=int(os.environ.get("BOMB_VAD_MIN_VOICED_MS", "500")),
)
cloud_speech_gate = EyeContactDuringSpeechGate()
FRAME_SEND_INTERVAL_SECONDS = float(os.environ.get("BOMB_SEND_INTERVAL_SECONDS", "0.7"))
CLOUD_RETRY_INTERVAL_SECONDS = float(os.environ.get("BOMB_CLOUD_RETRY_SECONDS", "120"))
CLOUD_CONNECT_TIMEOUT_SECONDS = float(os.environ.get("BOMB_CLOUD_CONNECT_TIMEOUT_SECONDS", "3"))
CLOUD_SEND_TIMEOUT_SECONDS = float(os.environ.get("BOMB_CLOUD_SEND_TIMEOUT_SECONDS", "2"))
CLOUD_RESPONSE_TIMEOUT_SECONDS = float(os.environ.get("BOMB_CLOUD_RESPONSE_TIMEOUT_SECONDS", "5"))
CLOUD_SPEECH_MAX_AGE_SECONDS = float(os.environ.get("BOMB_CLOUD_SPEECH_MAX_AGE_SECONDS", "10"))
CAMERA_STALE_AFTER_SECONDS = 3.0
latest_frame_timestamp = 0.0
latest_vision_mode = "no_camera"
latest_person_detected = False
latest_vision_state = {}
latest_crop_box = None
latest_head_pose = None
previous_head_pose = None
camera_motion_hold_until = 0.0
latest_preprocess_ms = 0.0
latest_audio_asr_ms = 0.0
latest_speech_detected = False
decision_fusion = None
tactile_runtime = None

MAX_FRAME_WIDTH = 640
MAX_FRAME_HEIGHT = 480

def resize_frame(frame):
    h, w = frame.shape[:2]
    if w <= MAX_FRAME_WIDTH and h <= MAX_FRAME_HEIGHT:
        return frame
    scale = min(MAX_FRAME_WIDTH / w, MAX_FRAME_HEIGHT / h)
    target_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)

# 时序滑动窗口：缓存最近3帧，用于动态手势识别
frame_history = deque(maxlen=3)
history_lock = threading.Lock()


def prepare_stabilized_history_frame(sample, current_pose, current_crop_box,
                                     current_visual_mode):
    """Align one historical raw frame to the current head orientation."""
    if (
        current_pose is None
        or sample["pose"] is None
        or sample["visual_mode"] != current_visual_mode
    ):
        return sample["output"].copy(), False

    aligned, valid_mask, _ = head_pose_stabilizer.warp(
        sample["raw"], sample["pose"], current_pose
    )
    if current_visual_mode == "primary_user_crop" and current_crop_box is not None:
        x1, y1, x2, y2 = current_crop_box
        aligned = aligned[y1:y2, x1:x2]
        valid_mask = valid_mask[y1:y2, x1:x2]
    if aligned.size == 0 or valid_mask.size == 0:
        return None, False
    valid_ratio = float(np.count_nonzero(valid_mask)) / valid_mask.size
    if valid_ratio < head_pose_stabilizer.min_valid_ratio:
        return None, False
    return resize_frame(aligned), True


def publish_fused_result(snapshot):
    global latest_result_display
    latest_result_display = json_dumps(snapshot, ensure_ascii=False, indent=2)


def cloud_model_healthy():
    return bool(decision_fusion is not None and decision_fusion.is_cloud_available())


def cloud_retry_seconds(now=None):
    """Seconds until the next background cloud probe, for the OpenCV status line."""
    now = time.monotonic() if now is None else float(now)
    if ws_connected or cloud_status in {"probing", "verifying", "enhanced"}:
        return 0
    return max(0, int(np.ceil(cloud_retry_at - now)))


def handoff_speech_to_local(speech_data, reason="cloud_unavailable"):
    """Enrich one cloud-prepared ASR sentence and hand it to offline rules."""
    if (
        decision_fusion is None
        or not speech_data
        or not speech_data.get("text")
        or speech_data.get("_local_semantics_applied")
    ):
        return None
    local_result = speech_processor.enrich_with_local_semantics(speech_data)
    if local_result.get("semantic_intent") == "command_stop":
        snapshot = decision_fusion.accept_command_stop(local_result)
    else:
        snapshot = decision_fusion.accept_audio_state(local_result)
    publish_fused_result(snapshot)
    print(
        f"[云端转本地] {reason}，已对本句补做本地语义并交给规则引擎: "
        f"{local_result['text']} | 意图={local_result.get('semantic_intent', 'unknown')}"
    )
    return local_result


def local_decision_loop():
    """Advance the Mac rule engine independently of cloud and Gradio timers."""
    interval = max(0.02, float(os.environ.get("BOMB_LOCAL_TICK_SECONDS", "0.1")))
    while True:
        if decision_fusion is not None:
            publish_fused_result(decision_fusion.tick())
        time.sleep(interval)


def handle_tactile_state(touch_state=None, physical_state=None):
    if decision_fusion is None:
        return
    snapshot = decision_fusion.accept_local_state(
        touch_state=touch_state,
        physical_state=physical_state,
    )
    publish_fused_result(snapshot)
    fused = snapshot["fused_decision"]
    if touch_state:
        print(
            f"[本地触觉] {touch_state['touch_area']}_{touch_state['touch_type']} -> "
            f"{fused['action_code']} ({fused['action_name']})"
        )
    if physical_state and (
        physical_state.get("fall_detected")
        or physical_state.get("physical_state") in ("being_carried", "shaking")
    ):
        print(
            f"[本地物理状态] {physical_state['physical_state']} -> "
            f"{fused['action_code']} ({fused['action_name']})"
        )


def handle_tactile_status(status):
    global tactile_status
    tactile_status = status
    if status.startswith("connected:"):
        print(f"✅ 触觉串口已连接: {status.split(':', 1)[1]}")
    else:
        print(f"⚠️ 触觉串口: {status}")



async def send_frames():
    global ws_connected, cloud_status, frame_id, latest_frame
    global latest_result_display, latest_timing_display
    global cloud_retry_at
    resilience = CloudResilienceState(CLOUD_RETRY_INTERVAL_SECONDS)
    
    while True:
        inflight_speech_data = None
        now = time.monotonic()
        if not resilience.should_probe(now):
            await asyncio.sleep(min(1.0, resilience.seconds_until_probe(now)))
            continue
        resilience.probing()
        cloud_status = "probing"
        cloud_retry_at = 0.0
        try:
            async with websockets.connect(
                SERVER_URL,
                open_timeout=CLOUD_CONNECT_TIMEOUT_SECONDS,
                ping_interval=10,
                ping_timeout=10,
                close_timeout=2,
            ) as ws:
                ws_connected = True
                cloud_retry_at = 0.0
                resilience.connected(time.monotonic())
                cloud_status = "verifying"
                print("✅ 云端连接已建立，等待首次有效推理确认模型健康")
                next_cycle_at = time.monotonic()
                while True:
                    # Pace request starts at 0.7s rather than sleeping 0.7s
                    # after each response. Requests remain strictly sequential:
                    # if one inference exceeds the interval, the next cycle
                    # begins immediately after that response without piling up.
                    await asyncio.sleep(max(0.0, next_cycle_at - time.monotonic()))
                    cycle_started_at = time.monotonic()
                    next_cycle_at = cycle_started_at + FRAME_SEND_INTERVAL_SECONDS
                    
                    frame_id += 1
                    current_frame = None
                    history_frames = []
                    history_samples = []
                    history_frames_base64 = []
                    current_pose = None
                    current_crop_box = None
                    now = time.monotonic()
                    vision_context = {
                        "camera_active": False,
                        "visual_mode": "no_camera",
                        "person_detected": False,
                        "frame_age_seconds": None,
                    }
                    speech_data = {
                        "text": "", "emotion": "", "keyword": "", "intent": "",
                        "_eye_contact_during_utterance": False,
                    }
                    speech_detected = False
                    encode_start = time.perf_counter()
                    
                    # 读取当前帧 + 时序历史帧
                    with frame_lock, history_lock:
                        frame_age = now - latest_frame_timestamp if latest_frame_timestamp else None
                        camera_active = frame_age is not None and frame_age <= CAMERA_STALE_AFTER_SECONDS
                        if camera_active and latest_frame is not None:
                            current_frame = latest_frame.copy()
                            current_pose = latest_head_pose
                            current_crop_box = latest_crop_box
                            vision_context = {
                                **latest_vision_state,
                                "camera_active": True,
                                "visual_mode": latest_vision_mode,
                                "person_detected": latest_person_detected,
                                "frame_age_seconds": round(frame_age, 3),
                            }
                        elif latest_frame is not None:
                            latest_frame = None
                            frame_history.clear()
                        primary_user_active = bool(
                            camera_active
                            and current_frame is not None
                            and vision_context.get("primary_user_detected", False)
                            and vision_context.get("visual_mode") == "primary_user_crop"
                        )
                        if not primary_user_active:
                            history_samples = []
                        else:
                            # 大模型只接收主用户人体框：当前帧之外最多补两张历史裁剪帧。
                            history_samples = [
                                sample
                                for sample in frame_history
                                if now - sample["captured_at"] <= CAMERA_STALE_AFTER_SECONDS
                                and sample["captured_at"] < latest_frame_timestamp
                                and sample["visual_mode"] == "primary_user_crop"
                            ][-2:]

                    if not primary_user_active:
                        # 语音事件发生时没有主用户，不允许稍后在另一位主用户出现后补发。
                        with audio_lock:
                            pending_speech_events.clear()
                        continue

                    # Frames are already transport-sized. Encode outside the locks so
                    # camera callbacks are not blocked by JPEG/Base64 work.
                    stabilized_count = 0
                    for sample in history_samples:
                        history_frame, stabilized = prepare_stabilized_history_frame(
                            sample, current_pose, current_crop_box,
                            vision_context["visual_mode"],
                        )
                        if history_frame is not None:
                            history_frames.append(history_frame)
                            stabilized_count += int(stabilized)
                    vision_context["history_stabilized"] = stabilized_count > 0
                    vision_context["stabilized_history_count"] = stabilized_count
                    for history_frame in history_frames:
                        _, buf = cv2.imencode(
                            '.jpg', history_frame, [cv2.IMWRITE_JPEG_QUALITY, 75]
                        )
                        b64 = base64.b64encode(buf).decode("utf-8")
                        history_frames_base64.append(b64)
                    
                    # 读取语音
                    with audio_lock:
                        speech_detected = latest_speech_detected
                        while pending_speech_events:
                            event_age = now - pending_speech_events[0].get("_captured_at", now)
                            if event_age <= CLOUD_SPEECH_MAX_AGE_SECONDS:
                                break
                            pending_speech_events.popleft()
                        if pending_speech_events:
                            speech_data = dict(pending_speech_events.popleft())
                            speech_data.pop("_captured_at", None)
                    
                    if current_frame is None and not speech_data["text"] and not speech_detected:
                        continue
                    
                    message = {}
                    message["vision_context"] = vision_context
                    if decision_fusion is not None:
                        decision_state = decision_fusion.snapshot()["fused_decision"]
                        message.update({
                            "prev_E": decision_state["E"],
                            "prev_U": decision_state["U"],
                            "prev_I": decision_state["I"],
                        })
                    # 当前主图像
                    if current_frame is not None:
                        _, buffer = cv2.imencode('.jpg', current_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        img_base64 = base64.b64encode(buffer).decode('utf-8')
                        message["image"] = img_base64
                        sent_h, sent_w = current_frame.shape[:2]
                        print(
                            f"[发送图像] frame_id={frame_id} mode={vision_context['visual_mode']} "
                            f"person={vision_context['person_detected']} size={sent_w}x{sent_h}"
                        )
                        # 携带时序历史帧（前2帧）
                        if len(history_frames_base64) > 0:
                            message["image_history"] = history_frames_base64
                    
                    # 语音字段
                    message["speech_detected"] = speech_detected
                    if speech_data["text"]:
                        message["speech_text"] = speech_data["text"]
                        message["speech_eye_contact_during_utterance"] = bool(
                            speech_data.get("_eye_contact_during_utterance", False)
                        )
                        if speech_data.get("emotion"):
                            message["speech_emotion"] = speech_data["emotion"]
                        if speech_data.get("keyword"):
                            message["keyword"] = speech_data["keyword"]
                        if speech_data.get("intent"):
                            message["intent"] = speech_data["intent"]

                    encode_cost = (time.perf_counter() - encode_start) * 1000
                    
                    try:
                        inflight_speech_data = (
                            dict(speech_data) if speech_data.get("text") else None
                        )
                        request_start = time.perf_counter()
                        await asyncio.wait_for(
                            ws.send(json_dumps(message)),
                            timeout=CLOUD_SEND_TIMEOUT_SECONDS,
                        )
                        
                        response_raw = await asyncio.wait_for(
                            ws.recv(),
                            timeout=CLOUD_RESPONSE_TIMEOUT_SECONDS,
                        )
                        response = json.loads(response_raw)
                        if response.get("error"):
                            raise RuntimeError(response["error"])
                        round_trip_cost = (time.perf_counter() - request_start) * 1000
                        server_timing = response.get("timing", {})
                        server_total = float(server_timing.get("server_total_ms", 0.0))
                        timing = {
                            "client_yolo_preprocess_ms": round(latest_preprocess_ms, 2),
                            "client_audio_asr_ms": round(latest_audio_asr_ms, 2),
                            "client_encode_ms": round(encode_cost, 2),
                            **server_timing,
                            "estimated_network_ms": round(max(0.0, round_trip_cost - server_total), 2),
                            "round_trip_ms": round(round_trip_cost, 2),
                        }
                        response["timing"] = timing
                        if decision_fusion is not None:
                            publish_fused_result(
                                decision_fusion.accept_qwen(
                                    response,
                                    audio_state=speech_data if speech_data.get("text") else None,
                                )
                            )
                            cloud_status = "enhanced"
                        else:
                            latest_result_display = json_dumps(
                                response, ensure_ascii=False, indent=2
                            )
                            cloud_status = "enhanced"
                        inflight_speech_data = None
                        latest_timing_display = (
                            f"1. YOLO人物检测/裁剪: {timing['client_yolo_preprocess_ms']:.2f} ms\n"
                            f"2. FunASR语音感知（最近一次）: {timing['client_audio_asr_ms']:.2f} ms\n"
                            f"3. JPEG编码与请求组装: {timing['client_encode_ms']:.2f} ms\n"
                            f"4. 云端图片解码/落盘: {timing.get('server_decode_ms', 0):.2f} ms\n"
                            f"5. Qwen3-VL多模态感知: {timing.get('perception_inference_ms', 0):.2f} ms\n"
                            f"6. 规则决策与结果组装: {timing.get('decision_postprocess_ms', 0):.2f} ms\n"
                            f"7. 估算网络传输与代理开销: {timing['estimated_network_ms']:.2f} ms\n"
                            f"端到端请求往返: {timing['round_trip_ms']:.2f} ms"
                        )
                        
                        if "action" in response:
                            # 当前云端只负责scene/M/语言与手势语义，不再返回
                            # E/U/I或delta_E/U/I；EUI由本地离线规则计算。
                            print(
                                f"[服务器返回] 动作: {response['action']} | "
                                f"scene_cue={response.get('scene_cue', 'unclear_scene')} | "
                                f"speech_intent={response.get('speech_intent', 'none')} | "
                                f"gesture_type={response.get('gesture_type', 'none')}"
                            )
                        else:
                            print(f"[服务器返回] {response}")
                    
                    except asyncio.TimeoutError:
                        raise ConnectionError("云端增强请求超时")
                    except websockets.exceptions.ConnectionClosed as exc:
                        raise ConnectionError(f"云端增强连接断开: {exc}") from exc
        
        except Exception as e:
            ws_connected = False
            resilience.failed(time.monotonic(), e)
            cloud_status = "local_only"
            cloud_retry_at = time.monotonic() + CLOUD_RETRY_INTERVAL_SECONDS
            if decision_fusion is not None:
                publish_fused_result(decision_fusion.set_cloud_available(False))
            if inflight_speech_data is not None:
                handoff_speech_to_local(inflight_speech_data, reason=type(e).__name__)
                inflight_speech_data = None
            print(
                f"⚠️ 云端增强不可用，Mac 本地链无缝接管；"
                f"{CLOUD_RETRY_INTERVAL_SECONDS:.0f}秒后后台重试: {e}"
            )

def video_callback(img):
    global latest_frame, latest_frame_timestamp, latest_vision_mode, latest_person_detected
    global latest_preprocess_ms, latest_vision_state
    global latest_crop_box, latest_head_pose, previous_head_pose
    global camera_motion_hold_until
    if img is None:
        return
    preprocess_start = time.perf_counter()
    captured_at = time.monotonic()
    try:
        # gr.Image supplies RGB; OpenCV, YOLO numpy input and JPEG encoding use BGR.
        frame_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        head_pose = head_pose_provider.read(captured_at) if head_pose_provider else None
        camera_motion_homography = None
        camera_motion_detected = head_pose_stabilizer.is_moving(previous_head_pose, head_pose)
        if camera_motion_detected:
            camera_motion_hold_until = captured_at + float(
                os.environ.get("BOMB_HEAD_MOTION_SETTLE_SECONDS", "0.3")
            )
        camera_moving = captured_at < camera_motion_hold_until
        if previous_head_pose is not None and head_pose is not None:
            height, width = frame_bgr.shape[:2]
            camera_motion_homography = head_pose_stabilizer.homography(
                previous_head_pose, head_pose, width, height
            )
        crop_result = primary_user_cropper.crop(
            frame_bgr,
            now=captured_at,
            camera_motion_homography=camera_motion_homography,
            camera_moving=camera_moving,
        )
        previous_head_pose = head_pose
    except Exception as exc:
        print(f"[YOLO error] {exc}")
        return
    latest_preprocess_ms = (time.perf_counter() - preprocess_start) * 1000
    person_detected = crop_result.image is not None
    vision_state = crop_result.vision_state or {
        "person_present": person_detected,
        "primary_user_detected": person_detected,
        "distance_trend": "unknown",
        "distance_level": "unknown",
        "interesting_event": False,
    }
    gesture_frame = crop_result.image if crop_result.image is not None else None
    crop_area_ratio = 1.0
    if crop_result.bbox is not None:
        bx1, by1, bx2, by2 = crop_result.bbox
        frame_height, frame_width = frame_bgr.shape[:2]
        crop_area_ratio = (
            max(0, bx2 - bx1) * max(0, by2 - by1)
            / float(frame_width * frame_height)
        )
    local_gesture_runtime.submit(
        gesture_frame, captured_at, face_area_scale=crop_area_ratio
    )
    gesture_state = local_gesture_runtime.latest(captured_at)
    observed_face_area_ratio = float(
        gesture_state.get("primary_user_face_area_ratio", 0.0) or 0.0
    )
    if observed_face_area_ratio > 0:
        vision_state["primary_user_face_area_ratio"] = observed_face_area_ratio
    vision_state = {
        **vision_state,
        "hand_gesture": gesture_state.get("hand_gesture", "none"),
        "hand_gesture_score": gesture_state.get("hand_gesture_score", 0.0),
        "command_stop_gesture": bool(gesture_state.get("command_stop_gesture", False)),
        "face_detected": bool(gesture_state.get("face_detected", False)),
        "face_emotion": gesture_state.get("face_emotion", "unknown"),
        "eye_contact": bool(gesture_state.get("eye_contact", False)),
        "face_head_pose": gesture_state.get("face_head_pose"),
        "_face_embedding": gesture_state.get("_face_embedding"),
        "_face_crop_bgr": gesture_state.get("_face_crop_bgr"),
    }
    public_vision_state = {
        key: value for key, value in vision_state.items() if not key.startswith("_")
    }
    cloud_speech_gate.observe_vision(
        primary_user_detected=vision_state.get("primary_user_detected", False),
        eye_contact=vision_state.get("eye_contact", False),
    )
    output_frame = crop_result.image if person_detected else frame_bgr
    output_frame = resize_frame(output_frame)
    visual_mode = "primary_user_crop" if person_detected else "environment_scene"
    with frame_lock, history_lock:
        if latest_vision_mode != visual_mode:
            frame_history.clear()
        latest_frame = output_frame.copy()
        latest_crop_box = crop_result.bbox
        latest_head_pose = head_pose
        latest_frame_timestamp = captured_at
        latest_vision_mode = visual_mode
        latest_person_detected = person_detected
        latest_vision_state = public_vision_state
        # 推入时序滑动窗口，自动淘汰最早帧，最多存3帧
        frame_history.append({
            "captured_at": captured_at,
            "output": output_frame.copy(),
            "raw": frame_bgr.copy(),
            "pose": head_pose,
            "crop_box": crop_result.bbox,
            "visual_mode": visual_mode,
        })
    if decision_fusion is not None:
        publish_fused_result(
            decision_fusion.accept_vision_state(vision_state, now=captured_at)
        )

def audio_callback(audio):
    global latest_transcript_display, latest_keyword_display
    global latest_speech_detected, latest_audio_asr_ms
    
    if audio is None:
        return
    
    sample_rate, data = audio
    
    detected = speech_processor.process_audio_chunk(sample_rate, data)
    vision_snapshot = latest_vision_state
    completed_cloud_eligibility = cloud_speech_gate.observe_speech(
        detected,
        primary_user_detected=vision_snapshot.get("primary_user_detected", False),
        eye_contact=vision_snapshot.get("eye_contact", False),
    )
    audio_observation = speech_processor.consume_audio_observation()
    if decision_fusion is not None:
        decision_fusion.accept_audio_observation(audio_observation)
    with audio_lock:
        was_detected = latest_speech_detected
        latest_speech_detected = detected

    if detected and not was_detected:
        print("[VAD] 检测到近场语音，开始累积整句")
    elif was_detected and not detected:
        print("[VAD] 句末静音达到阈值，触发整句 ASR")

    # This is normally a no-op. ASR runs only after the VAD state machine has
    # observed enough trailing silence to emit a complete utterance event.
    asr_start = time.perf_counter()
    use_local_semantics = not cloud_model_healthy()
    result = speech_processor.check_and_extract_completed_sentence(
        local_semantics_enabled=use_local_semantics
    )
    if result:
        asr_cost = (time.perf_counter() - asr_start) * 1000
        with audio_lock:
            if completed_cloud_eligibility is True:
                pending_speech_events.append({
                    **result,
                    "_captured_at": time.monotonic(),
                    "_eye_contact_during_utterance": True,
                })
            latest_audio_asr_ms = asr_cost
            latest_transcript_display = result["text"]
            latest_keyword_display = result["keyword"]
        if completed_cloud_eligibility is not True:
            print("[云端语音门控] 本句录制期间未检测到与主用户对视，不传输ASR文本")
        if decision_fusion is not None and result.get("semantic_intent") == "command_stop":
            # Safety stop remains local even while Qwen owns ordinary speech.
            snapshot = decision_fusion.accept_command_stop(result)
            publish_fused_result(snapshot)
            fused = snapshot["fused_decision"]
            print(
                f"[本地停止指令] {result['text']} -> "
                f"{fused['action_code']} ({fused['action_name']})"
            )
        elif decision_fusion is not None and result.get("_local_semantics_applied"):
            snapshot = decision_fusion.accept_audio_state(result)
            publish_fused_result(snapshot)
        elif decision_fusion is not None:
            print("[云端语义接管] 本句跳过本地规则意图/BGE与本地ASR-EUI事件")
        print(f"[语音整句] {result['text']} | 关键词={result['keyword']} | 意图={result['intent']}")

def start_ws_thread():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(send_frames())

def main():
    global decision_fusion, tactile_runtime, tactile_status
    print(f"启动邦布实时客户端（时序3帧动态手势版）...")
    print(f"服务器地址: {SERVER_URL}")
    print(f"模型缓存目录: {MODEL_CACHE_DIR}")
    print("语音引擎: SenseVoice持续提供ASR；BGE/文本规则仅在云端不可用时推理")
    print(
        f"VAD: min_rms={speech_processor.min_rms:.0f}, "
        f"end_silence={speech_processor.end_silence_frames * speech_processor.frame_duration_ms}ms, "
        f"send_interval={FRAME_SEND_INTERVAL_SECONDS:.1f}s"
    )
    print(f"支持: 图像时序3帧+语音+本地触觉 / 仅图像 / 仅语音 / 仅触觉")

    try:
        decision_fusion = LocalDecisionFusion()
        publish_fused_result(decision_fusion.snapshot())
        print(f"✅ Mac 本地规则主链已启动: {decision_fusion.rules.__file__}")
    except Exception as exc:
        raise RuntimeError(f"Mac 本地规则主链启动失败，拒绝退化为云端单点依赖: {exc}") from exc

    local_gesture_runtime.start()
    print(f"本地视觉感知子进程（手势/Pose/Face/表情）: {local_gesture_runtime.status}")
    if os.environ.get("BOMB_OFFLINE_AUDIO_WARMUP", "1").lower() not in {
        "0", "false", "no", "off"
    }:
        print("预加载本地 SenseVoice 与 BGE 备用模型（云端健康时BGE不推理）...")
        warmup_offline_audio_models()
        print("✅ 本地语音与意图模型加载完成")
    threading.Thread(target=local_decision_loop, daemon=True).start()

    tactile_enabled = os.environ.get("BOMB_TACTILE_ENABLED", "1").lower() not in {
        "0", "false", "no", "off"
    }
    if tactile_enabled:
        try:
            tactile_runtime = TactileRuntime(
                on_state=handle_tactile_state,
                on_status=handle_tactile_status,
            )
            tactile_runtime.start()
            tactile_status = "connecting"
            print("✅ 本地触觉融合已启动（触觉/IMU不会发送给Qwen3）")
            if not tactile_runtime.imu_enabled:
                print("IMU融合默认关闭；修复line_d_dev.py回归用例后可设置 BOMB_IMU_ENABLED=1")
        except Exception as exc:
            tactile_status = f"error:{type(exc).__name__}:{exc}"
            print(f"⚠️ 本地触觉融合启动失败，图像/语音仍可运行: {exc}")
    else:
        print("本地触觉融合已通过 BOMB_TACTILE_ENABLED=0 关闭")
    
    threading.Thread(target=start_ws_thread, daemon=True).start()
    
    with gr.Blocks(title="邦布实时客户端") as demo:
        gr.Markdown("# 📷🎤 邦布实时客户端（时序动态识别版）")
        
        with gr.Row():
            with gr.Column():
                video_input = gr.Image(
                    label="摄像头",
                    sources=["webcam"],
                    streaming=True,
                    show_label=True,
                    type="numpy",
                    width=640,
                    height=480
                )
            with gr.Column():
                audio_input = gr.Audio(
                    label="麦克风",
                    sources=["microphone"],
                    streaming=True,
                    type="numpy",
                    format="wav"
                )
        
        status_output = gr.Textbox(
            label="连接状态",
            value="等待连接...",
            interactive=False
        )
        
        speech_output = gr.Textbox(
            label="语音转写",
            value="",
            interactive=False
        )
        
        keyword_output = gr.Textbox(
            label="检测关键词",
            value="",
            interactive=False
        )

        result_output = gr.Textbox(
            label="最近模型结果",
            value="等待首次推理...",
            lines=8,
            interactive=False
        )

        timing_output = gr.Textbox(
            label="阶段耗时",
            value="等待首次推理...",
            lines=8,
            interactive=False
        )
        
        video_input.stream(video_callback, inputs=[video_input])
        audio_input.stream(audio_callback, inputs=[audio_input])
        
        def read_ui_state():
            if ws_connected:
                status = "✅ Mac本地运行中，云端增强可用"
            else:
                status = "✅ Mac本地运行中"
            status = (
                f"{status} | 云端={cloud_status} | 触觉={tactile_status} "
                f"| 手势={local_gesture_runtime.status}"
            )
            with audio_lock:
                transcript = latest_transcript_display
                detected_keyword = latest_keyword_display
            return status, transcript, detected_keyword, latest_result_display, latest_timing_display

        ui_timer = gr.Timer(0.5)
        ui_timer.tick(
            fn=read_ui_state,
            outputs=[status_output, speech_output, keyword_output, result_output, timing_output],
            show_progress="hidden",
            queue=False,
        )
        
        try:
            demo.launch(
                server_name="127.0.0.1",
                server_port=int(os.environ.get("BOMB_CLIENT_PORT", "7861")),
                debug=False
            )
        finally:
            local_gesture_runtime.close()
            if tactile_runtime is not None:
                tactile_runtime.stop()

if __name__ == "__main__":
    main()
