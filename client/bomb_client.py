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
from primary_user_cropper import PrimaryUserCropper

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
    "wss://uu1073577-rxs0-97fca3f0.westd.seetacloud.com:8443/ws",
)

latest_frame = None
latest_audio_data = {"text": "", "emotion": "", "keyword": "", "intent": ""}
latest_transcript_display = ""
latest_keyword_display = ""
latest_result_display = "等待首次推理..."
latest_timing_display = "等待首次推理..."
frame_lock = threading.Lock()
audio_lock = threading.Lock()
ws_connected = False
frame_id = 0
primary_user_cropper = PrimaryUserCropper(YOLO_MODEL_PATH)
FRAME_SEND_INTERVAL_SECONDS = 3.0
CAMERA_STALE_AFTER_SECONDS = FRAME_SEND_INTERVAL_SECONDS * 2
latest_frame_timestamp = 0.0
latest_vision_mode = "no_camera"
latest_person_detected = False
latest_preprocess_ms = 0.0
latest_audio_asr_ms = 0.0

# 时序滑动窗口：缓存最近3帧，用于动态手势识别
frame_history = deque(maxlen=3)
history_lock = threading.Lock()

_funasr_model = None

def init_funasr():
    global _funasr_model
    if _funasr_model is None:
        print("Loading FunASR model...")
        from funasr import AutoModel
        _funasr_model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
            punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
            model_revision="v2.0.4",
            cache_dir=MODEL_CACHE_DIR,
            disable_update=True
        )
        print("✅ FunASR loaded")

def transcribe_with_funasr(audio_data, sample_rate):
    if audio_data.dtype == np.float32:
        audio_data = (audio_data * 32767).astype(np.int16)
    elif audio_data.dtype == np.float64:
        audio_data = (audio_data * 32767).astype(np.int16)
    
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        temp_path = f.name
    
    import wave
    with wave.open(temp_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())
    
    try:
        init_funasr()
        result = _funasr_model.generate(input=temp_path)
        text = result[0]["text"] if result and len(result) > 0 else ""
    except Exception as e:
        text = ""
        print(f"[语音错误] {e}")
    
    if os.path.exists(temp_path):
        os.remove(temp_path)
    return text.strip()

def analyze_speech(text):
    keyword = ""
    intent = "unknown"
    emotion = ""
    
    keywords_list = ["邦布", "伊艾斯"]
    for kw in keywords_list:
        if kw in text:
            keyword = kw
            break
    
    greeting_keywords = ["你好", "嗨", "哈喽", "早上好", "下午好", "晚上好", "晚安", "嗨嗨"]
    praise_keywords = ["真棒", "厉害", "漂亮", "可爱", "好棒", "牛", "赞", "优秀"]
    question_keywords = ["吗", "怎么", "什么", "怎么", "哪里", "哪个", "谁", "几"]
    command_keywords = ["过来", "过去", "看", "听", "做", "拿", "放", "跳", "舞", "唱歌", "停", "别动"]
    goodbye_keywords = ["再见", "拜拜", "下次见", "走了", "回见"]
    comfort_keywords = ["难过", "伤心", "哭", "不开心", "安慰", "抱抱"]
    teasing_keywords = ["哈哈", "笑死", "好玩", "逗你", "开玩笑"]
    
    if keyword:
        intent = "greeting"
    elif any(kw in text for kw in greeting_keywords):
        intent = "greeting"
    elif any(kw in text for kw in praise_keywords):
        intent = "praise"
    elif any(kw in text for kw in question_keywords):
        intent = "question"
    elif any(kw in text for kw in command_keywords):
        intent = "command"
    elif any(kw in text for kw in goodbye_keywords):
        intent = "goodbye"
    elif any(kw in text for kw in comfort_keywords):
        intent = "comfort_seeking"
    elif any(kw in text for kw in teasing_keywords):
        intent = "teasing"
    elif text:
        # Unknown speech is not automatically ambient sound. The server/VLM
        # can still determine from semantics whether it addresses the robot.
        intent = "unknown"
    
    return {"text": text, "keyword": keyword, "intent": intent, "emotion": emotion}

async def send_frames():
    global ws_connected, frame_id, latest_frame, latest_result_display, latest_timing_display
    reconnect_delay = 1
    max_reconnect_delay = 30
    
    while True:
        try:
            async with websockets.connect(
                SERVER_URL,
                ping_interval=10,
                ping_timeout=30,
                close_timeout=10
            ) as ws:
                ws_connected = True
                reconnect_delay = 1
                print("✅ WebSocket 连接成功！")
                
                while True:
                    await asyncio.sleep(FRAME_SEND_INTERVAL_SECONDS)
                    
                    frame_id += 1
                    current_frame = None
                    history_frames_base64 = []
                    now = time.monotonic()
                    vision_context = {
                        "camera_active": False,
                        "visual_mode": "no_camera",
                        "person_detected": False,
                        "frame_age_seconds": None,
                    }
                    speech_data = {"text": "", "emotion": "", "keyword": "", "intent": ""}
                    encode_start = time.perf_counter()
                    
                    # 读取当前帧 + 时序历史帧
                    with frame_lock, history_lock:
                        frame_age = now - latest_frame_timestamp if latest_frame_timestamp else None
                        camera_active = frame_age is not None and frame_age <= CAMERA_STALE_AFTER_SECONDS
                        if camera_active and latest_frame is not None:
                            current_frame = latest_frame.copy()
                            vision_context = {
                                "camera_active": True,
                                "visual_mode": latest_vision_mode,
                                "person_detected": latest_person_detected,
                                "frame_age_seconds": round(frame_age, 3),
                            }
                        elif latest_frame is not None:
                            latest_frame = None
                            frame_history.clear()
                        # 当前帧已经单独放在 image 中，历史序列不能重复包含它。
                        # 人物动作保留2张过去帧；环境全景只需1张过去帧，避免视觉token超限。
                        history_limit = 2 if latest_vision_mode == "primary_user_crop" else 1
                        eligible_history = [
                            (captured_at, frame)
                            for captured_at, frame in frame_history
                            if now - captured_at <= CAMERA_STALE_AFTER_SECONDS
                            and captured_at < latest_frame_timestamp
                        ][-history_limit:]
                        for captured_at, f in eligible_history:
                            _, buf = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 75])
                            b64 = base64.b64encode(buf).decode("utf-8")
                            history_frames_base64.append(b64)
                    
                    # 读取语音
                    with audio_lock:
                        if latest_audio_data["text"]:
                            speech_data = latest_audio_data.copy()
                            latest_audio_data["text"] = ""
                    
                    if current_frame is None and not speech_data["text"]:
                        continue
                    
                    message = {}
                    message["vision_context"] = vision_context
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
                    if speech_data["text"]:
                        message["speech_text"] = speech_data["text"]
                        if speech_data.get("emotion"):
                            message["speech_emotion"] = speech_data["emotion"]
                        if speech_data.get("keyword"):
                            message["keyword"] = speech_data["keyword"]
                        if speech_data.get("intent"):
                            message["intent"] = speech_data["intent"]

                    encode_cost = (time.perf_counter() - encode_start) * 1000
                    
                    try:
                        request_start = time.perf_counter()
                        await asyncio.wait_for(
                            ws.send(json.dumps(message)),
                            timeout=5.0
                        )
                        
                        response_raw = await asyncio.wait_for(
                            ws.recv(),
                            timeout=30.0
                        )
                        response = json.loads(response_raw)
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
                        latest_result_display = json.dumps(response, ensure_ascii=False, indent=2)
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
                            if "delta_E" in response:
                                print(f"[服务器返回] 动作: {response['action']} | delta_E={response['delta_E']} delta_U={response['delta_U']} delta_I={response['delta_I']}")
                            else:
                                print(f"[服务器返回] 动作: {response['action']} | E={response['E']} U={response['U']} I={response['I']}")
                        else:
                            print(f"[服务器返回] {response}")
                    
                    except asyncio.TimeoutError:
                        print("⏱️ 请求超时，正在重连...")
                        break
                    except websockets.exceptions.ConnectionClosed:
                        print("🔌 连接已断开")
                        break
        
        except Exception as e:
            print(f"❌ WebSocket 连接失败: {e}")
            ws_connected = False
            
            await asyncio.sleep(reconnect_delay)
            reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)

def video_callback(img):
    global latest_frame, latest_frame_timestamp, latest_vision_mode, latest_person_detected
    global latest_preprocess_ms
    if img is None:
        return
    preprocess_start = time.perf_counter()
    try:
        # gr.Image supplies RGB; OpenCV, YOLO numpy input and JPEG encoding use BGR.
        frame_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        crop_result = primary_user_cropper.crop(frame_bgr)
    except Exception as exc:
        print(f"[YOLO error] {exc}")
        return
    latest_preprocess_ms = (time.perf_counter() - preprocess_start) * 1000
    captured_at = time.monotonic()
    person_detected = crop_result.image is not None
    output_frame = crop_result.image if person_detected else frame_bgr
    visual_mode = "primary_user_crop" if person_detected else "environment_scene"
    with frame_lock, history_lock:
        if latest_vision_mode != visual_mode:
            frame_history.clear()
        latest_frame = output_frame.copy()
        latest_frame_timestamp = captured_at
        latest_vision_mode = visual_mode
        latest_person_detected = person_detected
        # 推入时序滑动窗口，自动淘汰最早帧，最多存3帧
        frame_history.append((captured_at, output_frame.copy()))

audio_buffer = []
audio_start_time = None

def audio_callback(audio):
    global latest_audio_data, latest_transcript_display, latest_keyword_display
    global audio_buffer, audio_start_time, latest_audio_asr_ms
    
    if audio is None:
        return
    
    sample_rate, data = audio
    
    audio_buffer.append(data)
    if audio_start_time is None:
        audio_start_time = time.time()
    
    current_time = time.time()
    if current_time - audio_start_time >= 3.0:
        try:
            full_audio = np.concatenate(audio_buffer)
            
            asr_start = time.perf_counter()
            text = transcribe_with_funasr(full_audio, sample_rate)
            latest_audio_asr_ms = (time.perf_counter() - asr_start) * 1000
            
            if text:
                speech_data = analyze_speech(text)
                with audio_lock:
                    latest_audio_data = speech_data
                    latest_transcript_display = speech_data["text"]
                    latest_keyword_display = speech_data["keyword"]
                print(f"[语音] {text} | 关键词={speech_data['keyword']} | 意图={speech_data['intent']}")
            else:
                with audio_lock:
                    latest_audio_data = {"text": "", "emotion": "", "keyword": "", "intent": ""}
            
        except Exception as e:
            print(f"[语音错误] {e}")
        
        audio_buffer = []
        audio_start_time = None

def start_ws_thread():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(send_frames())

def main():
    print(f"启动邦布实时客户端（时序3帧动态手势版）...")
    print(f"服务器地址: {SERVER_URL}")
    print(f"模型缓存目录: {MODEL_CACHE_DIR}")
    print(f"语音引擎: FunASR (paraformer-zh)")
    print(f"支持: 图像时序3帧+语音 / 仅图像 / 仅语音")
    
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
                status = "✅ 已连接，时序帧采集中..." if latest_frame is not None else "✅ 已连接，等待摄像头帧..."
            else:
                status = "🔄 重连服务器中..."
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
        
        demo.launch(
            server_name="127.0.0.1",
            server_port=int(os.environ.get("BOMB_CLIENT_PORT", "7861")),
            debug=False
        )

if __name__ == "__main__":
    main()
