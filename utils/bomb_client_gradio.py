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

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CACHE_DIR = os.path.join(PROJECT_DIR, "model_cache")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

os.environ["TRANSFORMERS_CACHE"] = MODEL_CACHE_DIR
os.environ["HF_HOME"] = MODEL_CACHE_DIR
os.environ["MODELSCOPE_CACHE"] = MODEL_CACHE_DIR
os.environ["FUNASR_CACHE_DIR"] = MODEL_CACHE_DIR

SERVER_URL = "wss://uu1073577-afb3-221ff2db.westd.seetacloud.com:8443/ws"

latest_frame = None
latest_audio_data = {"text": "", "emotion": "", "keyword": "", "intent": ""}
frame_lock = threading.Lock()
audio_lock = threading.Lock()
ws_connected = False
frame_id = 0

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
    
    if os.path.exists(temp_path): os.remove(temp_path)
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
    question_keywords = ["吗", "呢", "什么", "怎么", "哪里", "哪个", "谁", "几"]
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
        intent = "environmental_play"
    
    return {"text": text, "keyword": keyword, "intent": intent, "emotion": emotion}

async def send_frames():
    global ws_connected, frame_id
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
                    await asyncio.sleep(3)
                    
                    frame_id += 1
                    frame = None
                    speech_data = {"text": "", "emotion": "", "keyword": "", "intent": ""}
                    
                    with frame_lock:
                        if latest_frame is not None:
                            frame = latest_frame.copy()
                    
                    with audio_lock:
                        if latest_audio_data["text"]:
                            speech_data = latest_audio_data.copy()
                            latest_audio_data["text"] = ""
                    
                    if frame is None and not speech_data["text"]:
                        continue
                    
                    message = {}
                    
                    if frame is not None:
                        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        img_base64 = base64.b64encode(buffer).decode('utf-8')
                        message["image"] = img_base64
                    else:
                        print(f"[发送] 帧 #{frame_id} - 仅语音")
                    
                    if speech_data["text"]:
                        message["speech_text"] = speech_data["text"]
                        if speech_data.get("emotion"):
                            message["speech_emotion"] = speech_data["emotion"]
                        if speech_data.get("keyword"):
                            message["keyword"] = speech_data["keyword"]
                        if speech_data.get("intent"):
                            message["intent"] = speech_data["intent"]
                    
                    try:
                        await asyncio.wait_for(
                            ws.send(json.dumps(message)),
                            timeout=5.0
                        )
                        
                        response_raw = await asyncio.wait_for(
                            ws.recv(),
                            timeout=30.0
                        )
                        response = json.loads(response_raw)
                        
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
    global latest_frame
    if img is None:
        return
    with frame_lock:
        latest_frame = img

audio_buffer = []
audio_start_time = None

def audio_callback(audio):
    global latest_audio_data, audio_buffer, audio_start_time
    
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
            
            text = transcribe_with_funasr(full_audio, sample_rate)
            
            if text:
                speech_data = analyze_speech(text)
                with audio_lock:
                    latest_audio_data = speech_data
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
    print(f"启动邦布实时客户端...")
    print(f"服务器地址: {SERVER_URL}")
    print(f"模型缓存目录: {MODEL_CACHE_DIR}")
    print(f"语音引擎: FunASR (paraformer-zh)")
    print(f"支持: 图像+语音 / 仅图像 / 仅语音")
    
    threading.Thread(target=start_ws_thread, daemon=True).start()
    
    with gr.Blocks(title="邦布实时客户端") as demo:
        gr.Markdown("# 📷🎤 邦布实时客户端")
        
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
                    show_label=True,
                    type="numpy",
                    format="wav"
                )
        
        status_output = gr.Textbox(
            label="状态",
            value="等待连接...",
            interactive=False
        )
        
        speech_output = gr.Textbox(
            label="语音转写",
            value="",
            interactive=False
        )
        
        keyword_output = gr.Textbox(
            label="关键词",
            value="",
            interactive=False
        )
        
        video_input.stream(video_callback, inputs=[video_input])
        audio_input.stream(audio_callback, inputs=[audio_input])
        
        def update_status():
            while True:
                time.sleep(0.5)
                if ws_connected:
                    if latest_frame is not None:
                        status_output.value = "✅ 已连接，正在检测..."
                    else:
                        status_output.value = "✅ 已连接，等待摄像头帧..."
                else:
                    status_output.value = "🔄 连接中..."
                
                with audio_lock:
                    if latest_audio_data["text"]:
                        speech_output.value = latest_audio_data["text"]
                        keyword_output.value = latest_audio_data["keyword"]
        
        threading.Thread(target=update_status, daemon=True).start()
        
        demo.launch(
            server_name="127.0.0.1",
            server_port=7861,
            debug=False
        )

if __name__ == "__main__":
    main()