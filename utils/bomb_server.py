import sys
import json
import base64
import cv2
import numpy as np
import asyncio
import tempfile
import os
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, '/root/autodl-tmp/utils')

from bomb_action_pipeline_vllm import initialize, run_bomb_pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_ready = False
executor = ThreadPoolExecutor(max_workers=1)

async def load_model_in_background():
    global model_ready
    
    def init_sync():
        initialize("Qwen2.5-VL-7B-Instruct", "/root/autodl-tmp/models/Qwen")
    
    await asyncio.get_event_loop().run_in_executor(executor, init_sync)
    model_ready = True
    print("✅ 模型加载完成，服务就绪！")

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(load_model_in_background())
    print("服务已启动，模型正在后台加载...")

@app.get("/health")
async def health_check():
    return {"status": "ok" if model_ready else "loading"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print(f"客户端已连接: {websocket.client.host}")
    
    if not model_ready:
        await websocket.send_json({"error": "模型加载中，请稍后重试"})
        return
    
    try:
        while True:
            data = await websocket.receive_json()
            
            frame = None
            temp_path = None
            
            if "image" in data:
                img_base64 = data["image"]
                img_data = base64.b64decode(img_base64)
                np_arr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                
                target_width, target_height = 640, 480
                h, w = frame.shape[:2]
                if w > target_width or h > target_height:
                    scale = min(target_width / w, target_height / h)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                
                os.makedirs("/root/autodl-tmp/imagej/temp", exist_ok=True)
                temp_path = os.path.join("/root/autodl-tmp/imagej/temp", f"temp_{hash(img_base64) % 1000000}.jpg")
                cv2.imwrite(temp_path, frame)
            
            speech_text = data.get("speech_text", "")
            speech_emotion = data.get("speech_emotion", "")
            keyword = data.get("keyword", "")
            intent = data.get("intent", "")
            
            VALID_INTENTS = {"greeting", "praise", "question", "command", "command_stop", 
                            "goodbye", "comfort_seeking", "emotional_disclosure", 
                            "touch_affection", "teasing", "environmental_play", "unknown"}
            if intent not in VALID_INTENTS:
                intent = "unknown"
            
            if speech_text:
                print(f"\n[语音输入] {speech_text}")
                if speech_emotion:
                    print(f"[语音情绪] {speech_emotion}")
                if keyword != "none" and keyword:
                    print(f"[关键词] {keyword}")
                if intent != "unknown" and intent:
                    print(f"[语义意图] {intent}")
            
            if frame is None and not speech_text:
                await websocket.send_json({"error": "没有图像和语音数据"})
                continue
            
            print(f"[推理] 图像={frame is not None} 语音={bool(speech_text)}")
            
            def run_inference_sync():
                return run_bomb_pipeline(
                    temp_path if temp_path else None, 
                    prev_E=35, 
                    prev_U=15, 
                    prev_I=40,
                    speech_text=speech_text,
                    speech_emotion=speech_emotion,
                    keyword=keyword,
                    intent=intent
                )
            
            result = await asyncio.get_event_loop().run_in_executor(executor, run_inference_sync)
            
            if os.path.exists(temp_path): os.remove(temp_path)
            
            if result:
                print(f"\n[模型输出] {result}")
                action_class = result.get("action_class", "未知")
                delta_E = result.get("delta_E", 0)
                delta_U = result.get("delta_U", 0)
                delta_I = result.get("delta_I", 0)
                confidence = result.get("confidence", 0.0)
                reason = result.get("reason", "")
                
                response = {
                    "action": action_class,
                    "delta_E": delta_E,
                    "delta_U": delta_U,
                    "delta_I": delta_I,
                    "confidence": confidence,
                    "reason": reason
                }
                print(f"[动作] {action_class} | delta_E={delta_E} delta_U={delta_U} delta_I={delta_I}")
            else:
                response = {"error": "模型推理失败"}
                print("[错误] 模型推理失败")
            
            await websocket.send_json(response)
    
    except WebSocketDisconnect:
        print("客户端断开连接")
    except Exception as e:
        print(f"连接错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import uvicorn
    print("启动邦布实时动作分析服务 (vLLM版)...")
    print("健康检查地址: http://116.172.94.26:6008/health")
    print("WebSocket地址: ws://116.172.94.26:6008/ws")
    uvicorn.run(app, host="0.0.0.0", port=6008, log_level="debug")