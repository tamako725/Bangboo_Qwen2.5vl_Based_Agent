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

SERVER_URL = "wss://uu1073577-b2e1-8c299762.westc.seetacloud.com:8443/ws"

latest_frame = None
frame_lock = threading.Lock()
ws_connected = False

async def send_frames():
    global ws_connected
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
                    
                    with frame_lock:
                        if latest_frame is None:
                            continue
                        frame = latest_frame.copy()
                    
                    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    
                    try:
                        await asyncio.wait_for(
                            ws.send(json.dumps({"image": img_base64})),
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

frame_count = 0
last_print_time = 0

def video_callback(img):
    global latest_frame, frame_count, last_print_time
    if img is None:
        return
    with frame_lock:
        latest_frame = img
    
    frame_count += 1
    current_time = time.time()
    if current_time - last_print_time >= 1.0:
        last_print_time = current_time
        if isinstance(img, np.ndarray):
            print(f"[抓帧] 帧 #{frame_count}: shape={img.shape}, dtype={img.dtype}")
        else:
            print(f"[抓帧] 帧 #{frame_count}: type={type(img)}")

def start_ws_thread():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(send_frames())

def main():
    print(f"启动邦布实时客户端...")
    print(f"服务器地址: {SERVER_URL}")
    
    threading.Thread(target=start_ws_thread, daemon=True).start()
    
    with gr.Blocks(title="邦布实时客户端") as demo:
        gr.Markdown("# 📷 邦布实时客户端")
        
        video_input = gr.Image(
            label="摄像头",
            sources=["webcam"],
            streaming=True,
            show_label=True,
            type="numpy",
            width=640,
            height=480
        )
        
        status_output = gr.Textbox(
            label="状态",
            value="等待连接...",
            interactive=False
        )
        
        video_input.stream(video_callback, inputs=[video_input])
        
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
        
        threading.Thread(target=update_status, daemon=True).start()
        
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            debug=False
        )

if __name__ == "__main__":
    main()
