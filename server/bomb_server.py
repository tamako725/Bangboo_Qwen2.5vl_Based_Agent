import sys
import json
import base64
import cv2
import numpy as np
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SERVER_DIR)
sys.path.insert(0, SERVER_DIR)
from bomb_action_pipeline_vllm import initialize, run_bomb_pipeline
from server_runtime import InferenceMetrics, TestRecordWriter

# 全局常量
TEMP_IMG_DIR = os.environ.get("BOMB_TEMP_IMG_DIR", os.path.join(PROJECT_DIR, "runtime", "images", "temp"))
os.makedirs(TEMP_IMG_DIR, exist_ok=True)
# 测试数据持久化目录
RECORD_ROOT = os.environ.get("BOMB_RECORD_ROOT", os.path.join(PROJECT_DIR, "runtime", "test_record"))
os.makedirs(RECORD_ROOT, exist_ok=True)

DEFAULT_MODEL_PATH = os.environ.get(
    "BOMB_MODEL_PATH",
    os.path.join(
        os.environ.get("BOMB_MODEL_DIR", os.path.join(PROJECT_DIR, "models")),
        os.environ.get("BOMB_MODEL_NAME", "Qwen3-VL-4B-Instruct"),
    ),
)
MODEL_NAME = os.path.basename(os.path.normpath(DEFAULT_MODEL_PATH))
MODEL_DIR = os.path.dirname(os.path.normpath(DEFAULT_MODEL_PATH))
MODEL_RECORD_ROOT = os.path.join(RECORD_ROOT, MODEL_NAME.replace("/", "_"))
model_ready = False
executor = ThreadPoolExecutor(max_workers=1)
metrics = InferenceMetrics(MODEL_NAME, os.path.join(MODEL_RECORD_ROOT, "metrics.json"))
record_writer = TestRecordWriter(MODEL_RECORD_ROOT)


def configure_model(model_path):
    """Configure the model before uvicorn starts (CLI takes precedence)."""
    global MODEL_NAME, MODEL_DIR, MODEL_RECORD_ROOT, metrics, record_writer
    normalized = os.path.abspath(os.path.expanduser(model_path))
    MODEL_NAME = os.path.basename(os.path.normpath(normalized))
    MODEL_DIR = os.path.dirname(os.path.normpath(normalized))
    MODEL_RECORD_ROOT = os.path.join(RECORD_ROOT, MODEL_NAME.replace("/", "_"))
    metrics = InferenceMetrics(MODEL_NAME, os.path.join(MODEL_RECORD_ROOT, "metrics.json"))
    record_writer = TestRecordWriter(MODEL_RECORD_ROOT)

def init_sync():
    """同步初始化vLLM模型，放到线程池执行"""
    global model_ready
    initialize(MODEL_NAME, MODEL_DIR)
    model_ready = True
    print("✅ 模型加载完成，服务就绪！")

async def load_model_in_background():
    """后台异步加载模型"""
    await asyncio.get_event_loop().run_in_executor(executor, init_sync)

# 替换废弃 @app.on_event("startup")，使用标准 lifespan

import time
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动阶段
    asyncio.create_task(load_model_in_background())
    print("服务已启动，模型正在后台加载...")
    yield
    # 关闭阶段释放线程池
    executor.shutdown(wait=True)
    print("服务正常关闭，线程池已释放")

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    return {"status": "ok" if model_ready else "loading", "model": MODEL_NAME}

@app.get("/metrics")
async def inference_metrics():
    return metrics.summary()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_ip = websocket.client.host
    print(f"客户端已连接: {client_ip}")
    previous_person_detected = False
    previous_model_output = None

    if not model_ready:
        await websocket.send_json({"error": "模型加载中，请稍后重试"})
        return

    try:
        while True:
            data = await websocket.receive_json()
            round_start = time.perf_counter()
            decode_start = round_start
            frame = None
            current_temp_path = None
            temp_path_list = []  # 存储当前轮所有临时图片路径（当前帧+历史时序帧）

            # 1. 处理当前主图像
            if "image" in data:
                img_base64 = data["image"]
                img_data = base64.b64decode(img_base64)
                np_arr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                temp_filename = f"temp_{hash(img_base64) % 1000000}.jpg"
                temp_path = os.path.join(TEMP_IMG_DIR, temp_filename)
                cv2.imwrite(temp_path, frame)
                current_temp_path = temp_path
                temp_path_list.append(temp_path)

            # 2. 处理时序历史帧 image_history（新增动态手势时序输入）
            history_img_paths = []
            if "image_history" in data and isinstance(data["image_history"], list):
                for idx, hist_b64 in enumerate(data["image_history"]):
                    hist_data = base64.b64decode(hist_b64)
                    hist_np = np.frombuffer(hist_data, np.uint8)
                    hist_frame = cv2.imdecode(hist_np, cv2.IMREAD_COLOR)
                    if hist_frame is None:
                        continue
                    hist_filename = f"hist_{idx}_{hash(hist_b64) % 1000000}.jpg"
                    hist_temp_path = os.path.join(TEMP_IMG_DIR, hist_filename)
                    cv2.imwrite(hist_temp_path, hist_frame)
                    history_img_paths.append(hist_temp_path)
                    temp_path_list.append(hist_temp_path)

            decode_cost = (time.perf_counter() - decode_start) * 1000

            speech_text = data.get("speech_text", "")
            speech_emotion = data.get("speech_emotion", "")
            keyword = data.get("keyword", "")
            intent = data.get("intent", "")
            speech_detected = bool(data.get("speech_detected", False))
            speech_eye_contact_during_utterance = bool(
                data.get("speech_eye_contact_during_utterance", False)
            )
            if speech_text and not speech_eye_contact_during_utterance:
                print("[语音门控] 请求缺少录制期间对视凭据，忽略ASR文本")
                speech_text = ""
                speech_emotion = ""
                keyword = ""
                intent = "unknown"
            vision_context = data.get("vision_context", {})
            if not isinstance(vision_context, dict):
                vision_context = {}
            camera_active = bool(vision_context.get("camera_active", frame is not None))
            person_detected = bool(vision_context.get("person_detected", False))
            primary_user_detected = bool(
                vision_context.get("primary_user_detected", False)
            )
            if camera_active and person_detected and not previous_person_detected:
                visual_event = "user_appearing"
            elif camera_active and person_detected:
                visual_event = "person_present"
            elif camera_active:
                visual_event = "environment_observation"
            else:
                visual_event = "no_camera"
            if camera_active:
                previous_person_detected = person_detected
            vision_context = {
                **vision_context,
                "camera_active": camera_active,
                "person_detected": person_detected,
                "visual_event": visual_event,
            }

            def bounded_previous_state(name, default):
                try:
                    return max(0.0, min(100.0, float(data.get(name, default))))
                except (TypeError, ValueError):
                    return default

            prev_E = bounded_previous_state("prev_E", 35.0)
            prev_U = bounded_previous_state("prev_U", 15.0)
            prev_I = bounded_previous_state("prev_I", 40.0)

            VALID_INTENTS = {"greeting", "praise", "question", "command", "command_stop",
                            "goodbye", "comfort_seeking", "emotional_disclosure",
                            "touch_affection", "teasing", "verbal_abuse",
                            "environmental_play", "unknown"}
            if intent not in VALID_INTENTS:
                intent = "unknown"

            if speech_text:
                print(f"\n[语音输入] {speech_text}")
                if speech_emotion:
                    print(f"[语音情绪] {speech_emotion}")
                if keyword not in ("none", "", None):
                    print(f"[关键词] {keyword}")
                if intent != "unknown":
                    print(f"[语义意图] {intent}")

            if frame is None and not speech_text and not speech_detected and len(history_img_paths) == 0:
                await websocket.send_json({"error": "没有图像和语音数据"})
                continue

            if not camera_active or not primary_user_detected or frame is None:
                await websocket.send_json({"error": "大模型仅接受B线已确认的primary_user裁剪画面"})
                for temp_path in temp_path_list:
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                continue

            print(f"[推理] 图像={frame is not None} 历史时序帧={len(history_img_paths)} 语音检测={speech_detected} 语音文本={bool(speech_text)}")

            # 同步推理函数，传入时序历史帧列表
            def run_inference_sync():
                return run_bomb_pipeline(
                    current_frame_path=current_temp_path,
                    history_image_paths=history_img_paths,
                    prev_E=prev_E,
                    prev_U=prev_U,
                    prev_I=prev_I,
                    speech_text=speech_text,
                    speech_emotion=speech_emotion,
                    keyword=keyword,
                    intent=intent,
                    vision_context=vision_context,
                    previous_model_output=previous_model_output,
                )
            infer_start = time.perf_counter()
            try:
                result = await asyncio.get_event_loop().run_in_executor(executor, run_inference_sync)
            except Exception as infer_error:
                print(f"本轮模型推理失败（连接保持）：{infer_error}")
                await websocket.send_json({
                    "error": "模型推理失败",
                    "error_type": type(infer_error).__name__,
                    "detail": str(infer_error),
                })
                for temp_path in temp_path_list:
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                continue
            infer_cost = (time.perf_counter() - infer_start) * 1000
            decision_start = time.perf_counter()
            # A local stop intent is authoritative, and a visual stop detected
            # by Qwen must not be downgraded to ordinary user_speaking merely
            # because speech is present in the same request.
            if result and (
                intent == "command_stop"
                or result.get("scene_cue") == "command_stop"
            ):
                result.update({
                    "scene_cue": "command_stop", "action_class": "M4",
                    "speech_intent": "none",
                    "gesture_type": "none",
                })
            elif result and speech_text and (
                keyword not in ("none", "", None)
                or intent != "environmental_play"
            ):
                if result.get("scene_cue") not in {
                    "user_speaking_positive", "user_speaking_normal",
                    "user_speaking_negative",
                }:
                    result.update({
                        "scene_cue": "user_speaking_normal",
                        "action_class": "M2",
                        "speech_intent": "question",
                        "gesture_type": "none",
                    })
                else:
                    result["action_class"] = "M2"
            # 组装返回响应
            if result:
                print(f"\n[模型输出] {result}")
                action_class = result.get("action_class", "未知")
                speech_intent = result.get("speech_intent", "none")
                gesture_type = result.get("gesture_type", "none")

                response = {
                    "action": action_class,
                    "speech_intent": speech_intent,
                    "gesture_type": gesture_type,
                }
                if result.get("scene_cue"):
                    response["scene_cue"] = result["scene_cue"]
                print(f"[动作] {action_class} | speech_intent={speech_intent} | gesture_type={gesture_type}")
                # 每条WebSocket连接独立保留上一轮最终实际返回的大模型决策，
                # 下一轮与历史图像一起提供给模型判断是否为同一次持续交互。
                previous_model_output = {
                    "scene_cue": response.get("scene_cue", "unclear_scene"),
                    "action_class": action_class,
                    "speech_intent": speech_intent,
                    "gesture_type": gesture_type,
                }
            else:
                response = {"error": "模型推理失败"}
                print("[错误] 模型推理失败")

            decision_cost = (time.perf_counter() - decision_start) * 1000
            server_total_cost = (time.perf_counter() - round_start) * 1000
            response["timing"] = {
                "server_decode_ms": round(decode_cost, 2),
                "perception_inference_ms": round(infer_cost, 2),
                "decision_postprocess_ms": round(decision_cost, 2),
                "server_total_ms": round(server_total_cost, 2),
            }

            pre_record_cost = (time.perf_counter() - round_start) * 1000
            timing = {**response["timing"], "pre_record_total_ms": round(pre_record_cost, 2)}
            record_dir = None
            try:
                record_dir = record_writer.save(
                    data.copy(), temp_path_list.copy(), result or {}, timing, MODEL_NAME
                )
                print(f"📝 本轮测试数据已归档：{record_dir}")
            except Exception as err:
                print(f"保存测试数据异常，不影响主流程：{err}")

            await websocket.send_json(response)

            # 批量安全删除全部临时图片（当前帧+历史时序帧）
            for temp_path in temp_path_list:
                try:
                    os.remove(temp_path)
                except FileNotFoundError:
                    pass
                except Exception as e:
                    print(f"清理临时图片异常（不影响服务）: {str(e)}")
            total_cost = (time.perf_counter() - round_start) * 1000
            summary = metrics.add(infer_cost, total_cost)
            if record_dir:
                record_writer.finalize(
                    record_dir,
                    result or {},
                    {"inference_ms": round(infer_cost, 2), "total_interaction_ms": round(total_cost, 2)},
                    summary,
                    MODEL_NAME,
                )
            avg_ms = summary["inference_ms"]["avg"]
            print(f"⏱️ 本轮推理 {infer_cost:.2f} ms，总耗时 {total_cost:.2f} ms，累计平均推理 {avg_ms:.2f} ms")

    except WebSocketDisconnect:
        print(f"客户端 {client_ip} 断开连接")
    except Exception as e:
        print(f"连接错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser(description="邦布实时多模态动作分析服务")
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="模型完整路径；默认使用 Qwen3-VL-4B-Instruct",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6008)
    args = parser.parse_args()
    configure_model(args.model_path)
    print("启动邦布实时动作分析服务 (vLLM时序多帧版+耗时打印+图片保存修复)")
    print(f"模型路径: {os.path.join(MODEL_DIR, MODEL_NAME)}")
    print(f"测试记录: {MODEL_RECORD_ROOT}")
    print(f"健康检查地址: http://127.0.0.1:{args.port}/health")
    print(f"WebSocket地址: ws://127.0.0.1:{args.port}/ws")
    uvicorn.run(app, host=args.host, port=args.port, log_level="debug")
