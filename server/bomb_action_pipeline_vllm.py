import os
import sys
import json
import re
import numpy as np
from PIL import Image
from vllm import LLM, SamplingParams

SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SERVER_DIR)

def load_system_prompt():
    prompt_path = os.environ.get("BOMB_SYSTEM_PROMPT", os.path.join(SERVER_DIR, "bomb_action_system_prompt.txt"))
    if os.path.exists(prompt_path):
        with open(prompt_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

def build_user_message(current_image_path, history_image_paths, prev_E, prev_U, prev_I,
                       speech_text="", speech_emotion="", keyword="", intent="",
                       vision_context=None):
    content = []
    
    # 先加载时序历史帧（时间更早），再加载当前帧（最新），时序顺序严格区分
    if history_image_paths and len(history_image_paths) > 0:
        content.append({"type": "text", "text": "【历史时序图像，按时间由早到晚排列】"})
        for hist_path in history_image_paths:
            content.append({"type": "image_url", "image_url": {"url": f"file://{hist_path}"}})
    
    if current_image_path:
        content.append({"type": "text", "text": "【当前最新图像】"})
        content.append({"type": "image_url", "image_url": {"url": f"file://{current_image_path}"}})
    
    user_input = {
        "speech_text": speech_text,
        "speech_emotion": speech_emotion,
        "keyword": keyword,
        "intent": intent,
        "vision_context": vision_context or {},
        "image_description": "图像可能是主用户裁剪或完整环境画面。先依据vision_context判断输入类型。任意单帧清楚看到面向机器人/镜头的手掌、明确指向或展示物体即可判定手势，不要求跨帧运动；时序图像主要用于识别相机或裁剪框造成的全局抖动，全局画面位移本身不是手势。",
        "prev_E": prev_E,
        "prev_U": prev_U,
        "prev_I": prev_I
    }
    
    content.append({"type": "text", "text": f"用户输入：{json.dumps(user_input, ensure_ascii=False)}"})
    
    return content

def clean_response(response):
    cleaned = response.strip()
    if cleaned.startswith('```json'):
        cleaned = cleaned[7:]
    elif cleaned.startswith('```'):
        cleaned = cleaned[3:]
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    
    first_brace = cleaned.find('{')
    if first_brace >= 0:
        cleaned = cleaned[first_brace:]
        
        brace_count = 0
        json_end = -1
        for i, char in enumerate(cleaned):
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_end = i + 1
                    break
        
        if json_end > 0:
            cleaned = cleaned[:json_end].strip()
    
    try:
        parsed = json.loads(cleaned)
        parsed.setdefault("scene_cue", "unclear_scene")
        parsed.setdefault("confidence", 0.8)
        return parsed
    except (json.JSONDecodeError, TypeError):
        action_match = re.search(r'M[1-4]', response)
        delta_E_match = re.search(r'delta_E\s*[=:]\s*(-?\d+)', response)
        delta_U_match = re.search(r'delta_U\s*[=:]\s*(-?\d+)', response)
        delta_I_match = re.search(r'delta_I\s*[=:]\s*(-?\d+)', response)
        
        if action_match:
            return {
                "scene_cue": "unclear_scene",
                "action_class": action_match.group(),
                "delta_E": int(delta_E_match.group(1)) if delta_E_match else 0,
                "delta_U": int(delta_U_match.group(1)) if delta_U_match else 0,
                "delta_I": int(delta_I_match.group(1)) if delta_I_match else 0,
                "confidence": 0.5,
                "reason": "正则匹配提取"
            }
        return None

def process_image(frame, temp_dir=None):
    temp_dir = temp_dir or os.environ.get("BOMB_TEMP_IMG_DIR", os.path.join(PROJECT_DIR, "runtime", "images", "temp"))
    os.makedirs(temp_dir, exist_ok=True)
    
    if isinstance(frame, np.float32):
        image = Image.fromarray(frame).convert('RGB')
    elif isinstance(frame, Image.Image):
        image = frame.convert('RGB')
    elif isinstance(frame, str) and os.path.exists(frame):
        return frame
    else:
        image = Image.open(frame).convert('RGB')
    
    temp_path = os.path.join(temp_dir, f"temp_{hash(frame) % 1000000}.jpg")
    image.save(temp_path)
    return temp_path

_llm = None
_system_prompt = None
_sampling_params = None
_image_dir = os.environ.get("BOMB_IMAGE_DIR", os.path.join(PROJECT_DIR, "runtime", "images"))

def initialize(model_name="Qwen3-VL-4B-Instruct", model_dir=None):
    global _llm, _system_prompt, _sampling_params
    
    print(f"Loading {model_name} model with vLLM...")
    sys.stdout.flush()
    
    model_dir = model_dir or os.environ.get("BOMB_MODEL_DIR", "/root/autodl-tmp/models/Qwen")
    model_path = os.path.join(model_dir, model_name)
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"模型目录不存在: {model_path}")
    # BF16 权重不能再指定 bitsandbytes；量化模型可通过环境变量显式开启。
    quantization = os.environ.get("BOMB_QUANTIZATION", "").strip() or None
    
    _llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        max_model_len=int(os.environ.get("BOMB_MAX_MODEL_LEN", "8192")),
        gpu_memory_utilization=float(os.environ.get("BOMB_GPU_MEMORY_UTILIZATION", "0.85")),
        swap_space=float(os.environ.get("BOMB_SWAP_SPACE_GB", "4")),
        mm_processor_cache_gb=float(os.environ.get("BOMB_MM_CACHE_GB", "2")),
        allowed_local_media_path=_image_dir,
        quantization=quantization,
        dtype=os.environ.get("BOMB_DTYPE", "bfloat16"),
        disable_log_stats=True,
    )
    
    _sampling_params = SamplingParams(
        temperature=0.3,
        max_tokens=128,
        top_p=0.9,
    )
    
    _system_prompt = load_system_prompt()
    
    print(f"Model loaded: {model_path} (dtype={os.environ.get('BOMB_DTYPE', 'bfloat16')}, quantization={quantization})")
    sys.stdout.flush()

def run_bomb_pipeline(current_frame_path, prev_E=35, prev_U=15, prev_I=40,
                      history_image_paths=None, speech_text="", speech_emotion="",
                      keyword="", intent="", vision_context=None):
    global _llm, _system_prompt, _sampling_params
    
    if _llm is None:
        initialize()
    
    history_image_paths = history_image_paths if history_image_paths is not None else []
    image_path = current_frame_path
    
    user_content = build_user_message(
        image_path, history_image_paths, prev_E, prev_U, prev_I,
        speech_text, speech_emotion, keyword, intent, vision_context,
    )
    
    messages = [
        {"role": "system", "content": _system_prompt},
        {"role": "user", "content": user_content}
    ]
    
    outputs = _llm.chat(messages, sampling_params=_sampling_params)
    response_text = outputs[0].outputs[0].text.strip()
    
    # 移除此处os.remove，统一由bomb_server批量清理，避免重复删文件报错
    parsed = clean_response(response_text)
    
    return parsed
