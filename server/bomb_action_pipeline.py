import os
import sys
import json
import re
import numpy as np
from PIL import Image

def load_model(model_name="Qwen2.5-VL-7B-Instruct"):
    print(f"Loading {model_name} model...")
    sys.stdout.flush()
    
    model_path = f"/root/autodl-tmp/models/Qwen/{model_name}"
    
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
    import torch
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True
    )
    
    print("Model loaded!")
    sys.stdout.flush()
    return model, processor

def load_system_prompt():
    prompt_path = "/root/autodl-tmp/utils/bomb_action_system_prompt.txt"
    if os.path.exists(prompt_path):
        with open(prompt_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

def build_prompt(system_prompt, prev_E, prev_U, prev_I, speech_text="", speech_emotion="", keyword="", intent=""):
    user_input = {
        "speech_text": speech_text,
        "speech_emotion": speech_emotion,
        "keyword": keyword,
        "intent": intent,
        "image_description": "图像中显示人类正在进行活动，请根据图像内容判断动作类型",
        "prev_E": prev_E,
        "prev_U": prev_U,
        "prev_I": prev_I
    }
    return f"{system_prompt}\n\n用户输入：{json.dumps(user_input, ensure_ascii=False)}"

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
        parsed.setdefault("confidence", 0.8)
        return parsed
    except (json.JSONDecodeError, TypeError):
        action_match = re.search(r'M[1-4]', response)
        delta_E_match = re.search(r'delta_E\s*[=:]\s*(-?\d+)', response)
        delta_U_match = re.search(r'delta_U\s*[=:]\s*(-?\d+)', response)
        delta_I_match = re.search(r'delta_I\s*[=:]\s*(-?\d+)', response)
        
        if action_match:
            return {
                "action_class": action_match.group(),
                "delta_E": int(delta_E_match.group(1)) if delta_E_match else 0,
                "delta_U": int(delta_U_match.group(1)) if delta_U_match else 0,
                "delta_I": int(delta_I_match.group(1)) if delta_I_match else 0,
                "confidence": 0.5,
                "reason": "正则匹配提取"
            }
        return None

def run_inference(model, processor, image, prompt):
    import torch
    from qwen_vl_utils import process_vision_info
    
    if image is not None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(model.device)
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text],
            padding=True,
            return_tensors="pt"
        ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.3,
            top_p=0.9,
            do_sample=True
        )
    
    generated_ids_trimmed = outputs[:, inputs.input_ids.shape[1]:]
    response = processor.decode(generated_ids_trimmed[0], skip_special_tokens=True)
    
    return response

def process_image(frame):
    if isinstance(frame, np.ndarray):
        image = Image.fromarray(frame).convert('RGB')
    elif isinstance(frame, Image.Image):
        image = frame.convert('RGB')
    else:
        image = Image.open(frame).convert('RGB')
    return image

_model = None
_processor = None
_system_prompt = None

def initialize(model_name="Qwen2.5-VL-7B-Instruct"):
    global _model, _processor, _system_prompt
    _model, _processor = load_model(model_name)
    _system_prompt = load_system_prompt()

def run_bomb_pipeline(frame, prev_E=35, prev_U=15, prev_I=40, speech_text="", speech_emotion="", keyword="", intent=""):
    global _model, _processor, _system_prompt
    
    if _model is None:
        initialize()
    
    image = process_image(frame) if frame is not None else None
    prompt = build_prompt(_system_prompt, prev_E, prev_U, prev_I, speech_text, speech_emotion, keyword, intent)
    response = run_inference(_model, _processor, image, prompt)
    parsed = clean_response(response)
    
    return parsed