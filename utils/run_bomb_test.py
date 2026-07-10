import os
import json
import random
import time
import shutil
import re
from collections import defaultdict


def sample_images(image_dir, num_samples=50):
    import subprocess
    cmd = f"find {image_dir} -type f \\( -name '*.jpg' -o -name '*.jpeg' -o -name '*.png' \\)"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    all_files = [f.strip() for f in result.stdout.split('\n') if f.strip()]

    print(f"Total images found: {len(all_files)}")

    num_to_sample = min(num_samples, len(all_files))
    sampled_files = random.sample(all_files, num_to_sample)

    sampled_images = [(os.path.basename(f).split('.')[0][:20], f) for f in sampled_files]

    print(f"\nSampled {len(sampled_images)} images")

    return sampled_images


def copy_sampled_images(sampled_images, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    copied_info = []
    for idx, (activity, filepath) in enumerate(sampled_images):
        filename = os.path.basename(filepath)
        new_filename = f"{idx:03d}_{activity}_{filename}"
        dest_path = os.path.join(target_dir, new_filename)
        shutil.copy(filepath, dest_path)
        copied_info.append({
            "index": idx,
            "activity": activity,
            "original_path": filepath,
            "copied_path": dest_path
        })
    return copied_info


# 【修改1：废弃原字符串拼接build_prompt，改为构造动态user文本内容，system统一外置复用】
def build_user_text(prev_E, prev_U, prev_I):
    user_input = json.dumps({
        "speech_text": "",
        "image_description": "请描述图片中人物正在做什么，然后判断邦布的行为通道M和情绪变化",
        "prev_E": prev_E,
        "prev_U": prev_U,
        "prev_I": prev_I
    }, ensure_ascii=False)
    return f"用户输入：{user_input}\n输出："


def validate_output(output, schema):
    errors = []
    if not isinstance(output, dict):
        errors.append("输出不是JSON对象")
        return False, errors

    required_fields = schema.get("required", [])
    for field in required_fields:
        if field not in output:
            errors.append(f"缺少必填字段: {field}")
        else:
            prop = schema["properties"].get(field, {})
            value = output[field]
            if prop.get("type") == "string":
                if not isinstance(value, str):
                    errors.append(f"{field} 应为字符串类型")
                if field == "action_class":
                    pattern = prop.get("pattern")
                    if pattern and not re.match(pattern, value):
                        errors.append(f"{field} 格式不正确，应为M[1-4]")
            elif prop.get("type") == "integer":
                if not isinstance(value, int):
                    errors.append(f"{field} 应为整数类型")
                else:
                    minimum = prop.get("minimum")
                    maximum = prop.get("maximum")
                    if minimum is not None and value < minimum:
                        errors.append(f"{field} 超出范围，最小值为{minimum}")
                    if maximum is not None and value > maximum:
                        errors.append(f"{field} 超出范围，最大值为{maximum}")

    return len(errors) == 0, errors


def run_test(model_name, model_path, system_prompt_path, schema_path, image_dir, output_dir, num_samples=50, generate_kwargs=None):
    os.makedirs(output_dir, exist_ok=True)

    if generate_kwargs is None:
        generate_kwargs = {}

    # 全局固定System Prompt，全程只加载一次，复用前缀缓存
    with open(system_prompt_path, 'r', encoding='utf-8') as f:
        global_system_text = f.read()

    with open(schema_path, 'r', encoding='utf-8') as f:
        output_schema = json.load(f)

    print(f"=== [{model_name}] Step 1: Sampling images ===")
    sampled_images = sample_images(image_dir, num_samples=num_samples)

    print(f"\n=== [{model_name}] Step 2: Copying sampled images ===")
    sampled_images_dir = os.path.join(output_dir, "sampled_images")
    copied_info = copy_sampled_images(sampled_images, sampled_images_dir)
    with open(os.path.join(output_dir, "sampled_images_info.json"), 'w', encoding='utf-8') as f:
        json.dump(copied_info, f, ensure_ascii=False, indent=2)
    print(f"Sampled images copied to: {sampled_images_dir}")

    print(f"\n=== [{model_name}] Step 3: Loading model ===")
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    from PIL import Image

    print(f"Loading {model_name} model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
        load_in_4bit=True
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    print(f"\n=== [{model_name}] Step 4: Running tests ===")
    results = []
    total_latency = 0
    valid_json_count = 0
    schema_valid_count = 0
    action_class_distribution = defaultdict(int)
    activity_action_distribution = defaultdict(lambda: defaultdict(int))

    copy_idx = 0
    for i, (activity, image_path) in enumerate(sampled_images):
        prev_E = random.randint(0, 4)
        prev_U = random.randint(0, 4)
        prev_I = random.randint(0, 4)

        print(f"\n=== [{model_name}] Test {i+1}/{len(sampled_images)} ===")
        print(f"Activity: {activity}")
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Previous E={prev_E}, U={prev_U}, I={prev_I}")

        # 仅生成动态变化的用户文本，system固定外置，对齐服务端消息结构
        user_text = build_user_text(prev_E, prev_U, prev_I)

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Failed to open image: {e}")
            continue

        start_time = time.time()
        # 【修改2：消息结构和服务端完全对齐：system角色 + user图文混合，支持前缀缓存复用】
        messages = [
            {"role": "system", "content": global_system_text},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_text}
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

        default_kwargs = {
            "max_new_tokens": 128,
            "temperature": 0.3,
            "top_p": 0.9,
            "do_sample": True
        }
        default_kwargs.update(generate_kwargs)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                **default_kwargs
            )

        generated_ids_trimmed = outputs[:, inputs.input_ids.shape[1]:]
        response = processor.decode(generated_ids_trimmed[0], skip_special_tokens=True)
        elapsed = time.time() - start_time
        total_latency += elapsed

        print(f"Response: {response}")
        print(f"Time: {elapsed:.2f}s")

        cleaned_response = response.strip()
        if cleaned_response.startswith('```json'):
            cleaned_response = cleaned_response[7:]
        elif cleaned_response.startswith('```'):
            cleaned_response = cleaned_response[3:]
        if cleaned_response.endswith('```'):
            cleaned_response = cleaned_response[:-3]
        cleaned_response = cleaned_response.strip()

        first_brace = cleaned_response.find('{')
        if first_brace >= 0:
            cleaned_response = cleaned_response[first_brace:]

            brace_count = 0
            json_end = -1
            for char_idx, char in enumerate(cleaned_response):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = char_idx + 1
                        break

            if json_end > 0:
                cleaned_response = cleaned_response[:json_end].strip()

        try:
            parsed = json.loads(cleaned_response)
            is_valid_json = True
        except (json.JSONDecodeError, TypeError):
            parsed = None
            is_valid_json = False

        if not is_valid_json:
            action_match = re.search(r'M[1-4]', response)
            delta_E_match = re.search(r'delta_E\s*[=:]\s*(-?\d+)', response)
            delta_U_match = re.search(r'delta_U\s*[=:]\s*(-?\d+)', response)
            delta_I_match = re.search(r'delta_I\s*[=:]\s*(-?\d+)', response)

            if action_match:
                parsed = {
                    "action_class": action_match.group(),
                    "delta_E": int(delta_E_match.group(1)) if delta_E_match else 0,
                    "delta_U": int(delta_U_match.group(1)) if delta_U_match else 0,
                    "delta_I": int(delta_I_match.group(1)) if delta_I_match else 0
                }
                is_valid_json = True

        schema_valid = False
        validation_errors = []
        if is_valid_json:
            schema_valid, validation_errors = validate_output(parsed, output_schema)

        if is_valid_json:
            valid_json_count += 1
        if schema_valid:
            schema_valid_count += 1
            action_class = parsed.get("action_class", "")
            action_class_distribution[action_class] += 1
            activity_action_distribution[activity][action_class] += 1

        result = {
            "id": f"TEST_{i+1:03d}",
            "activity": activity,
            "image_path": image_path,
            "copied_path": copied_info[copy_idx]["copied_path"],
            "speech_text": "",
            "prev_E": prev_E,
            "prev_U": prev_U,
            "prev_I": prev_I,
            "raw_response": response,
            "is_valid_json": is_valid_json,
            "is_schema_valid": schema_valid,
            "validation_errors": validation_errors,
            "parsed_output": parsed,
            "latency": elapsed
        }
        results.append(result)
        copy_idx += 1

    print(f"\n=== [{model_name}] Test Complete ===")
    print(f"Total: {len(results)}")
    print(f"Valid JSON: {valid_json_count}")
    print(f"Invalid JSON: {len(results) - valid_json_count}")
    print(f"Schema Valid: {schema_valid_count}")
    print(f"Schema Invalid: {len(results) - schema_valid_count}")
    print(f"Avg latency: {total_latency / len(results):.2f}s")

    stats = {
        "model": model_name,
        "total": len(results),
        "valid_json": valid_json_count,
        "invalid_json": len(results) - valid_json_count,
        "schema_valid": schema_valid_count,
        "schema_invalid": len(results) - schema_valid_count,
        "avg_latency": total_latency / len(results),
        "action_class_distribution": dict(action_class_distribution),
        "activity_action_distribution": {k: dict(v) for k, v in activity_action_distribution.items()}
    }

    with open(os.path.join(output_dir, "test_results.json"), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(os.path.join(output_dir, "test_stats.json"), 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"Results saved to: {output_dir}")

    del model
    del processor
    torch.cuda.empty_cache()


def main():
    schema_path = "/root/autodl-tmp/utils/bomb_action_output_schema.json"
    image_dir = "/root/autodl-tmp/data/imn"
    output_base_dir = "/root/autodl-tmp/test_results_imn"

    models = [
        {
            "name": "Qwen2.5-VL-7B-Instruct",
            "path": "/root/autodl-tmp/models/Qwen/Qwen2.5-VL-7B-Instruct",
            "output_dir": os.path.join(output_base_dir, "Qwen2.5-VL-7B-Instruct"),
            "prompt_path": "/root/autodl-tmp/utils/bomb_action_system_prompt.txt",
            "generate_kwargs": {}
        },
        {
            "name": "Qwen2.5-VL-3B-Instruct",
            "path": "/root/autodl-tmp/models/Qwen/Qwen2___5-VL-3B-Instruct",
            "output_dir": os.path.join(output_base_dir, "Qwen2.5-VL-3B-Instruct"),
            "prompt_path": "/root/autodl-tmp/utils/bomb_action_system_prompt_3b.txt",
            "generate_kwargs": {
                "max_new_tokens": 64,
                "temperature": 0.1,
                "do_sample": False,
                "repetition_penalty": 1.1
            }
        }
    ]

    for model_info in models:
        if os.path.exists(model_info["path"]):
            run_test(
                model_name=model_info["name"],
                model_path=model_info["path"],
                system_prompt_path=model_info["prompt_path"],
                schema_path=schema_path,
                image_dir=image_dir,
                output_dir=model_info["output_dir"],
                num_samples=50,
                generate_kwargs=model_info["generate_kwargs"]
            )
        else:
            print(f"Model {model_info['name']} not found at {model_info['path']}, skipping...")


if __name__ == "__main__":
    main()