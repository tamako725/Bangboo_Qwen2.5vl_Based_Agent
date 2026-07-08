import os
import time
import json
from PIL import Image
import torch
from vllm import LLM, SamplingParams

def run_benchmark():
    model_path = "/root/autodl-tmp/models/Qwen/Qwen2___5-VL-3B-Instruct"
    image_dir = "/root/autodl-tmp/imagej"
    num_runs = 20

    image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]
    print(f"Found {len(image_files)} images (low resolution):")
    for f in image_files:
        img_path = os.path.join(image_dir, f)
        img = Image.open(img_path)
        print(f"  - {f}: {img.size}, {os.path.getsize(img_path)/1024/1024:.2f} MB")

    test_prompt = "请描述这张图片的主要内容。"

    print(f"\nLoading model: {model_path}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Quantization: bitsandbytes 4-bit")

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.8,
        trust_remote_code=True,
        swap_space=4,
        mm_processor_cache_gb=4,
        allowed_local_media_path=image_dir,
        quantization="bitsandbytes",
        dtype="auto",
        disable_log_stats=True,
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=128,
        top_p=0.9,
    )

    latency_results = []
    token_counts = []
    responses = []

    print(f"\nStarting benchmark with {num_runs} runs...\n")

    for i in range(num_runs):
        img_path = os.path.join(image_dir, image_files[i % len(image_files)])
        
        start_time = time.time()
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"file://{img_path}"}},
                    {"type": "text", "text": test_prompt}
                ]
            }
        ]
        
        outputs = llm.chat(messages, sampling_params=sampling_params)
        
        end_time = time.time()
        
        latency = end_time - start_time
        num_tokens = len(outputs[0].outputs[0].token_ids)
        response_text = outputs[0].outputs[0].text.strip()
        
        latency_results.append(latency)
        token_counts.append(num_tokens)
        responses.append(response_text)
        
        print(f"Run {i+1:2d}/{num_runs}: Image={os.path.basename(img_path):20s} Latency={latency:.2f}s Tokens={num_tokens}")
        print(f"  Response: {response_text}")
        print()

    avg_latency = sum(latency_results) / len(latency_results)
    max_latency = max(latency_results)
    min_latency = min(latency_results)
    avg_tokens = sum(token_counts) / len(token_counts)

    print(f"\n{'='*60}")
    print("Qwen2.5-VL-3B-Instruct Benchmark Results:")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Quantization: bitsandbytes 4-bit")
    print(f"Image resolution: ~640x452")
    print(f"Number of runs: {num_runs}")
    print(f"Prompt: {test_prompt}")
    print(f"Max tokens: {sampling_params.max_tokens}")
    print(f"{'='*60}")
    print(f"  Min latency:    {min_latency:.4f} s")
    print(f"  Max latency:    {max_latency:.4f} s")
    print(f"  Avg latency:    {avg_latency:.4f} s")
    print(f"  Avg tokens:     {avg_tokens:.1f}")
    print(f"  Throughput:     {avg_tokens/avg_latency:.1f} tokens/s")
    print(f"{'='*60}")

    results = {
        "model": model_path,
        "gpu": torch.cuda.get_device_name(0),
        "quantization": "bitsandbytes_4bit",
        "image_resolution": "640x452",
        "num_runs": num_runs,
        "prompt": test_prompt,
        "max_tokens": sampling_params.max_tokens,
        "latencies": latency_results,
        "token_counts": token_counts,
        "responses": responses,
        "stats": {
            "min_latency_s": min_latency,
            "max_latency_s": max_latency,
            "avg_latency_s": avg_latency,
            "avg_tokens": avg_tokens,
            "throughput_tokens_per_s": avg_tokens / avg_latency
        }
    }

    output_file = "/root/autodl-tmp/vllm_benchmark_3b_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_file}")

if __name__ == '__main__':
    run_benchmark()