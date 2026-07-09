import sys
import time
sys.path.insert(0, '/root/autodl-tmp/utils')

from bomb_action_pipeline_vllm import initialize, run_bomb_pipeline, load_system_prompt

def main():
    print("Testing vLLM pipeline with prefix caching...")
    
    initialize(model_name="Qwen2___5-VL-3B-Instruct")
    
    system_prompt = load_system_prompt()
    print(f"System prompt length: {len(system_prompt)} chars")
    print(f"System prompt tokens (estimated): {len(system_prompt) // 4}")
    
    image_path = "/root/autodl-tmp/imagej/GJl4szBacAAQHdC~1.jpg"
    
    num_runs = 5
    latencies = []
    
    for i in range(num_runs):
        start_time = time.time()
        result = run_bomb_pipeline(
            frame=image_path,
            prev_E=35,
            prev_U=15,
            prev_I=40,
            speech_text="你好",
            speech_emotion="happy",
            keyword="邦布",
            intent="greeting"
        )
        end_time = time.time()
        
        latency = end_time - start_time
        latencies.append(latency)
        
        print(f"\nRun {i+1}/{num_runs}:")
        print(f"  Latency: {latency:.4f}s")
        print(f"  Result: {result}")
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Min latency: {min(latencies):.4f}s")
    print(f"  Max latency: {max(latencies):.4f}s")
    print(f"  Avg latency: {sum(latencies)/len(latencies):.4f}s")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()