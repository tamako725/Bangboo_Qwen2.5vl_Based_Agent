import cv2
import os
import time
import argparse
from datetime import datetime

def video_frame_extract(video_path, output_dir="video_frames", resolution=(640, 480), fps=30, duration=None):
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return
    
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps if video_fps > 0 else 0
    
    print(f"视频文件已打开")
    print(f"  文件: {os.path.basename(video_path)}")
    print(f"  视频帧率: {video_fps:.2f} FPS")
    print(f"  总帧数: {total_frames}")
    print(f"  视频时长: {video_duration:.2f}秒")
    print(f"  输出分辨率: {resolution[0]} x {resolution[1]}")
    print(f"  目标采集帧率: {fps} FPS")
    print(f"  采集时长: {'全部' if duration is None else f'{duration}秒'}")
    print(f"  输出目录: {output_dir}")
    
    frame_interval = int(video_fps / fps)
    if frame_interval < 1:
        frame_interval = 1
    
    frame_count = 0
    extracted_count = 0
    start_time = time.time()
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = frame_count / video_fps
            if duration is not None and current_time > duration:
                break
            
            if frame_count % frame_interval == 0:
                frame = cv2.resize(frame, resolution)
                
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"frame_{timestamp_str}.jpg"
                filepath = os.path.join(output_dir, filename)
                
                cv2.imwrite(filepath, frame)
                
                extracted_count += 1
                
                if extracted_count % fps == 0:
                    elapsed_time = time.time() - start_time
                    print(f"  已提取 {extracted_count} 帧 ({elapsed_time:.1f}秒)")
            
            frame_count += 1
    except KeyboardInterrupt:
        print("用户手动停止")
    finally:
        cap.release()
    
    end_time = time.time()
    total_elapsed = end_time - start_time
    actual_fps_achieved = extracted_count / total_elapsed if total_elapsed > 0 else 0
    
    print(f"\n提取完成")
    print(f"  总帧数: {extracted_count}")
    print(f"  实际耗时: {total_elapsed:.2f}秒")
    print(f"  实际帧率: {actual_fps_achieved:.2f} FPS")
    print(f"  平均每帧耗时: {(total_elapsed / extracted_count * 1000):.2f}ms" if extracted_count > 0 else "  平均每帧耗时: N/A")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="视频帧采集脚本")
    parser.add_argument("--video", type=str, required=True, help="视频文件路径")
    parser.add_argument("--output-dir", type=str, default="video_frames", help="输出目录")
    parser.add_argument("--width", type=int, default=640, help="图像宽度")
    parser.add_argument("--height", type=int, default=480, help="图像高度")
    parser.add_argument("--fps", type=int, default=30, help="采集帧率")
    parser.add_argument("--duration", type=int, default=None, help="采集时长(秒)，None表示全部")
    
    args = parser.parse_args()
    
    video_frame_extract(
        video_path=args.video,
        output_dir=args.output_dir,
        resolution=(args.width, args.height),
        fps=args.fps,
        duration=args.duration
    )
