"""Fail fast when a copied project is missing offline source or model assets."""

from __future__ import annotations

import os
import sys


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIENT_DIR = os.path.join(PROJECT_DIR, "client")
MODEL_DIR = os.path.join(CLIENT_DIR, "model_cache")
REQUIRED = {
    "规则决策": os.path.join(CLIENT_DIR, "bundled_decision_engine.py"),
    "触觉与IMU": os.path.join(CLIENT_DIR, "bundled_line_d.py"),
    "YOLO": os.path.join(MODEL_DIR, "yolov8n.pt"),
    "手势": os.path.join(MODEL_DIR, "gesture_recognizer.task"),
    "姿态": os.path.join(MODEL_DIR, "pose_landmarker_lite.task"),
    "人脸关键点": os.path.join(MODEL_DIR, "face_landmarker.task"),
    "DeepFace表情": os.path.join(
        MODEL_DIR, "deepface_home", ".deepface", "weights",
        "facial_expression_model_weights.h5",
    ),
    "SFace用户匹配": os.path.join(
        MODEL_DIR, "deepface_home", ".deepface", "weights",
        "face_recognition_sface_2021dec.onnx",
    ),
    "SenseVoice": os.path.join(MODEL_DIR, "SenseVoiceSmall", "model.pt"),
    "BGE意图": os.path.join(MODEL_DIR, "bge-small-zh-v1.5", "config.json"),
}


def main():
    missing = []
    for label, path in REQUIRED.items():
        ok = os.path.isfile(path) and os.path.getsize(path) > 0
        print(f"{'OK' if ok else 'MISSING':7} {label}: {path}")
        if not ok:
            missing.append(label)
    if missing:
        print("\n缺少离线资产，请先运行: python scripts/download_local_models.py")
        return 1
    print("\n离线资产完整；运行时不需要 Bangboo_Rule_Based_Agent 目录。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
