"""Download every model needed by the self-contained Mac offline pipeline."""

from __future__ import annotations

import os
import tempfile
import urllib.request


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_DIR, "client", "model_cache")
MODELS = {
    "gesture_recognizer.task": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/latest/gesture_recognizer.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
}


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for filename, url in MODELS.items():
        target = os.path.join(MODEL_DIR, filename)
        if os.path.isfile(target) and os.path.getsize(target) > 0:
            print(f"已存在: {target}")
            continue
        fd, temporary = tempfile.mkstemp(prefix=f".{filename}.", dir=MODEL_DIR)
        os.close(fd)
        try:
            print(f"下载: {filename}")
            urllib.request.urlretrieve(url, temporary)
            os.replace(temporary, target)
            print(f"完成: {target}")
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    from modelscope import snapshot_download
    for model_id, directory in (
        ("iic/SenseVoiceSmall", "SenseVoiceSmall"),
        ("BAAI/bge-small-zh-v1.5", "bge-small-zh-v1.5"),
    ):
        target = os.path.join(MODEL_DIR, directory)
        marker = "model.pt" if directory == "SenseVoiceSmall" else "config.json"
        if os.path.isfile(os.path.join(target, marker)):
            print(f"已存在: {target}")
            continue
        print(f"下载: {model_id}")
        snapshot_download(model_id, local_dir=target)
        print(f"完成: {target}")

    deepface_home = os.path.join(MODEL_DIR, "deepface_home")
    emotion_weight = os.path.join(
        deepface_home, ".deepface", "weights", "facial_expression_model_weights.h5"
    )
    if os.path.isfile(emotion_weight):
        print(f"已存在: {emotion_weight}")
    else:
        os.environ["DEEPFACE_HOME"] = deepface_home
        print("下载: DeepFace Emotion")
        from deepface import DeepFace
        DeepFace.build_model("Emotion")
        print(f"完成: {emotion_weight}")

    sface_weight = os.path.join(
        deepface_home, ".deepface", "weights", "face_recognition_sface_2021dec.onnx"
    )
    if os.path.isfile(sface_weight):
        print(f"已存在: {sface_weight}")
    else:
        os.environ["DEEPFACE_HOME"] = deepface_home
        print("下载: DeepFace SFace")
        from deepface import DeepFace
        DeepFace.build_model("SFace")
        print(f"完成: {sface_weight}")


if __name__ == "__main__":
    main()
