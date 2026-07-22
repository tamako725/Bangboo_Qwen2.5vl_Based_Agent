"""Self-contained C-line features migrated from Bangboo_Rule_Based_Agent.

Model paths are project-local so a copied project directory can run offline.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import deque

import numpy as np


MODEL_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")
SENSEVOICE_MODEL_DIR = os.path.expanduser(os.environ.get(
    "BOMB_SENSEVOICE_MODEL_PATH", os.path.join(MODEL_CACHE_DIR, "SenseVoiceSmall")
))
BGE_MODEL_DIR = os.path.expanduser(os.environ.get(
    "BOMB_INTENT_MODEL_PATH", os.path.join(MODEL_CACHE_DIR, "bge-small-zh-v1.5")
))

SENSEVOICE_EMOTION_TAG_MAP = {
    "HAPPY": "happy", "SAD": "sad", "ANGRY": "angry", "NEUTRAL": "neutral",
    "FEARFUL": "fear", "DISGUSTED": "disgust", "SURPRISED": "surprise",
}


def extract_emotion_from_raw_text(raw_text):
    for tag in re.findall(r"<\|([^|]+)\|>", raw_text or ""):
        emotion = SENSEVOICE_EMOTION_TAG_MAP.get(tag.upper())
        if emotion:
            return emotion
    return "unknown"


class SenseVoiceTranscriber:
    def __init__(self, model_dir=SENSEVOICE_MODEL_DIR, device=None):
        self.model_dir = model_dir
        self.device = device or os.environ.get("BOMB_SENSEVOICE_DEVICE", "cpu")
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return
        if not os.path.isfile(os.path.join(self.model_dir, "model.pt")):
            raise FileNotFoundError(
                f"SenseVoice模型不存在: {self.model_dir}; 请运行 scripts/download_local_models.py"
            )
        from funasr import AutoModel
        self._model = AutoModel(
            model=self.model_dir, device=self.device, disable_update=True,
        )

    def __call__(self, audio_data, sample_rate):
        if sample_rate != 16000:
            raise ValueError("SenseVoice本地链要求16kHz音频")
        audio = np.asarray(audio_data)
        if np.issubdtype(audio.dtype, np.integer):
            audio = audio.astype(np.float32) / 32768.0
        else:
            audio = audio.astype(np.float32)
        with self._lock:
            self._load()
            result = self._model.generate(
                input=audio, cache={}, language="auto", use_itn=True,
            )
        raw_text = result[0].get("text", "") if result else ""
        try:
            from funasr.utils.postprocess_utils import rich_transcription_postprocess
            clean_text = rich_transcription_postprocess(raw_text)
        except Exception:
            clean_text = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()
        return clean_text, extract_emotion_from_raw_text(raw_text)


ANCHOR_EXAMPLES = {
    "greeting": ["你好呀", "嗨", "早上好", "邦布你在吗", "在不在呀"],
    "praise": ["你真聪明", "做得真棒", "太厉害了", "好可爱呀", "你真乖"],
    "question": ["你叫什么名字", "现在几点了", "你喜欢什么颜色", "今天天气怎么样", "你是谁做的"],
    "command": ["过来", "去客厅", "跟我走", "把灯打开", "转个圈"],
    "command_stop": ["停下", "别动了", "住手", "停", "不要再动了"],
    "goodbye": ["再见", "我走了", "晚安", "拜拜", "先这样吧"],
    "comfort_seeking": ["我今天好累", "有点难过", "抱抱我", "陪陪我好不好", "我不太开心"],
    "emotional_disclosure": ["今天上班好烦", "跟朋友吵架了", "我升职了", "考试没考好", "今天心情特别好"],
    "touch_affection": ["让我摸摸你", "乖，抱一下", "过来让我抱抱", "摸摸头", "亲一下"],
    "verbal_abuse": ["你真傻", "笨蛋机器人", "你这个蠢货", "你真垃圾", "废物机器人", "讨厌死你了"],
    "teasing": ["哈哈你好笨", "逗你的啦", "跟你开玩笑呢", "小笨蛋真可爱", "故意逗你玩"],
    "environmental_play": ["我们来玩游戏吧", "这是什么玩具", "放首歌吧", "一起跳舞好不好", "这个球好好玩"],
}


class BGEIntentClassifier:
    def __init__(self, model_dir=BGE_MODEL_DIR, threshold=0.55):
        self.model_dir = model_dir
        self.threshold = float(threshold)
        self._tokenizer = self._model = self._anchor_embeddings = None
        self._labels = []
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return
        if not os.path.isfile(os.path.join(self.model_dir, "config.json")):
            raise FileNotFoundError(
                f"BGE意图模型不存在: {self.model_dir}; 请运行 scripts/download_local_models.py"
            )
        import torch
        from transformers import AutoModel, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self._model = AutoModel.from_pretrained(self.model_dir, local_files_only=True)
        self._model.eval()
        texts = []
        for label, examples in ANCHOR_EXAMPLES.items():
            for example in examples:
                self._labels.append(label)
                texts.append(example)
        self._anchor_embeddings = self._encode(texts, torch)

    def _encode(self, texts, torch_module=None):
        import torch
        torch_module = torch_module or torch
        tokens = self._tokenizer(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        with torch_module.no_grad():
            embeddings = self._model(**tokens).last_hidden_state[:, 0]
            embeddings = torch_module.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy()

    def classify(self, text):
        if not text:
            return "unknown", 0.0
        with self._lock:
            self._load()
            vector = self._encode([text])[0]
            similarities = self._anchor_embeddings @ vector
        index = int(np.argmax(similarities))
        score = float(similarities[index])
        return (self._labels[index] if score >= self.threshold else "unknown"), score


class LoudNoiseDetector:
    def __init__(self, ratio=100.0, alpha=0.05, cooldown=1.0,
                 warmup_frames=20, baseline_floor=0.003):
        self.ratio, self.alpha, self.cooldown = ratio, alpha, cooldown
        self.warmup_frames, self.baseline_floor = warmup_frames, baseline_floor
        self.energy_baseline = None
        self.warmup_samples = []
        self.last_trigger_time = None

    def update(self, frame_audio, now):
        audio = np.asarray(frame_audio, dtype=np.float32)
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
        if self.energy_baseline is None:
            self.warmup_samples.append(rms)
            if len(self.warmup_samples) < self.warmup_frames:
                return False, {"rms": rms, "baseline": None}
            self.energy_baseline = max(float(np.mean(self.warmup_samples)), self.baseline_floor)
            self.warmup_samples.clear()
        in_cooldown = self.last_trigger_time is not None and now - self.last_trigger_time < self.cooldown
        is_loud = not in_cooldown and rms > self.energy_baseline * self.ratio
        if is_loud:
            self.last_trigger_time = now
        else:
            self.energy_baseline = max(
                (1.0 - self.alpha) * self.energy_baseline + self.alpha * rms,
                self.baseline_floor,
            )
        return is_loud, {"rms": rms, "baseline": self.energy_baseline}


def _tempo_consistent(a, b, tolerance=12.0):
    if a <= 0 or b <= 0:
        return False
    return any(abs(a * ratio - b) <= tolerance for ratio in (1.0, 2.0, 0.5))


class BeatDetector:
    def __init__(self, sample_rate=16000, window_seconds=4.0, interval_seconds=1.0):
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.interval_seconds = interval_seconds
        self.audio_buffer = deque()
        self.last_analysis_time = 0.0
        self.beat_detected = False

    def update(self, audio, now):
        chunk = np.asarray(audio, dtype=np.float32)
        self.audio_buffer.append((now, chunk))
        while self.audio_buffer and now - self.audio_buffer[0][0] > self.window_seconds:
            self.audio_buffer.popleft()
        if now - self.last_analysis_time < self.interval_seconds:
            return self.beat_detected
        self.last_analysis_time = now
        data = np.concatenate([item for _, item in self.audio_buffer]) if self.audio_buffer else np.array([])
        if len(data) < int(self.window_seconds * self.sample_rate * 0.5):
            self.beat_detected = False
            return False
        try:
            import librosa
            tempo, beats = librosa.beat.beat_track(y=data, sr=self.sample_rate, units="time")
            tempo = float(np.asarray(tempo).reshape(-1)[0])
            half = len(data) // 2
            first, _ = librosa.beat.beat_track(y=data[:half], sr=self.sample_rate)
            second, _ = librosa.beat.beat_track(y=data[half:], sr=self.sample_rate)
            first = float(np.asarray(first).reshape(-1)[0])
            second = float(np.asarray(second).reshape(-1)[0])
            onset = librosa.onset.onset_strength(y=data, sr=self.sample_rate)
            peakiness = float(onset.max() / (onset.mean() + 1e-8)) if onset.size else 0.0
            self.beat_detected = (
                40 <= tempo <= 220 and len(beats) >= 4
                and _tempo_consistent(first, second) and peakiness >= 9.0
            )
        except Exception as exc:
            print(f"[本地节拍检测] 跳过本轮: {exc}")
            self.beat_detected = False
        return self.beat_detected
