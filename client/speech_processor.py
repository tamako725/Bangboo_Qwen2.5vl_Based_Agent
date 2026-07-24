import numpy as np
import tempfile
import os
import re
import time
import wave
from collections import deque

import webrtcvad

from offline_audio_features import (
    BGEIntentClassifier,
    BeatDetector,
    LoudNoiseDetector,
    SenseVoiceTranscriber,
)


MODEL_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

_funasr_model = None
_sensevoice_transcriber = SenseVoiceTranscriber()
_intent_classifier = BGEIntentClassifier()


def transcribe_with_sensevoice(audio_data, sample_rate):
    return _sensevoice_transcriber(audio_data, sample_rate)


def warmup_offline_audio_models():
    """Load project-local SenseVoice and BGE before microphone callbacks begin."""
    _sensevoice_transcriber._load()
    _intent_classifier._load()


def init_funasr():
    global _funasr_model
    if _funasr_model is None:
        print("Loading FunASR model...")
        from funasr import AutoModel
        _funasr_model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
            punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
            model_revision="v2.0.4",
            cache_dir=MODEL_CACHE_DIR,
            disable_update=True
        )
        print("✅ FunASR loaded")


def transcribe_with_funasr(audio_data, sample_rate):
    if audio_data.dtype == np.float32:
        audio_data = (audio_data * 32767).astype(np.int16)
    elif audio_data.dtype == np.float64:
        audio_data = (audio_data * 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        temp_path = f.name

    with wave.open(temp_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())

    try:
        init_funasr()
        result = _funasr_model.generate(input=temp_path)
        text = result[0]["text"] if result and len(result) > 0 else ""
    except Exception as e:
        text = ""
        print(f"[语音错误] {e}")

    if os.path.exists(temp_path):
        os.remove(temp_path)
    return text.strip()


def detect_robot_keyword(text):
    """Normalize robot-name homophones without running local intent models."""
    keyword_variants = {
        "邦布": [
            "邦布", "帮布", "帮不", "帮部", "帮步", "邦不", "邦部", "邦步",
            "棒布", "梆布", "汪助", "斑", "裆布", "帮助", "浜部", "半布",
            "安す", "光布", "帮户", "帆布",
        ],
        "伊艾斯": [
            "伊艾斯", "伊爱斯", "依爱斯", "衣爱斯", "医爱斯", "伊艾丝",
            "伊爱丝", "依艾斯", "衣艾斯", "y", "Yes", "ES", "BS",
            "一爱斯", "一艾斯", "一艾丝", "一爱丝", "一爱死", "一艾死",
            "一爱思", "一艾思", "一爱司", "一艾司", "イ斯",
        ],
    }
    for standard, variants in keyword_variants.items():
        if any(item in text for item in variants):
            return standard
    return ""


def detect_command_stop(text):
    """Keep the local safety stop available even in cloud-authoritative mode."""
    normalized_text = re.sub(r"[\s，。！？、,.!?]", "", text or "")
    continue_phrases = ("不要停", "别停", "不能停", "不许停")
    stop_phrases = (
        "停下来", "停止", "停下", "停住", "停手", "暂停",
        "别动", "不要动", "别继续", "不要继续", "到此为止", "够了",
    )
    return (
        normalized_text in {"停", "停吧", "停一下", "停一停"}
        or (
            not any(phrase in normalized_text for phrase in continue_phrases)
            and any(phrase in normalized_text for phrase in stop_phrases)
        )
    )


def analyze_speech(text):
    keyword = detect_robot_keyword(text)
    intent = "unknown"
    emotion = ""

    greeting_keywords = ["你好", "嗨", "哈喽", "早上好", "下午好", "晚上好", "晚安", "嗨嗨"]
    praise_keywords = ["真棒", "厉害", "漂亮", "可爱", "好棒", "牛", "赞", "优秀"]
    question_keywords = ["吗", "怎么", "什么", "怎么", "哪里", "哪个", "谁", "几"]
    command_keywords = ["过来", "过去", "看", "听", "做", "拿", "放", "跳", "舞", "唱歌"]
    goodbye_keywords = ["再见", "拜拜", "下次见", "走了", "回见"]
    comfort_keywords = ["难过", "伤心", "哭", "不开心", "安慰", "抱抱"]
    abuse_keywords = [
        "你真傻", "你太傻", "笨蛋机器人", "蠢货", "废物", "垃圾机器人",
        "你真垃圾", "你怎么这么笨", "讨厌死你", "滚开",
    ]
    teasing_keywords = ["哈哈", "笑死", "好玩", "逗你", "开玩笑"]

    # Stop commands must win over wake words and question markers. For example,
    # both "邦布停下来" and "你能停下来吗" are immediate stop requests.
    if detect_command_stop(text):
        intent = "command_stop"
    elif any(kw in text for kw in abuse_keywords):
        # 辱骂语义高于唤醒词；“邦布你真垃圾”不能因为包含名字而降级成greeting。
        intent = "verbal_abuse"
    elif keyword:
        intent = "greeting"
    elif any(kw in text for kw in greeting_keywords):
        intent = "greeting"
    elif any(kw in text for kw in praise_keywords):
        intent = "praise"
    elif any(kw in text for kw in question_keywords):
        intent = "question"
    elif any(kw in text for kw in command_keywords):
        intent = "command"
    elif any(kw in text for kw in goodbye_keywords):
        intent = "goodbye"
    elif any(kw in text for kw in comfort_keywords):
        intent = "comfort_seeking"
    elif any(kw in text for kw in teasing_keywords):
        intent = "teasing"
    elif text:
        intent = "unknown"

    return {"text": text, "keyword": keyword, "intent": intent, "emotion": emotion}


class SpeechProcessor:
    """Stateful VAD that emits ASR work only after a complete utterance.

    ``speech_detected`` stays true from the confirmed speech start until the
    configured trailing-silence interval expires. Completed audio is queued so
    the caller can attach its ASR result to the next client/server interaction.
    """

    SUPPORTED_SAMPLE_RATES = (8000, 16000, 32000, 48000)
    FILLER_ONLY_TEXT = {"嗯", "啊", "哦", "噢", "呃", "额", "诶", "唔"}

    def __init__(
        self,
        vad_aggressiveness=3,
        frame_duration_ms=30,
        start_window_ms=300,
        start_voiced_ratio=0.8,
        end_silence_ms=400,
        min_voiced_ms=500,
        min_rms=1200,
        max_utterance_seconds=20,
        target_sample_rate=16000,
        transcriber=transcribe_with_sensevoice,
        vad=None,
        intent_classifier=None,
        loud_noise_detector=None,
        beat_detector=None,
    ):
        if frame_duration_ms not in (10, 20, 30):
            raise ValueError("frame_duration_ms must be 10, 20, or 30")
        if target_sample_rate not in self.SUPPORTED_SAMPLE_RATES:
            raise ValueError("target_sample_rate is not supported by WebRTC VAD")

        self.vad = vad or webrtcvad.Vad(vad_aggressiveness)
        self.frame_duration_ms = frame_duration_ms
        self.sample_rate = target_sample_rate
        self.transcriber = transcriber
        self.intent_classifier = (
            _intent_classifier if intent_classifier is None and transcriber is transcribe_with_sensevoice
            else intent_classifier
        )
        self.loud_noise_detector = loud_noise_detector or LoudNoiseDetector()
        self.beat_detector = beat_detector or BeatDetector(sample_rate=target_sample_rate)
        self.loud_noise_pending = False
        self.beat_detected = False
        self.min_rms = float(min_rms)
        self.continue_rms = self.min_rms * 0.7
        self.start_window_frames = max(1, int(round(start_window_ms / frame_duration_ms)))
        self.start_required_frames = max(1, int(np.ceil(self.start_window_frames * start_voiced_ratio)))
        self.end_silence_frames = max(1, int(round(end_silence_ms / frame_duration_ms)))
        self.min_voiced_frames = max(1, int(round(min_voiced_ms / frame_duration_ms)))
        self.max_utterance_frames = max(1, int(round(max_utterance_seconds * 1000 / frame_duration_ms)))
        self.trailing_keep_frames = max(1, int(round(200 / frame_duration_ms)))

        self.frame_bytes = int(self.sample_rate * frame_duration_ms / 1000) * 2
        self.byte_remainder = b""
        self.pre_roll = deque(maxlen=self.start_window_frames)
        self.utterance_frames = []
        self.completed_utterances = deque()
        self.trailing_silence_frames = 0
        self.voiced_frames = 0
        self.speech_detected = False
        self.completed_text = ""
        self.pending_text = ""

    def process_audio_chunk(self, sample_rate, data):
        pcm = self._normalise_audio(sample_rate, data)
        audio = self.byte_remainder + pcm.tobytes()
        offset = 0
        while offset + self.frame_bytes <= len(audio):
            frame = audio[offset:offset + self.frame_bytes]
            self._process_frame(frame)
            offset += self.frame_bytes
        self.byte_remainder = audio[offset:]
        return self.speech_detected

    def _normalise_audio(self, sample_rate, data):
        audio = np.asarray(data)
        if audio.ndim > 1:
            audio = audio.astype(np.float32).mean(axis=1)
        if np.issubdtype(audio.dtype, np.floating):
            audio = np.clip(audio, -1.0, 1.0)
            audio = (audio * 32767).astype(np.int16)
        else:
            audio = np.clip(audio, -32768, 32767).astype(np.int16)

        if sample_rate != self.sample_rate and len(audio) > 0:
            source_positions = np.arange(len(audio), dtype=np.float64)
            target_length = max(1, int(round(len(audio) * self.sample_rate / sample_rate)))
            target_positions = np.linspace(0, len(audio) - 1, target_length)
            audio = np.interp(target_positions, source_positions, audio).astype(np.int16)
        return np.ascontiguousarray(audio)

    @staticmethod
    def _frame_rms(frame):
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0

    def _process_frame(self, frame):
        rms = self._frame_rms(frame)
        float_audio = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        now = time.monotonic()
        loud, _ = self.loud_noise_detector.update(float_audio, now)
        self.loud_noise_pending = self.loud_noise_pending or loud
        self.beat_detected = bool(self.beat_detector.update(float_audio, now))
        vad_speech = self.vad.is_speech(frame, self.sample_rate)

        if not self.speech_detected:
            qualified = vad_speech and rms >= self.min_rms
            self.pre_roll.append((frame, qualified))
            if (
                len(self.pre_roll) == self.start_window_frames
                and sum(is_voiced for _, is_voiced in self.pre_roll) >= self.start_required_frames
            ):
                self.speech_detected = True
                self.utterance_frames = [saved_frame for saved_frame, _ in self.pre_roll]
                self.voiced_frames = sum(is_voiced for _, is_voiced in self.pre_roll)
                self.trailing_silence_frames = 0
                self.pre_roll.clear()
            return

        self.utterance_frames.append(frame)
        continuing_speech = vad_speech and rms >= self.continue_rms
        if continuing_speech:
            self.voiced_frames += 1
            self.trailing_silence_frames = 0
        else:
            self.trailing_silence_frames += 1

        reached_sentence_end = self.trailing_silence_frames >= self.end_silence_frames
        reached_max_length = len(self.utterance_frames) >= self.max_utterance_frames
        if reached_sentence_end or reached_max_length:
            self._finish_utterance()

    def _finish_utterance(self):
        trim_frames = max(0, self.trailing_silence_frames - self.trailing_keep_frames)
        audio_frames = self.utterance_frames[:-trim_frames] if trim_frames else self.utterance_frames
        if self.voiced_frames >= self.min_voiced_frames and audio_frames:
            audio = np.frombuffer(b"".join(audio_frames), dtype=np.int16).copy()
            self.completed_utterances.append((audio, self.sample_rate))

        self.speech_detected = False
        self.utterance_frames = []
        self.trailing_silence_frames = 0
        self.voiced_frames = 0
        self.pre_roll.clear()

    def _with_local_semantics(self, result):
        """Run the standby rule/BGE intent path for offline fallback."""
        text = str((result or {}).get("text") or "").strip()
        enriched = {**dict(result or {}), **analyze_speech(text)}
        fallback_intent = enriched["intent"]
        locally_authoritative = fallback_intent in {"command_stop", "verbal_abuse"}
        confidence = 1.0 if locally_authoritative else 0.0
        if self.intent_classifier is not None and not locally_authoritative:
            try:
                intent, confidence = self.intent_classifier.classify(text)
                enriched["intent"] = intent
            except Exception as exc:
                print(f"[本地意图模型] 使用文本规则降级: {exc}")
        enriched.update({
            "semantic_intent": enriched["intent"],
            "semantic_intent_confidence": round(float(confidence), 4),
            "_local_semantics_applied": True,
        })
        return enriched

    def enrich_with_local_semantics(self, result):
        """Public failover hook for a sentence first prepared for the cloud."""
        if not result or not result.get("text"):
            return result
        if result.get("_local_semantics_applied"):
            return dict(result)
        return self._with_local_semantics(result)

    def check_and_extract_completed_sentence(self, local_semantics_enabled=True):
        if not self.completed_utterances:
            return None
        audio, sample_rate = self.completed_utterances.popleft()
        transcribed = self.transcriber(audio, sample_rate)
        if isinstance(transcribed, tuple):
            text, speech_emotion = transcribed
        else:
            text, speech_emotion = transcribed, "unknown"
        text = str(text or "").strip()

        normalised_text = text.strip(" 。，！？,.!?")
        if text and normalised_text not in self.FILLER_ONLY_TEXT:
            # Cloud-authoritative mode sends raw ASR text and keeps only the
            # safety stop detector. Robot-name/homophone interpretation, normal
            # intent classification and EUI all belong to Qwen. The complete
            # local keyword/rule/BGE path stays warm for failover.
            result = {
                "text": text,
                "keyword": "",
                "intent": "command_stop" if detect_command_stop(text) else "unknown",
                "emotion": speech_emotion,
            }
            if local_semantics_enabled:
                result = self._with_local_semantics(result)
            else:
                result.update({
                    "semantic_intent": result["intent"],
                    "semantic_intent_confidence": 1.0 if result["intent"] == "command_stop" else 0.0,
                    "_local_semantics_applied": False,
                })
            result.update({
                "emotion": speech_emotion,
                "speech_emotion": speech_emotion,
                "speech_detected": False,
                "beat_detected": self.beat_detected,
            })
            self.completed_text = result
            self.pending_text = result
            return result
        return None

    def consume_audio_observation(self):
        observation = {
            "speech_detected": self.speech_detected,
            "beat_detected": self.beat_detected,
            "loud_noise": self.loud_noise_pending,
        }
        self.loud_noise_pending = False
        return observation

    def get_pending_text(self):
        result = self.pending_text
        self.pending_text = ""
        self.loud_noise_pending = False
        self.beat_detected = False
        return result

    def reset(self):
        self.byte_remainder = b""
        self.pre_roll.clear()
        self.utterance_frames = []
        self.completed_utterances.clear()
        self.trailing_silence_frames = 0
        self.voiced_frames = 0
        self.speech_detected = False
        self.completed_text = ""
        self.pending_text = ""
