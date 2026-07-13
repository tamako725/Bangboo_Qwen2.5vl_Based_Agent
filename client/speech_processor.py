import numpy as np
import tempfile
import os
import wave
from collections import deque

import webrtcvad


MODEL_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

_funasr_model = None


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


def analyze_speech(text):
    keyword = ""
    intent = "unknown"
    emotion = ""

    keywords_list = ["邦布", "伊艾斯"]
    for kw in keywords_list:
        if kw in text:
            keyword = kw
            break

    greeting_keywords = ["你好", "嗨", "哈喽", "早上好", "下午好", "晚上好", "晚安", "嗨嗨"]
    praise_keywords = ["真棒", "厉害", "漂亮", "可爱", "好棒", "牛", "赞", "优秀"]
    question_keywords = ["吗", "怎么", "什么", "怎么", "哪里", "哪个", "谁", "几"]
    command_keywords = ["过来", "过去", "看", "听", "做", "拿", "放", "跳", "舞", "唱歌", "停", "别动"]
    goodbye_keywords = ["再见", "拜拜", "下次见", "走了", "回见"]
    comfort_keywords = ["难过", "伤心", "哭", "不开心", "安慰", "抱抱"]
    teasing_keywords = ["哈哈", "笑死", "好玩", "逗你", "开玩笑"]

    if keyword:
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
        end_silence_ms=1300,
        min_voiced_ms=500,
        min_rms=1200,
        max_utterance_seconds=20,
        target_sample_rate=16000,
        transcriber=transcribe_with_funasr,
        vad=None,
    ):
        if frame_duration_ms not in (10, 20, 30):
            raise ValueError("frame_duration_ms must be 10, 20, or 30")
        if target_sample_rate not in self.SUPPORTED_SAMPLE_RATES:
            raise ValueError("target_sample_rate is not supported by WebRTC VAD")

        self.vad = vad or webrtcvad.Vad(vad_aggressiveness)
        self.frame_duration_ms = frame_duration_ms
        self.sample_rate = target_sample_rate
        self.transcriber = transcriber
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

    def check_and_extract_completed_sentence(self):
        if not self.completed_utterances:
            return None
        audio, sample_rate = self.completed_utterances.popleft()
        text = self.transcriber(audio, sample_rate).strip()

        normalised_text = text.strip(" 。，！？,.!?")
        if text and normalised_text not in self.FILLER_ONLY_TEXT:
            result = analyze_speech(text)
            self.completed_text = result
            self.pending_text = result
            return result
        return None

    def get_pending_text(self):
        result = self.pending_text
        self.pending_text = ""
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
