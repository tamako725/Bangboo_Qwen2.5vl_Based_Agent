import argparse
import os
import wave
import webrtcvad
import speech_recognition as sr
from pydub import AudioSegment

_whisper_model = None
_opencc_converter = None


def convert_traditional_to_simplified(text):
    global _opencc_converter
    if _opencc_converter is None:
        from opencc import OpenCC
        _opencc_converter = OpenCC('t2s')
    return _opencc_converter.convert(text)


def read_wave(path):
    with wave.open(path, 'rb') as wf:
        num_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        pcm_data = wf.readframes(wf.getnframes())
        return pcm_data, sample_rate, num_channels, sample_width


def write_wave(path, audio, sample_rate):
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio)


def frame_generator(frame_duration_ms, audio, sample_rate):
    n = int(sample_rate * (frame_duration_ms / 1000.0) * 2)
    offset = 0
    timestamp = 0.0
    duration = (float(n) / sample_rate) / 2.0
    while offset + n <= len(audio):
        yield audio[offset:offset + n], timestamp, duration
        timestamp += duration
        offset += n


def vad_collector(sample_rate, frame_duration_ms, padding_duration_ms, vad, frames):
    num_padding_frames = int(padding_duration_ms / frame_duration_ms)
    ring_buffer = []
    triggered = False

    voiced_frames = []
    for frame, timestamp, duration in frames:
        is_speech = vad.is_speech(frame, sample_rate)

        if not triggered:
            ring_buffer.append((frame, timestamp))
            if len(ring_buffer) > num_padding_frames:
                ring_buffer.pop(0)
            num_voiced = len([f for f, t in ring_buffer if vad.is_speech(f, sample_rate)])
            if num_voiced > 0.9 * len(ring_buffer):
                triggered = True
                voiced_frames.extend(ring_buffer)
                ring_buffer = []
        else:
            voiced_frames.append((frame, timestamp))
            ring_buffer.append((frame, timestamp))
            if len(ring_buffer) > num_padding_frames:
                ring_buffer.pop(0)
            num_unvoiced = len([f for f, t in ring_buffer if not vad.is_speech(f, sample_rate)])
            if num_unvoiced > 0.9 * len(ring_buffer):
                triggered = False
                yield b''.join([f for f, t in voiced_frames]), voiced_frames[0][1], voiced_frames[-1][1] + duration
                ring_buffer = []
                voiced_frames = []

    if voiced_frames:
        yield b''.join([f for f, t in voiced_frames]), voiced_frames[0][1], voiced_frames[-1][1] + duration


def convert_to_vad_format(input_path, output_path):
    audio = AudioSegment.from_wav(input_path)
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    audio.export(output_path, format='wav')
    return output_path


def transcribe_google(audio_path, language='zh-CN'):
    r = sr.Recognizer()
    with sr.AudioFile(audio_path) as source:
        audio_data = r.record(source)
        try:
            text = r.recognize_google(audio_data, language=language)
            return text, "google"
        except sr.UnknownValueError:
            return "", "google"
        except sr.RequestError as e:
            print(f"Google ASR request failed: {e}")
            return "", "google"


def transcribe_whisper(audio_path, language='zh', model_size='base'):
    global _whisper_model
    if _whisper_model is None:
        import whisper
        print(f"Loading Whisper model ({model_size})...")
        _whisper_model = whisper.load_model(model_size)
    initial_prompt = "以下是普通话的句子。" if language == 'zh' else None
    result = _whisper_model.transcribe(audio_path, language=language, initial_prompt=initial_prompt)
    return result["text"].strip(), f"whisper-{model_size}"


def transcribe_funasr(audio_path):
    try:
        from funasr import AutoModel
        print("Loading FunASR Paraformer model...")
        model = AutoModel(model="paraformer-zh", vad_model="fsmn-vad", punc_model="ct-punc")
        result = model.generate(input=audio_path)
        text = result[0]["text"]
        return text, "funasr"
    except ImportError:
        print("FunASR not installed. Install with: pip install funasr modelscope")
        return "", "funasr"
    except Exception as e:
        print(f"FunASR error: {e}")
        return "", "funasr"


def transcribe_audio(audio_path, language='zh-CN', engine='auto', model_size='base'):
    if engine == 'google':
        return transcribe_google(audio_path, language)
    elif engine == 'whisper':
        lang_map = {'zh-CN': 'zh', 'en-US': 'en', 'ja-JP': 'ja', 'ko-KR': 'ko'}
        whisper_lang = lang_map.get(language, language.split('-')[0])
        return transcribe_whisper(audio_path, whisper_lang, model_size)
    elif engine == 'funasr':
        return transcribe_funasr(audio_path)
    else:
        text, source = transcribe_google(audio_path, language)
        if text:
            return text, source
        print("Falling back to Whisper...")
        lang_map = {'zh-CN': 'zh', 'en-US': 'en', 'ja-JP': 'ja', 'ko-KR': 'ko'}
        whisper_lang = lang_map.get(language, language.split('-')[0])
        return transcribe_whisper(audio_path, whisper_lang, model_size)


def main(input_audio, language='zh-CN', output_text=None, engine='auto', model_size='base'):
    print(f"Processing audio file: {input_audio}")
    print(f"Language: {language}, Engine: {engine}, Model: {model_size}")

    vad_temp_path = "/tmp/vad_converted.wav"
    convert_to_vad_format(input_audio, vad_temp_path)

    audio, sample_rate, num_channels, sample_width = read_wave(vad_temp_path)

    vad = webrtcvad.Vad(3)
    frames = frame_generator(30, audio, sample_rate)
    frames = list(frames)

    segments = []
    for i, (segment, start, end) in enumerate(vad_collector(sample_rate, 30, 300, vad, frames)):
        segment_path = f"/tmp/segment_{i}.wav"
        write_wave(segment_path, segment, sample_rate)
        print(f"Found speech segment {i}: {start:.2f}s - {end:.2f}s")
        segments.append(segment_path)

    if not segments:
        print("No speech segments detected")
        if output_text:
            with open(output_text, 'w', encoding='utf-8') as f:
                f.write("")
        return ""

    full_text = ""
    used_engine = ""
    for i, segment_path in enumerate(segments):
        text, source = transcribe_audio(segment_path, language, engine, model_size)
        used_engine = source
        if text:
            full_text += text + " "
            print(f"Segment {i} [{source}]: {text}")

    full_text = full_text.strip()

    if language.startswith('zh') and engine != 'funasr':
        simplified_text = convert_traditional_to_simplified(full_text)
        if simplified_text != full_text:
            print(f"\nFull transcription (via {used_engine}):\n{full_text}")
            print(f"\nSimplified Chinese:\n{simplified_text}")
            full_text = simplified_text
        else:
            print(f"\nFull transcription (via {used_engine}):\n{full_text}")
    else:
        print(f"\nFull transcription (via {used_engine}):\n{full_text}")

    if output_text:
        with open(output_text, 'w', encoding='utf-8') as f:
            f.write(full_text)
        print(f"Transcription saved to: {output_text}")

    for seg_path in segments:
        os.remove(seg_path)
    os.remove(vad_temp_path)

    return full_text


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Speech transcription with VAD and ASR')
    parser.add_argument('input', help='Input WAV audio file path')
    parser.add_argument('--language', '-l', default='zh-CN', help='Language code (default: zh-CN)')
    parser.add_argument('--output', '-o', help='Output text file path')
    parser.add_argument('--engine', '-e', default='auto', choices=['google', 'whisper', 'funasr', 'auto'],
                        help='ASR engine: google, whisper, funasr, or auto (default: auto)')
    parser.add_argument('--model', '-m', default='base',
                        choices=['tiny', 'base', 'small', 'medium', 'large', 'large-v2', 'large-v3'],
                        help='Whisper model size (default: base)')
    args = parser.parse_args()

    main(args.input, args.language, args.output, args.engine, args.model)