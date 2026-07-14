import unittest

import numpy as np

from speech_processor import SpeechProcessor


SAMPLE_RATE = 16000
FRAME_SAMPLES = SAMPLE_RATE * 30 // 1000


class EnergyVad:
    def is_speech(self, frame, sample_rate):
        samples = np.frombuffer(frame, dtype=np.int16)
        return bool(np.max(np.abs(samples)) >= 100)


def frames(amplitude, count):
    return np.full(FRAME_SAMPLES * count, amplitude, dtype=np.int16)


class SpeechProcessorTests(unittest.TestCase):
    def make_processor(self, transcript="这是一句完整的话"):
        calls = []

        def transcriber(audio, sample_rate):
            calls.append((audio.copy(), sample_rate))
            return transcript

        processor = SpeechProcessor(
            vad=EnergyVad(),
            transcriber=transcriber,
            min_rms=1200,
            end_silence_ms=400,
            min_voiced_ms=300,
        )
        return processor, calls

    def test_quiet_distant_speech_does_not_trigger(self):
        processor, calls = self.make_processor()

        self.assertFalse(processor.process_audio_chunk(SAMPLE_RATE, frames(600, 40)))
        self.assertFalse(processor.process_audio_chunk(SAMPLE_RATE, frames(0, 50)))
        self.assertIsNone(processor.check_and_extract_completed_sentence())
        self.assertEqual(calls, [])

    def test_short_pause_does_not_split_sentence(self):
        processor, calls = self.make_processor()

        self.assertTrue(processor.process_audio_chunk(SAMPLE_RATE, frames(3000, 25)))
        # 300 ms is shorter than the configured 400 ms sentence boundary.
        self.assertTrue(processor.process_audio_chunk(SAMPLE_RATE, frames(0, 10)))
        self.assertTrue(processor.process_audio_chunk(SAMPLE_RATE, frames(3000, 25)))
        self.assertFalse(processor.process_audio_chunk(SAMPLE_RATE, frames(0, 15)))

        result = processor.check_and_extract_completed_sentence()
        self.assertEqual(result["text"], "这是一句完整的话")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], SAMPLE_RATE)

    def test_400ms_pause_finishes_sentence(self):
        processor, calls = self.make_processor()

        self.assertTrue(processor.process_audio_chunk(SAMPLE_RATE, frames(3000, 20)))
        self.assertFalse(processor.process_audio_chunk(SAMPLE_RATE, frames(0, 14)))
        self.assertIsNotNone(processor.check_and_extract_completed_sentence())
        self.assertEqual(len(calls), 1)

    def test_filler_only_result_is_not_emitted(self):
        processor, calls = self.make_processor(transcript="嗯。")

        processor.process_audio_chunk(SAMPLE_RATE, frames(3000, 20))
        processor.process_audio_chunk(SAMPLE_RATE, frames(0, 15))

        self.assertIsNone(processor.check_and_extract_completed_sentence())
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
