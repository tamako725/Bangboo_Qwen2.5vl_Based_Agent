import unittest

import numpy as np

from speech_processor import SpeechProcessor, analyze_speech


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

    def test_stop_phrases_have_highest_intent_priority(self):
        for text in ("停下来", "停止", "别动", "邦布停下来", "你能停下来吗", "不要继续"):
            with self.subTest(text=text):
                self.assertEqual(analyze_speech(text)["intent"], "command_stop")

    def test_continue_phrase_is_not_misclassified_as_stop(self):
        self.assertNotEqual(analyze_speech("不要停，继续")["intent"], "command_stop")

    def test_direct_insults_are_verbal_abuse_not_teasing(self):
        for text in ("你真傻", "笨蛋机器人", "你这个蠢货", "你真垃圾", "废物机器人", "邦布你真垃圾"):
            with self.subTest(text=text):
                self.assertEqual(analyze_speech(text)["intent"], "verbal_abuse")

    def test_explicit_joking_stays_teasing(self):
        self.assertEqual(analyze_speech("哈哈，逗你的啦")["intent"], "teasing")

    def test_verbal_abuse_rule_is_not_overridden_by_embedding_classifier(self):
        class WrongClassifier:
            def classify(self, text):
                return "teasing", 0.99

        processor, _ = self.make_processor(transcript="你真垃圾")
        processor.intent_classifier = WrongClassifier()
        processor.process_audio_chunk(SAMPLE_RATE, frames(3000, 20))
        processor.process_audio_chunk(SAMPLE_RATE, frames(0, 15))
        result = processor.check_and_extract_completed_sentence()
        self.assertEqual(result["semantic_intent"], "verbal_abuse")
        self.assertEqual(result["semantic_intent_confidence"], 1.0)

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

    def test_cloud_mode_skips_keyword_rule_intent_and_bge(self):
        class CountingClassifier:
            def __init__(self):
                self.calls = 0

            def classify(self, text):
                self.calls += 1
                return "praise", 0.99

        processor, _ = self.make_processor(transcript="你好帮布，你真棒")
        classifier = CountingClassifier()
        processor.intent_classifier = classifier
        processor.process_audio_chunk(SAMPLE_RATE, frames(3000, 20))
        processor.process_audio_chunk(SAMPLE_RATE, frames(0, 15))

        result = processor.check_and_extract_completed_sentence(
            local_semantics_enabled=False
        )
        self.assertEqual(result["keyword"], "")
        self.assertEqual(result["semantic_intent"], "unknown")
        self.assertFalse(result["_local_semantics_applied"])
        self.assertEqual(classifier.calls, 0)

        fallback = processor.enrich_with_local_semantics(result)
        self.assertEqual(fallback["keyword"], "邦布")
        self.assertEqual(fallback["semantic_intent"], "praise")
        self.assertTrue(fallback["_local_semantics_applied"])
        self.assertEqual(classifier.calls, 1)

    def test_cloud_mode_keeps_local_command_stop_safety_rule(self):
        processor, _ = self.make_processor(transcript="邦布停下来")
        processor.process_audio_chunk(SAMPLE_RATE, frames(3000, 20))
        processor.process_audio_chunk(SAMPLE_RATE, frames(0, 15))
        result = processor.check_and_extract_completed_sentence(
            local_semantics_enabled=False
        )
        self.assertEqual(result["semantic_intent"], "command_stop")
        self.assertFalse(result["_local_semantics_applied"])


if __name__ == "__main__":
    unittest.main()
