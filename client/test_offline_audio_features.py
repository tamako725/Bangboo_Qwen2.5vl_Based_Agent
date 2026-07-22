import unittest

import numpy as np

from offline_audio_features import LoudNoiseDetector, extract_emotion_from_raw_text


class OfflineAudioFeatureTests(unittest.TestCase):
    def test_sensevoice_emotion_tags_are_mapped(self):
        self.assertEqual(
            extract_emotion_from_raw_text("<|zh|><|HAPPY|><|Speech|>你好"), "happy"
        )
        self.assertEqual(extract_emotion_from_raw_text("普通文本"), "unknown")

    def test_loud_noise_uses_warmup_and_edge_trigger(self):
        detector = LoudNoiseDetector(ratio=5.0, warmup_frames=3, baseline_floor=0.001)
        quiet = np.full(512, 0.01, dtype=np.float32)
        loud = np.full(512, 0.2, dtype=np.float32)
        self.assertFalse(detector.update(quiet, 0.0)[0])
        self.assertFalse(detector.update(quiet, 0.1)[0])
        self.assertFalse(detector.update(quiet, 0.2)[0])
        self.assertTrue(detector.update(loud, 0.3)[0])
        self.assertFalse(detector.update(loud, 0.4)[0])


if __name__ == "__main__":
    unittest.main()
