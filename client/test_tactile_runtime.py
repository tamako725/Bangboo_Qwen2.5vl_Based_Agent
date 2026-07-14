import os
import unittest

from tactile_runtime import DEFAULT_LINE_D_PATH, load_line_d


@unittest.skipUnless(os.path.isfile(DEFAULT_LINE_D_PATH), "line D module is not available")
class UpdatedLineDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.line_d = load_line_d()

    def test_shake_detector_exposes_continuous_intensity_and_count(self):
        detector = self.line_d.ShakeDetector()
        now = 0.0
        for _ in range(self.line_d.SHAKE_WARMUP_SAMPLES):
            detector.update(0.5, 0.3, 0.2, now)
            now += 0.01
        self.assertTrue(detector.update(100.0, 0.0, 0.0, now))
        self.assertTrue(detector.intensity_active)
        self.assertEqual(detector.trigger_count, 1)
        now += 0.05
        self.assertFalse(detector.update(100.0, 0.0, 0.0, now))
        self.assertTrue(detector.intensity_active)
        self.assertEqual(detector.trigger_count, 1)

    def test_being_carried_uses_configured_confirmation_duration(self):
        detector = self.line_d.MovementDetector()
        now = 0.0
        result = False
        steps = int(self.line_d.BEING_CARRIED_PICKUP_MIN_SECONDS / 0.05) + 2
        for index in range(steps):
            result = detector.update(
                20.0, 0.0, 0.0,
                index * 0.2, 0.0,
                False,
                now,
            )
            now += 0.05
        self.assertTrue(result)

    def test_recent_shake_suppresses_being_carried_confirmation(self):
        detector = self.line_d.MovementDetector()
        now = 0.0
        result = False
        steps = int((self.line_d.BEING_CARRIED_PICKUP_MIN_SECONDS + 0.5) / 0.05)
        for index in range(steps):
            result = detector.update(
                20.0, 0.0, 0.0,
                index * 0.2, 0.0,
                index == 0,
                now,
            )
            now += 0.05
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()
