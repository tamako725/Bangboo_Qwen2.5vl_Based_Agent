import os
import time
import unittest
from types import SimpleNamespace

import numpy as np

from local_gesture_runtime import (
    EMOTION_CONFIDENCE_THRESHOLD_DEFAULT,
    EMOTION_CONFIDENCE_THRESHOLD_HAPPY,
    EMOTION_CONFIDENCE_THRESHOLD_NEGATIVE,
    EMOTION_CONFIDENCE_THRESHOLD_SURPRISE,
    EMOTION_INFER_INTERVAL_SECONDS,
    EMOTION_MODEL_NAME,
    EMOTION_SMOOTHING_WINDOW_SECONDS,
    LocalGestureRuntime,
    TemporalGestureFilter,
    arms_form_x,
)


def pose_landmarks(crossed=True):
    points = [SimpleNamespace(x=0.0, y=0.0, visibility=1.0) for _ in range(17)]
    points[11] = SimpleNamespace(x=0.35, y=0.25, visibility=1.0)
    points[12] = SimpleNamespace(x=0.65, y=0.25, visibility=1.0)
    points[13] = SimpleNamespace(x=0.35, y=0.48, visibility=1.0)
    points[14] = SimpleNamespace(x=0.65, y=0.48, visibility=1.0)
    if crossed:
        points[15] = SimpleNamespace(x=0.68, y=0.34, visibility=1.0)
        points[16] = SimpleNamespace(x=0.32, y=0.34, visibility=1.0)
    else:
        points[15] = SimpleNamespace(x=0.30, y=0.62, visibility=1.0)
        points[16] = SimpleNamespace(x=0.70, y=0.62, visibility=1.0)
    return points


class LocalGestureTests(unittest.TestCase):
    def test_online_emotion_configuration_matches_rule_based_b6(self):
        self.assertEqual(EMOTION_MODEL_NAME, "enet_b2_7")
        self.assertEqual(EMOTION_INFER_INTERVAL_SECONDS, 0.6)
        self.assertEqual(EMOTION_SMOOTHING_WINDOW_SECONDS, 1.5)
        self.assertEqual(EMOTION_CONFIDENCE_THRESHOLD_HAPPY, 0.6)
        self.assertEqual(EMOTION_CONFIDENCE_THRESHOLD_SURPRISE, 0.8)
        self.assertEqual(EMOTION_CONFIDENCE_THRESHOLD_NEGATIVE, 0.8)
        self.assertEqual(EMOTION_CONFIDENCE_THRESHOLD_DEFAULT, 0.6)

    def test_crossed_forearms_form_x(self):
        self.assertTrue(arms_form_x(pose_landmarks(True)))
        self.assertFalse(arms_form_x(pose_landmarks(False)))

    def test_x_requires_temporal_confirmation(self):
        filter_ = TemporalGestureFilter(x_confirm_seconds=0.2)
        self.assertFalse(filter_.update("none", 0.0, True, 1.0)[2])
        self.assertTrue(filter_.update("none", 0.0, True, 1.21)[2])
        self.assertFalse(filter_.update("none", 0.0, False, 1.3)[2])

    def test_open_palm_majority_is_stable(self):
        filter_ = TemporalGestureFilter(window_seconds=0.5)
        filter_.update("open_palm", 0.9, False, 1.0)
        label, _, _ = filter_.update("open_palm", 0.8, False, 1.1)
        self.assertEqual(label, "open_palm")

    @unittest.skipUnless(
        os.environ.get("BOMB_RUN_MEDIAPIPE_SMOKE") == "1"
        and os.path.isfile(os.path.join(os.path.dirname(__file__), "model_cache", "gesture_recognizer.task")),
        "set BOMB_RUN_MEDIAPIPE_SMOKE=1 for the macOS native worker smoke test",
    )
    def test_worker_starts_and_processes_a_frame(self):
        runtime = LocalGestureRuntime(max_age_seconds=5.0)
        runtime.start()
        try:
            # First launch may build MediaPipe/Matplotlib native caches and load
            # three task graphs (hand, pose, face), especially on a new Mac.
            deadline = time.monotonic() + 60.0
            while runtime.status == "starting" and time.monotonic() < deadline:
                runtime.latest()
                time.sleep(0.05)
            self.assertIn(runtime.status, {"ready", "ready_without_pose"})
            captured_at = time.monotonic()
            runtime.submit(np.zeros((240, 320, 3), dtype=np.uint8), captured_at)
            while runtime.status != "running" and time.monotonic() < deadline:
                runtime.latest()
                time.sleep(0.05)
            self.assertEqual(runtime.status, "running")
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
