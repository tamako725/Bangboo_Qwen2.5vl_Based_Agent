import unittest

import cv2
import numpy as np

from primary_user_cropper import (
    OCCLUSION_BASELINE_MAX_STALE_SECONDS,
    _CameraOcclusionDetector,
    _PrimaryUserTracker,
)


def person(height, confidence=0.9, face_area_ratio=0.2):
    return {
        "bbox": (0.0, 0.0, 100.0, float(height)),
        "area_ratio": 0.2,
        "face_area_ratio": face_area_ratio,
        "conf": confidence,
    }


class PrimaryUserTrackerVisionStateTests(unittest.TestCase):
    def test_primary_selection_uses_face_area_not_body_area(self):
        tracker = _PrimaryUserTracker()
        large_body_without_face = {
            "bbox": (0.0, 0.0, 300.0, 300.0), "area_ratio": 0.8,
            "face_area_ratio": 0.0, "conf": 0.9,
        }
        smaller_body_with_face = {
            "bbox": (310.0, 0.0, 450.0, 240.0), "area_ratio": 0.2,
            "face_area_ratio": 0.03, "conf": 0.9,
        }
        primary = tracker.update(
            [large_body_without_face, smaller_body_with_face], 0.01, 0.0
        )
        self.assertEqual(primary["bbox"], smaller_body_with_face["bbox"])

    def test_b4_approaching_trend(self):
        tracker = _PrimaryUserTracker()
        tracker.update([person(100)], 0.1, 0.0)
        tracker.update([person(105)], 0.1, 0.2)
        tracker.update([person(120)], 0.1, 0.4)
        self.assertEqual(tracker.get_distance_trend(), "approaching")

    def test_b4_distance_levels(self):
        tracker = _PrimaryUserTracker()
        tracker.update([person(75)], 0.1, 0.0)
        self.assertEqual(tracker.get_distance_level(), "near")

    def test_camera_motion_prediction_preserves_iou_track(self):
        tracker = _PrimaryUserTracker()
        tracker.update([person(100)], 0.1, 0.0)
        shifted = {
            "bbox": (200.0, 0.0, 300.0, 100.0),
            "area_ratio": 0.2,
            "face_area_ratio": 0.2,
            "conf": 0.9,
        }
        primary = tracker.update(
            [shifted],
            0.1,
            0.1,
            predicted_primary_bbox=shifted["bbox"],
            frame_size=(500, 200),
            allow_height_update=False,
        )
        self.assertEqual(primary["bbox"], shifted["bbox"])
        self.assertIsNone(tracker.lost_since)


class CameraOcclusionDetectorTests(unittest.TestCase):
    @staticmethod
    def textured_hsv(hue, saturation, low_value=100, high_value=240, size=80):
        rows, columns = np.indices((size, size))
        values = np.where((rows + columns) % 2, low_value, high_value).astype(np.uint8)
        hsv = np.dstack((
            np.full_like(values, hue),
            np.full_like(values, saturation),
            values,
        ))
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def test_missing_person_is_debug_only_not_an_occlusion_vote(self):
        detector = _CameraOcclusionDetector()
        warm_textured_frame = self.textured_hsv(10, 150)

        is_occluded = False
        debug = None
        for index in range(8):
            is_occluded, debug = detector.update(
                warm_textured_frame, person_present=False, now=index * 0.1
            )

        self.assertFalse(is_occluded)
        self.assertGreaterEqual(debug["detection_fail_streak"], 5)
        self.assertEqual(debug["signals_hit"], 1)

    def test_dark_and_blurry_frame_is_occluded(self):
        detector = _CameraOcclusionDetector()
        normal_frame = self.textured_hsv(90, 180)
        detector.update(normal_frame, person_present=True, now=0.0)

        dark_blurry_frame = np.zeros_like(normal_frame)
        is_occluded, debug = detector.update(
            dark_blurry_frame, person_present=False, now=0.1
        )

        self.assertTrue(is_occluded)
        self.assertEqual(debug["signals_hit"], 2)

    def test_clearly_visible_primary_face_suppresses_occlusion(self):
        detector = _CameraOcclusionDetector()
        normal_frame = self.textured_hsv(90, 180)
        detector.update(normal_frame, person_present=True, now=0.0)
        dark_blurry_frame = np.zeros_like(normal_frame)
        is_occluded, debug = detector.update(
            dark_blurry_frame, person_present=True, now=0.1,
            primary_user_face_area_ratio=0.02,
        )
        self.assertFalse(is_occluded)
        self.assertTrue(debug["face_clearly_visible"])

    def test_frozen_brightness_baseline_eventually_recalibrates(self):
        detector = _CameraOcclusionDetector()
        normal_frame = self.textured_hsv(90, 180)
        dark_blurry_frame = np.zeros_like(normal_frame)
        detector.update(normal_frame, person_present=True, now=0.0)
        detector.update(dark_blurry_frame, person_present=False, now=1.0)

        detector.update(
            dark_blurry_frame,
            person_present=False,
            now=1.0 + OCCLUSION_BASELINE_MAX_STALE_SECONDS,
        )
        is_occluded, debug = detector.update(
            dark_blurry_frame,
            person_present=False,
            now=1.1 + OCCLUSION_BASELINE_MAX_STALE_SECONDS,
        )

        self.assertFalse(is_occluded)
        self.assertEqual(debug["signals_hit"], 1)

    def test_camera_motion_suppresses_false_occlusion_and_baseline_update(self):
        detector = _CameraOcclusionDetector()
        normal_frame = self.textured_hsv(90, 180)
        detector.update(normal_frame, person_present=True, now=0.0)
        baseline = detector.brightness_baseline
        dark_blurry_frame = np.zeros_like(normal_frame)
        is_occluded, debug = detector.update(
            dark_blurry_frame,
            person_present=False,
            now=0.1,
            camera_moving=True,
        )
        self.assertFalse(is_occluded)
        self.assertTrue(debug["suppressed_by_camera_motion"])
        self.assertEqual(detector.brightness_baseline, baseline)


if __name__ == "__main__":
    unittest.main()
