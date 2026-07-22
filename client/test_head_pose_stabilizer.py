import json
import math
import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from head_pose_stabilizer import HeadPose, HeadPoseStabilizer, JsonHeadPoseProvider


class HeadPoseStabilizerTests(unittest.TestCase):
    def setUp(self):
        self.stabilizer = HeadPoseStabilizer(
            fx=500.0, fy=500.0, cx=319.5, cy=239.5,
            moving_threshold_degrees_per_second=10.0,
        )
        self.neutral = HeadPose(0.0, 0.0, 0.0, 0.0)

    def test_identical_pose_produces_identity_homography(self):
        homography = self.stabilizer.homography(
            self.neutral, self.neutral, 640, 480
        )
        np.testing.assert_allclose(homography, np.eye(3), atol=1e-9)

    def test_warp_round_trip_recovers_central_points(self):
        turned = HeadPose(math.radians(5.0), math.radians(-3.0), 0.0, 0.1)
        forward = self.stabilizer.homography(self.neutral, turned, 640, 480)
        backward = self.stabilizer.homography(turned, self.neutral, 640, 480)
        points = np.array(([[250.0, 180.0], [390.0, 300.0]],), dtype=np.float32)
        recovered = cv2.perspectiveTransform(
            cv2.perspectiveTransform(points, forward), backward
        )
        np.testing.assert_allclose(recovered, points, atol=1e-3)

    def test_motion_threshold_uses_full_rotation(self):
        small = HeadPose(math.radians(0.4), 0.0, 0.0, 0.1)
        large = HeadPose(0.0, math.radians(2.0), 0.0, 0.1)
        self.assertFalse(self.stabilizer.is_moving(self.neutral, small))
        self.assertTrue(self.stabilizer.is_moving(self.neutral, large))

    def test_warp_reports_missing_border_as_invalid(self):
        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        turned = HeadPose(math.radians(15.0), 0.0, 0.0, 0.1)
        aligned, mask, valid_ratio = self.stabilizer.warp(
            frame, self.neutral, turned
        )
        self.assertEqual(aligned.shape, frame.shape)
        self.assertEqual(mask.shape, frame.shape[:2])
        self.assertLess(valid_ratio, 1.0)
        self.assertGreater(valid_ratio, 0.5)


class JsonHeadPoseProviderTests(unittest.TestCase):
    def test_reads_fresh_degree_payload_as_radians(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "pose.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({
                    "yaw": 90.0, "pitch": 0.0, "roll": 0.0,
                    "timestamp": time.time(),
                }, handle)
            pose = JsonHeadPoseProvider(path).read(captured_at=12.0)
        self.assertAlmostEqual(pose.yaw, math.pi / 2.0)
        self.assertEqual(pose.captured_at, 12.0)

    def test_rejects_stale_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "pose.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({
                    "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                    "timestamp": time.time() - 10.0,
                }, handle)
            pose = JsonHeadPoseProvider(path, max_age_seconds=0.1).read()
        self.assertIsNone(pose)


if __name__ == "__main__":
    unittest.main()
