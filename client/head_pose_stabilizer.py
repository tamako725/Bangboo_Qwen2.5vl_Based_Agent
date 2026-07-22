"""Head-pose based rotational image stabilization.

The pose convention used here is the OpenCV camera coordinate system: x points
right, y points down, and z points forward.  Positive yaw, pitch, and roll are
rotations about +y, +x, and +z respectively.  A pose describes the camera's
orientation in a fixed robot/body frame.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class HeadPose:
    yaw: float
    pitch: float
    roll: float
    captured_at: float


class JsonHeadPoseProvider:
    """Read the latest head pose from a JSON file written by the controller.

    Expected payload (angles default to degrees):
    {"yaw": 12.3, "pitch": -4.5, "roll": 0.0, "timestamp": 1760000000.0}
    The timestamp is optional, but strongly recommended so stale controller
    values can be rejected.
    """

    def __init__(self, path: str, max_age_seconds: float = 0.25,
                 angles_in_degrees: bool = True):
        self.path = os.path.abspath(path)
        self.max_age_seconds = max_age_seconds
        self.angles_in_degrees = angles_in_degrees

    def read(self, captured_at: Optional[float] = None) -> Optional[HeadPose]:
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            timestamp = payload.get("timestamp")
            if timestamp is not None and abs(time.time() - float(timestamp)) > self.max_age_seconds:
                return None
            scale = math.pi / 180.0 if self.angles_in_degrees else 1.0
            return HeadPose(
                yaw=float(payload["yaw"]) * scale,
                pitch=float(payload["pitch"]) * scale,
                roll=float(payload["roll"]) * scale,
                captured_at=time.monotonic() if captured_at is None else captured_at,
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None


class HeadPoseStabilizer:
    def __init__(self, fx: Optional[float] = None, fy: Optional[float] = None,
                 cx: Optional[float] = None, cy: Optional[float] = None,
                 horizontal_fov_degrees: float = 70.0,
                 moving_threshold_degrees_per_second: float = 15.0,
                 min_valid_ratio: float = 0.65):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.horizontal_fov_degrees = horizontal_fov_degrees
        self.moving_threshold_radians_per_second = math.radians(
            moving_threshold_degrees_per_second
        )
        self.min_valid_ratio = min_valid_ratio

    @classmethod
    def from_environment(cls):
        def optional_float(name):
            value = os.environ.get(name, "").strip()
            return float(value) if value else None

        return cls(
            fx=optional_float("BOMB_CAMERA_FX"),
            fy=optional_float("BOMB_CAMERA_FY"),
            cx=optional_float("BOMB_CAMERA_CX"),
            cy=optional_float("BOMB_CAMERA_CY"),
            horizontal_fov_degrees=float(os.environ.get("BOMB_CAMERA_HFOV_DEGREES", "70")),
            moving_threshold_degrees_per_second=float(
                os.environ.get("BOMB_HEAD_MOVING_THRESHOLD_DPS", "15")
            ),
            min_valid_ratio=float(os.environ.get("BOMB_STABILIZATION_MIN_VALID_RATIO", "0.65")),
        )

    @staticmethod
    def rotation(pose: HeadPose) -> np.ndarray:
        sy, cy = math.sin(pose.yaw), math.cos(pose.yaw)
        sp, cp = math.sin(pose.pitch), math.cos(pose.pitch)
        sr, cr = math.sin(pose.roll), math.cos(pose.roll)
        yaw = np.array(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)))
        pitch = np.array(((1.0, 0.0, 0.0), (0.0, cp, -sp), (0.0, sp, cp)))
        roll = np.array(((cr, -sr, 0.0), (sr, cr, 0.0), (0.0, 0.0, 1.0)))
        return yaw @ pitch @ roll

    def camera_matrix(self, width: int, height: int) -> np.ndarray:
        fallback_focal = width / (2.0 * math.tan(math.radians(self.horizontal_fov_degrees) / 2.0))
        fx = self.fx if self.fx is not None else fallback_focal
        fy = self.fy if self.fy is not None else fallback_focal
        cx = self.cx if self.cx is not None else (width - 1) / 2.0
        cy = self.cy if self.cy is not None else (height - 1) / 2.0
        return np.array(((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0)))

    def homography(self, source_pose: HeadPose, target_pose: HeadPose,
                   width: int, height: int) -> np.ndarray:
        intrinsic = self.camera_matrix(width, height)
        relative_rotation = self.rotation(target_pose).T @ self.rotation(source_pose)
        homography = intrinsic @ relative_rotation @ np.linalg.inv(intrinsic)
        return homography / homography[2, 2]

    def angular_difference(self, first: HeadPose, second: HeadPose) -> float:
        relative = self.rotation(second).T @ self.rotation(first)
        cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
        return float(math.acos(cosine))

    def is_moving(self, first: Optional[HeadPose], second: Optional[HeadPose]) -> bool:
        if first is None or second is None:
            return False
        elapsed = second.captured_at - first.captured_at
        if elapsed <= 0:
            return False
        return (
            self.angular_difference(first, second) / elapsed
            >= self.moving_threshold_radians_per_second
        )

    def warp(self, frame: np.ndarray, source_pose: HeadPose,
             target_pose: HeadPose) -> tuple[np.ndarray, np.ndarray, float]:
        height, width = frame.shape[:2]
        homography = self.homography(source_pose, target_pose, width, height)
        aligned = cv2.warpPerspective(
            frame, homography, (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask = cv2.warpPerspective(
            np.full((height, width), 255, dtype=np.uint8),
            homography, (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_ratio = float(np.count_nonzero(mask)) / mask.size
        return aligned, mask, valid_ratio


def transform_bbox(bbox, homography, frame_width, frame_height):
    x1, y1, x2, y2 = bbox
    corners = np.array((((x1, y1), (x2, y1), (x2, y2), (x1, y2)),), dtype=np.float32)
    transformed = cv2.perspectiveTransform(corners, homography)[0]
    tx1, ty1 = transformed.min(axis=0)
    tx2, ty2 = transformed.max(axis=0)
    return (
        float(np.clip(tx1, 0, frame_width - 1)),
        float(np.clip(ty1, 0, frame_height - 1)),
        float(np.clip(tx2, 0, frame_width)),
        float(np.clip(ty2, 0, frame_height)),
    )
