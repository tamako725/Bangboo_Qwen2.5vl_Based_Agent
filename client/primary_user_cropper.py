"""YOLOv8 based primary-user selection and cropping for the camera client."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from head_pose_stabilizer import transform_bbox

# Keep Ultralytics settings/cache beside the project instead of under the user
# profile on C:. This must be set before importing ultralytics (loaded lazily).
os.environ.setdefault(
    "YOLO_CONFIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache", "ultralytics")
)


HEIGHT_WINDOW_SECONDS = 0.7
TREND_GROWTH_THRESHOLD = 1.15
TREND_SHRINK_THRESHOLD = 0.87
FACE_AREA_THRESHOLD = 0.01
YOLO_INFERENCE_IMGSZ = 416
DISTANCE_LEVEL_TOO_CLOSE = 0.50
DISTANCE_LEVEL_NEAR = 0.10
DISTANCE_LEVEL_MID = 0.02

OCCLUSION_BRIGHTNESS_DROP_RATIO = 0.5
OCCLUSION_BLUR_VARIANCE_THRESHOLD = 50.0
OCCLUSION_SKIN_RATIO_THRESHOLD = 0.6
OCCLUSION_DETECTION_FAIL_STREAK = 5
OCCLUSION_MIN_SIGNALS = 2
OCCLUSION_BASELINE_EMA_ALPHA = 0.05
OCCLUSION_BASELINE_MAX_STALE_SECONDS = 20.0


@dataclass(frozen=True)
class CropResult:
    image: Optional[np.ndarray]
    bbox: Optional[tuple[int, int, int, int]]
    confidence: float = 0.0
    vision_state: Optional[dict] = None


def _area_ratio(bbox, frame_width, frame_height):
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / (frame_width * frame_height)


def _iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    if intersection == 0:
        return 0.0
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


class _PrimaryUserTracker:
    """The B.3 IoU/loss/switch logic reused from line_b_dev.py."""

    def __init__(self, iou_threshold=0.3, lost_tolerance=0.8,
                 switch_margin=1.2, switch_delay=1.5):
        self.iou_threshold = iou_threshold
        self.lost_tolerance = lost_tolerance
        self.switch_margin = switch_margin
        self.switch_delay = switch_delay
        self.primary = None
        self.lost_since = None
        self.switch_candidate = None
        self.switch_candidate_since = None
        self.height_history = deque()
        self.identity_version = 0

    def _reset_height_history(self):
        self.height_history.clear()
        self.identity_version += 1

    def _push_height_sample(self, bbox, now):
        height = max(0.0, bbox[3] - bbox[1])
        self.height_history.append((now, height))
        while self.height_history and now - self.height_history[0][0] > HEIGHT_WINDOW_SECONDS:
            self.height_history.popleft()

    def get_distance_trend(self):
        if len(self.height_history) < 2:
            return "unknown"
        earliest_time, earliest_height = self.height_history[0]
        latest_time, latest_height = self.height_history[-1]
        if latest_time - earliest_time < HEIGHT_WINDOW_SECONDS * 0.5 or earliest_height <= 0:
            return "unknown"
        growth = latest_height / earliest_height
        if growth > TREND_GROWTH_THRESHOLD:
            return "approaching"
        if growth < TREND_SHRINK_THRESHOLD:
            return "leaving"
        return "stable"

    def get_distance_level(self):
        if self.primary is None:
            return "unknown"
        face_area_ratio = self.primary.get("face_area_ratio", 0.0)
        if face_area_ratio > DISTANCE_LEVEL_TOO_CLOSE:
            return "too_close"
        if face_area_ratio > DISTANCE_LEVEL_NEAR:
            return "near"
        if face_area_ratio > DISTANCE_LEVEL_MID:
            return "mid"
        return "far"

    def update(self, persons, area_threshold, now, predicted_primary_bbox=None,
               frame_size=None, allow_height_update=True):
        if self.primary is not None and predicted_primary_bbox is not None:
            width, height = frame_size
            self.primary = {
                **self.primary,
                "bbox": predicted_primary_bbox,
                "area_ratio": _area_ratio(predicted_primary_bbox, width, height),
            }
        candidates = [
            p for p in persons
            if p.get("face_area_ratio", 0.0) > area_threshold
        ]
        if self.primary is None:
            if candidates:
                self.primary = max(candidates, key=lambda p: p["face_area_ratio"])
                self._reset_height_history()
                if allow_height_update:
                    self._push_height_sample(self.primary["bbox"], now)
            return self.primary

        best_match = max(persons, key=lambda p: _iou(self.primary["bbox"], p["bbox"]), default=None)
        best_iou = _iou(self.primary["bbox"], best_match["bbox"]) if best_match else 0.0
        if best_match is not None and best_iou > self.iou_threshold:
            self.primary = best_match
            self.lost_since = None
            if allow_height_update:
                self._push_height_sample(self.primary["bbox"], now)
        elif self.lost_since is None:
            self.lost_since = now

        if self.lost_since is not None:
            if now - self.lost_since < self.lost_tolerance:
                return self.primary
            self.primary = max(candidates, key=lambda p: p["face_area_ratio"], default=None)
            self.lost_since = None
            self.switch_candidate = None
            self.switch_candidate_since = None
            self._reset_height_history()
            if self.primary is not None and allow_height_update:
                self._push_height_sample(self.primary["bbox"], now)
            return self.primary

        challengers = [
            p for p in candidates
            if p["bbox"] != self.primary["bbox"]
            and p["face_area_ratio"]
            > self.primary.get("face_area_ratio", 0.0) * self.switch_margin
        ]
        challenger = max(challengers, key=lambda p: p["face_area_ratio"], default=None)
        if challenger is None:
            self.switch_candidate = None
            self.switch_candidate_since = None
        else:
            same = self.switch_candidate is not None and _iou(
                self.switch_candidate["bbox"], challenger["bbox"]
            ) > self.iou_threshold
            if not same:
                self.switch_candidate = challenger
                self.switch_candidate_since = now
            elif now - self.switch_candidate_since >= self.switch_delay:
                self.primary = challenger
                self.switch_candidate = None
                self.switch_candidate_since = None
                self._reset_height_history()
                if allow_height_update:
                    self._push_height_sample(self.primary["bbox"], now)
        return self.primary


class _CameraOcclusionDetector:
    """B.8 full-frame occlusion voting aligned with the latest line_b_dev.py."""

    def __init__(self):
        self.brightness_baseline = None
        self.detection_fail_streak = 0
        self._baseline_frozen_since = None

    def update(self, frame, person_present, now, camera_moving=False,
               primary_user_face_area_ratio=0.0):
        self.detection_fail_streak = 0 if person_present else self.detection_fail_streak + 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        skin_mask = cv2.inRange(
            hsv,
            np.array([0, 60, 60], dtype=np.uint8),
            np.array([20, 180, 255], dtype=np.uint8),
        )
        skin_ratio = float(np.count_nonzero(skin_mask)) / skin_mask.size
        if self.brightness_baseline is None:
            self.brightness_baseline = brightness

        if camera_moving:
            return False, {
                "brightness": brightness,
                "blur_variance": blur_variance,
                "skin_ratio": skin_ratio,
                "signals_hit": 0,
                "detection_fail_streak": self.detection_fail_streak,
                "suppressed_by_camera_motion": True,
            }

        signals_hit = sum((
            self.brightness_baseline > 0
            and brightness < self.brightness_baseline * OCCLUSION_BRIGHTNESS_DROP_RATIO,
            blur_variance < OCCLUSION_BLUR_VARIANCE_THRESHOLD,
            skin_ratio > OCCLUSION_SKIN_RATIO_THRESHOLD,
        ))
        face_clearly_visible = primary_user_face_area_ratio > FACE_AREA_THRESHOLD
        is_occluded = signals_hit >= OCCLUSION_MIN_SIGNALS and not face_clearly_visible
        if not is_occluded:
            self._baseline_frozen_since = None
            alpha = OCCLUSION_BASELINE_EMA_ALPHA
            self.brightness_baseline = (
                (1 - alpha) * self.brightness_baseline + alpha * brightness
            )
        else:
            if self._baseline_frozen_since is None:
                self._baseline_frozen_since = now
            elif now - self._baseline_frozen_since >= OCCLUSION_BASELINE_MAX_STALE_SECONDS:
                self.brightness_baseline = brightness
                self._baseline_frozen_since = now

        return is_occluded, {
            "brightness": brightness,
            "blur_variance": blur_variance,
            "skin_ratio": skin_ratio,
            "signals_hit": signals_hit,
            # Debug only: absence of a person is no longer an occlusion vote.
            "detection_fail_streak": self.detection_fail_streak,
            "face_clearly_visible": face_clearly_visible,
        }


class PrimaryUserCropper:
    def __init__(self, model_path, confidence=0.5, area_threshold=0.1,
                 padding_ratio=0.0):
        self.model_path = os.path.abspath(model_path)
        self.confidence = confidence
        self.area_threshold = area_threshold
        self.padding_ratio = padding_ratio
        self._model = None
        self._tracker = _PrimaryUserTracker()
        self._occlusion_detector = _CameraOcclusionDetector()
        self._face_scout = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            if not os.path.isfile(self.model_path):
                raise FileNotFoundError(
                    f"YOLO model not found: {self.model_path}. "
                    "Place yolov8n.pt there before starting the client."
                )
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)

    def _load_face_scout(self):
        if self._face_scout is not None:
            return
        cv2_data = getattr(cv2, "data", None)
        cascade_dir = getattr(cv2_data, "haarcascades", "")
        if not cascade_dir:
            return
        scout = cv2.CascadeClassifier(os.path.join(
            cascade_dir, "haarcascade_frontalface_default.xml"
        ))
        self._face_scout = None if scout.empty() else scout

    def _detect_candidate_faces(self, frame, boxes):
        self._load_face_scout()
        if self._face_scout is None:
            return [None] * len(boxes)
        frame_height, frame_width = frame.shape[:2]
        detected = []
        for body_bbox in boxes:
            x1, y1, x2, y2 = (
                max(0, int(body_bbox[0])), max(0, int(body_bbox[1])),
                min(frame_width, int(body_bbox[2])),
                min(frame_height, int(body_bbox[3])),
            )
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                detected.append(None)
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            faces = self._face_scout.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
            )
            if len(faces) == 0:
                detected.append(None)
                continue
            fx, fy, fw, fh = max(faces, key=lambda item: item[2] * item[3])
            detected.append((x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh))
        return detected

    def crop(self, frame, now=None, camera_motion_homography=None,
             camera_moving=False):
        if frame is None or frame.size == 0:
            return CropResult(None, None, vision_state={})
        with self._lock:
            now = now if now is not None else time.monotonic()
            self._load_model()
            height, width = frame.shape[:2]
            results = self._model(
                frame, classes=[0], conf=self.confidence,
                imgsz=YOLO_INFERENCE_IMGSZ, verbose=False,
            )
            raw_persons = []
            for box in results[0].boxes:
                bbox = tuple(box.xyxy[0].tolist())
                raw_persons.append({
                    "bbox": bbox,
                    "area_ratio": _area_ratio(bbox, width, height),
                    "conf": float(box.conf[0].item()),
                })
            eligible = [person for person in raw_persons if person["area_ratio"] > self.area_threshold]
            face_boxes = self._detect_candidate_faces(
                frame, [person["bbox"] for person in eligible]
            )
            for person, face_bbox in zip(eligible, face_boxes):
                person["face_bbox"] = face_bbox
                person["face_area_ratio"] = (
                    _area_ratio(face_bbox, width, height) if face_bbox else 0.0
                )
            persons = []
            eligible_ids = {id(person) for person in eligible}
            for person in raw_persons:
                if id(person) not in eligible_ids:
                    person["face_bbox"] = None
                    person["face_area_ratio"] = 0.0
                persons.append(person)
            predicted_primary_bbox = None
            if camera_motion_homography is not None and self._tracker.primary is not None:
                predicted_primary_bbox = transform_bbox(
                    self._tracker.primary["bbox"], camera_motion_homography, width, height
                )
            person_present = bool(persons)
            primary = self._tracker.update(
                persons,
                FACE_AREA_THRESHOLD,
                now,
                predicted_primary_bbox=predicted_primary_bbox,
                frame_size=(width, height),
                allow_height_update=not camera_moving,
            )
            primary_face_area_ratio = (
                primary.get("face_area_ratio", 0.0) if primary is not None else 0.0
            )
            is_occluded, occlusion_debug = self._occlusion_detector.update(
                frame, person_present, now, camera_moving=camera_moving,
                primary_user_face_area_ratio=primary_face_area_ratio,
            )
            vision_state = {
                "person_present": person_present,
                "primary_user_detected": primary is not None,
                "primary_user_track_id": (
                    f"user_{self._tracker.identity_version}" if primary is not None else "none"
                ),
                "primary_user_identity_version": self._tracker.identity_version,
                "distance_trend": self._tracker.get_distance_trend(),
                "distance_level": self._tracker.get_distance_level(),
                "primary_user_face_area_ratio": primary_face_area_ratio,
                "gesture": "cover_camera" if is_occluded else "none",
                "eye_contact": False,
                "face_emotion": "unknown",
                "is_occluded": is_occluded,
                "occlusion_debug": occlusion_debug,
                "interesting_event": is_occluded,
                "camera_moving": camera_moving,
                "motion_compensated": camera_motion_homography is not None,
                "confidence": primary.get("conf", 0.0) if primary is not None else 0.0,
                "detected_persons": [
                    {
                        "bbox": [float(value) for value in person["bbox"]],
                        "face_bbox": (
                            [float(value) for value in person["face_bbox"]]
                            if person.get("face_bbox") is not None else None
                        ),
                        "face_area_ratio": float(person.get("face_area_ratio", 0.0)),
                        "confidence": float(person.get("conf", 0.0)),
                        "is_primary": bool(
                            primary is not None and person["bbox"] == primary["bbox"]
                        ),
                    }
                    for person in persons
                ],
            }
            if primary is None:
                return CropResult(None, None, vision_state=vision_state)

            x1, y1, x2, y2 = primary["bbox"]
            pad_x = (x2 - x1) * self.padding_ratio
            pad_y = (y2 - y1) * self.padding_ratio
            crop_box = (
                max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
                min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y)),
            )
            cx1, cy1, cx2, cy2 = crop_box
            return CropResult(
                frame[cy1:cy2, cx1:cx2].copy(),
                crop_box,
                primary["conf"],
                vision_state,
            )
