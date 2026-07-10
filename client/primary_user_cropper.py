"""YOLOv8 based primary-user selection and cropping for the camera client."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Keep Ultralytics settings/cache beside the project instead of under the user
# profile on C:. This must be set before importing ultralytics (loaded lazily).
os.environ.setdefault(
    "YOLO_CONFIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache", "ultralytics")
)


@dataclass(frozen=True)
class CropResult:
    image: Optional[np.ndarray]
    bbox: Optional[tuple[int, int, int, int]]
    confidence: float = 0.0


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

    def update(self, persons, area_threshold, now):
        candidates = [p for p in persons if p["area_ratio"] > area_threshold]
        if self.primary is None:
            if candidates:
                self.primary = max(candidates, key=lambda p: p["area_ratio"])
            return self.primary

        best_match = max(persons, key=lambda p: _iou(self.primary["bbox"], p["bbox"]), default=None)
        best_iou = _iou(self.primary["bbox"], best_match["bbox"]) if best_match else 0.0
        if best_match is not None and best_iou > self.iou_threshold:
            self.primary = best_match
            self.lost_since = None
        elif self.lost_since is None:
            self.lost_since = now

        if self.lost_since is not None:
            if now - self.lost_since < self.lost_tolerance:
                return self.primary
            self.primary = max(candidates, key=lambda p: p["area_ratio"], default=None)
            self.lost_since = None
            self.switch_candidate = None
            self.switch_candidate_since = None
            return self.primary

        challengers = [
            p for p in candidates
            if p["bbox"] != self.primary["bbox"]
            and p["area_ratio"] > self.primary["area_ratio"] * self.switch_margin
        ]
        challenger = max(challengers, key=lambda p: p["area_ratio"], default=None)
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
        return self.primary


class PrimaryUserCropper:
    def __init__(self, model_path, confidence=0.5, area_threshold=0.1,
                 padding_ratio=0.0):
        self.model_path = os.path.abspath(model_path)
        self.confidence = confidence
        self.area_threshold = area_threshold
        self.padding_ratio = padding_ratio
        self._model = None
        self._tracker = _PrimaryUserTracker()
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

    def crop(self, frame, now=None):
        if frame is None or frame.size == 0:
            return CropResult(None, None)
        with self._lock:
            self._load_model()
            height, width = frame.shape[:2]
            results = self._model(frame, classes=[0], conf=self.confidence, verbose=False)
            persons = []
            for box in results[0].boxes:
                bbox = tuple(box.xyxy[0].tolist())
                persons.append({
                    "bbox": bbox,
                    "area_ratio": _area_ratio(bbox, width, height),
                    "conf": float(box.conf[0].item()),
                })
            primary = self._tracker.update(persons, self.area_threshold, now or time.time())
            if primary is None:
                return CropResult(None, None)

            x1, y1, x2, y2 = primary["bbox"]
            pad_x = (x2 - x1) * self.padding_ratio
            pad_y = (y2 - y1) * self.padding_ratio
            crop_box = (
                max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
                min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y)),
            )
            cx1, cy1, cx2, cy2 = crop_box
            return CropResult(frame[cy1:cy2, cx1:cx2].copy(), crop_box, primary["conf"])
