"""Linux-friendly runtime metrics and request recording for bomb_server."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import threading
from datetime import datetime


class InferenceMetrics:
    def __init__(self, model_name, persist_path=None):
        self.model_name = model_name
        self.persist_path = persist_path
        self._inference_ms = []
        self._total_ms = []
        self._lock = threading.RLock()

    def add(self, inference_ms, total_ms):
        with self._lock:
            self._inference_ms.append(float(inference_ms))
            self._total_ms.append(float(total_ms))
            summary = self.summary()
            if self.persist_path:
                _atomic_json_write(self.persist_path, summary)
            return summary

    def summary(self):
        with self._lock:
            return {
                "model": self.model_name,
                "count": len(self._inference_ms),
                "inference_ms": _stats(self._inference_ms),
                "total_ms": _stats(self._total_ms),
            }


def _stats(values):
    if not values:
        return {"avg": None, "median": None, "p95": None, "min": None, "max": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(len(ordered) * 0.95 + 0.999) - 1))
    return {
        "avg": round(statistics.fmean(values), 2),
        "median": round(statistics.median(values), 2),
        "p95": round(ordered[p95_index], 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }


def _atomic_json_write(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)


class TestRecordWriter:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def save(self, request_data, image_paths, result, timing, model_name):
        tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        record_dir = os.path.join(self.root, tag)
        os.makedirs(record_dir, exist_ok=True)

        # Base64 payloads are already represented by copied JPEGs. Keeping them
        # again in JSON wastes large amounts of disk and makes records unreadable.
        request_meta = dict(request_data)
        if "image" in request_meta:
            request_meta["image"] = {"stored_as": "current.jpg"}
        if "image_history" in request_meta:
            request_meta["image_history"] = {
                "count": len(request_data.get("image_history", [])),
                "stored_as": "history_*.jpg",
            }
        with open(os.path.join(record_dir, "request.json"), "w", encoding="utf-8") as file:
            json.dump(request_meta, file, ensure_ascii=False, indent=2)

        for index, source in enumerate(image_paths):
            if os.path.exists(source):
                name = "current.jpg" if index == 0 and "image" in request_data else f"history_{index:02d}.jpg"
                shutil.copy2(source, os.path.join(record_dir, name))

        payload = {"model": model_name, "timing": timing, "result": result}
        with open(os.path.join(record_dir, "result.json"), "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        return record_dir

    def finalize(self, record_dir, result, timing, rolling_metrics, model_name):
        payload = {
            "model": model_name,
            "timing": timing,
            "rolling_metrics": rolling_metrics,
            "result": result,
        }
        _atomic_json_write(os.path.join(record_dir, "result.json"), payload)
