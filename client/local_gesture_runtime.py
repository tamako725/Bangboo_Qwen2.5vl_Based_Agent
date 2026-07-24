"""MediaPipe gesture worker isolated from the FunASR/torch client process."""

from __future__ import annotations

import multiprocessing as mp
import math
import os
import queue
import time
from collections import deque


GESTURE_LABELS = {
    "None": "none",
    "Unknown": "none",
    "Closed_Fist": "fist",
    "Open_Palm": "open_palm",
    "Pointing_Up": "pointing_up",
    "Thumb_Down": "thumbs_down",
    "Thumb_Up": "thumbs_up",
    "Victory": "victory",
    "ILoveYou": "love_you",
}

# Exact B.6 emotion configuration from Bangboo_Rule_Based_Agent/line_b_dev.py.
EMOTION_MODEL_NAME = "enet_b2_7"
EMOTION_INFER_INTERVAL_SECONDS = 0.6
EMOTION_SMOOTHING_WINDOW_SECONDS = 1.5
EMOTION_CONFIDENCE_THRESHOLD_HAPPY = 0.6
EMOTION_CONFIDENCE_THRESHOLD_SURPRISE = 0.8
EMOTION_CONFIDENCE_THRESHOLD_NEGATIVE = 0.8
EMOTION_CONFIDENCE_THRESHOLD_DEFAULT = 0.6
_HSEMOTION_LABEL_MAP = {
    "Anger": "angry",
    "Disgust": "disgust",
    "Fear": "fear",
    "Happiness": "happy",
    "Neutral": "neutral",
    "Sadness": "sad",
    "Surprise": "surprise",
}


def _candidate_model_path(env_name, filename):
    configured = os.environ.get(env_name, "").strip()
    candidates = [
        configured,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache", filename),
    ]
    return next((path for path in candidates if path and os.path.isfile(path)), "")


def _orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a, b, c, d):
    return _orientation(a, b, c) * _orientation(a, b, d) < 0 and _orientation(c, d, a) * _orientation(c, d, b) < 0


def arms_form_x(landmarks):
    """Return True only for a broad, visible two-forearm X in torso space."""
    if not landmarks or len(landmarks) <= 16:
        return False
    indices = (11, 12, 13, 14, 15, 16)
    points = {}
    for index in indices:
        landmark = landmarks[index]
        visibility = float(getattr(landmark, "visibility", 1.0))
        if visibility < 0.55:
            return False
        points[index] = (float(landmark.x), float(landmark.y))

    left_shoulder, right_shoulder = points[11], points[12]
    left_elbow, right_elbow = points[13], points[14]
    left_wrist, right_wrist = points[15], points[16]
    shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
    if shoulder_width < 0.08:
        return False

    left_forearm = ((left_wrist[0] - left_elbow[0]) ** 2 + (left_wrist[1] - left_elbow[1]) ** 2) ** 0.5
    right_forearm = ((right_wrist[0] - right_elbow[0]) ** 2 + (right_wrist[1] - right_elbow[1]) ** 2) ** 0.5
    if min(left_forearm, right_forearm) < shoulder_width * 0.45:
        return False

    wrists_crossed = left_wrist[0] > right_wrist[0]
    torso_top = min(left_shoulder[1], right_shoulder[1]) - 0.05
    torso_bottom = max(left_elbow[1], right_elbow[1]) + 0.2
    wrists_in_torso = all(torso_top <= point[1] <= torso_bottom for point in (left_wrist, right_wrist))
    return wrists_crossed and wrists_in_torso and _segments_intersect(left_elbow, left_wrist, right_elbow, right_wrist)


class TemporalGestureFilter:
    def __init__(self, window_seconds=0.5, x_confirm_seconds=0.2):
        self.window_seconds = window_seconds
        self.x_confirm_seconds = x_confirm_seconds
        self.votes = deque()
        self.x_since = None

    def update(self, label, score, raw_x, now):
        self.votes.append((now, label, score))
        while self.votes and now - self.votes[0][0] > self.window_seconds:
            self.votes.popleft()
        counts = {}
        for _, vote, _ in self.votes:
            counts[vote] = counts.get(vote, 0) + 1
        smoothed = max(counts, key=counts.get) if counts else "none"

        if raw_x:
            self.x_since = now if self.x_since is None else self.x_since
        else:
            self.x_since = None
        confirmed_x = self.x_since is not None and now - self.x_since >= self.x_confirm_seconds
        return smoothed, float(score), confirmed_x


def compute_eye_contact(landmarks, width, height):
    """Match the rule system's six-point solvePnP eye-contact approximation."""
    if landmarks is None or len(landmarks) <= 291 or width <= 0 or height <= 0:
        return False, None
    import cv2
    import numpy as np
    indices = (1, 152, 33, 263, 61, 291)
    image_points = np.array(
        [(landmarks[index].x * width, landmarks[index].y * height) for index in indices],
        dtype="double",
    )
    model_points = np.array([
        (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0),
    ], dtype="double")
    focal = float(width)
    camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype="double")
    success, rotation_vector, _ = cv2.solvePnP(
        model_points, image_points, camera, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return False, None
    rotation, _ = cv2.Rodrigues(rotation_vector)
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    if sy >= 1e-6:
        pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
        yaw = math.degrees(math.atan2(-rotation[2, 0], sy))
        roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-rotation[1, 2], rotation[1, 1]))
        yaw = math.degrees(math.atan2(-rotation[2, 0], sy))
        roll = 0.0
    if pitch < -90:
        pitch += 180
    elif pitch > 90:
        pitch -= 180
    pose = {"yaw": yaw, "pitch": pitch, "roll": roll}
    return abs(yaw) < 20.0 and abs(pitch) < 15.0, pose


def _face_bbox(landmarks, width, height, margin=0.1):
    xs, ys = [item.x for item in landmarks], [item.y for item in landmarks]
    x1, x2, y1, y2 = min(xs) * width, max(xs) * width, min(ys) * height, max(ys) * height
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return max(0, int(x1 - dx)), max(0, int(y1 - dy)), min(width, int(x2 + dx)), min(height, int(y2 + dy))


def _eye_centers(landmarks, width, height, offset_x=0, offset_y=0):
    try:
        left = (
            (landmarks[33].x + landmarks[133].x) * width / 2 - offset_x,
            (landmarks[33].y + landmarks[133].y) * height / 2 - offset_y,
        )
        right = (
            (landmarks[362].x + landmarks[263].x) * width / 2 - offset_x,
            (landmarks[362].y + landmarks[263].y) * height / 2 - offset_y,
        )
        return left, right
    except (IndexError, AttributeError):
        return None


def _align_face_by_eyes(face_crop, eye_points):
    import cv2
    left, right = eye_points
    center = (face_crop.shape[1] / 2.0, face_crop.shape[0] / 2.0)
    angle = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        face_crop, matrix, (face_crop.shape[1], face_crop.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def _worker(frame_queue, result_queue, gesture_model_path, pose_model_path,
            face_model_path, min_score, emotion_enabled, identity_enabled):
    try:
        matplotlib_cache = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "model_cache", "matplotlib"
        )
        os.makedirs(matplotlib_cache, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", matplotlib_cache)
        import cv2
        import numpy as np
        import mediapipe as mediapipe
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        cpu_base_options = lambda path: mp_tasks.BaseOptions(
            model_asset_path=path,
            delegate=mp_tasks.BaseOptions.Delegate.CPU,
        )
        gesture_options = mp_vision.GestureRecognizerOptions(
            base_options=cpu_base_options(gesture_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        gesture_recognizer = mp_vision.GestureRecognizer.create_from_options(gesture_options)
        pose_landmarker = None
        if pose_model_path:
            pose_options = mp_vision.PoseLandmarkerOptions(
                base_options=cpu_base_options(pose_model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_options)
        face_landmarker = None
        if face_model_path:
            face_options = mp_vision.FaceLandmarkerOptions(
                base_options=cpu_base_options(face_model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_options)
        emotion_recognizer = None
        if emotion_enabled:
            try:
                from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
                emotion_recognizer = HSEmotionRecognizer(model_name=EMOTION_MODEL_NAME)
            except Exception as exc:
                result_queue.put({
                    "status": "warning", "warning": f"emotion_unavailable:{exc}"
                })
        deepface = None
        if identity_enabled:
            try:
                deepface_home = os.path.expanduser(os.environ.get(
                    "BOMB_DEEPFACE_HOME",
                    os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), "model_cache", "deepface_home"
                    ),
                ))
                os.environ["DEEPFACE_HOME"] = deepface_home
                from deepface import DeepFace
                deepface = DeepFace
            except Exception as exc:
                result_queue.put({
                    "status": "warning", "warning": f"face_identity_unavailable:{exc}"
                })
        result_queue.put({
            "status": "ready", "pose_available": pose_landmarker is not None,
            "face_available": face_landmarker is not None,
            "emotion_available": emotion_recognizer is not None,
        })
    except Exception as exc:
        result_queue.put({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        return

    temporal = TemporalGestureFilter()
    eye_votes = deque()
    emotion_votes = deque()
    current_emotion = "unknown"
    last_emotion_at = 0.0
    last_identity_at = 0.0
    previous_timestamp_ms = 0
    while True:
        message = frame_queue.get()
        if message is None:
            break
        frame = message["frame"]
        captured_at = float(message["captured_at"])
        face_area_scale = float(message.get("face_area_scale", 1.0))
        timestamp_ms = max(previous_timestamp_ms + 1, int(captured_at * 1000))
        previous_timestamp_ms = timestamp_ms
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=rgb)

        raw_label, raw_score = "none", 0.0
        gesture_result = gesture_recognizer.recognize_for_video(mp_image, timestamp_ms)
        for hand_categories in gesture_result.gestures:
            if not hand_categories:
                continue
            category = hand_categories[0]
            if category.score >= min_score and category.score > raw_score:
                raw_label = GESTURE_LABELS.get(category.category_name, "none")
                raw_score = float(category.score)

        raw_x = False
        if pose_landmarker is not None:
            pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
            if pose_result.pose_landmarks:
                raw_x = arms_form_x(pose_result.pose_landmarks[0])
        face_detected, eye_contact, face_pose = False, False, None
        face_embedding, identity_face_crop, local_face_area_ratio = None, None, 0.0
        if face_landmarker is not None:
            face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
            if face_result.face_landmarks:
                face_detected = True
                landmarks = face_result.face_landmarks[0]
                height, width = frame.shape[:2]
                face_x1, face_y1, face_x2, face_y2 = _face_bbox(landmarks, width, height)
                local_face_area_ratio = (
                    max(0, face_x2 - face_x1) * max(0, face_y2 - face_y1)
                    / float(width * height)
                )
                raw_eye, face_pose = compute_eye_contact(landmarks, width, height)
                eye_votes.append((captured_at, raw_eye))
                while eye_votes and captured_at - eye_votes[0][0] > 0.5:
                    eye_votes.popleft()
                eye_contact = sum(value for _, value in eye_votes) > len(eye_votes) / 2
                if (
                    emotion_recognizer is not None
                    and captured_at - last_emotion_at >= EMOTION_INFER_INTERVAL_SECONDS
                ):
                    last_emotion_at = captured_at
                    label = "unknown"
                    face_crop = frame[face_y1:face_y2, face_x1:face_x2]
                    if face_crop.size:
                        try:
                            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                            raw_label, scores = emotion_recognizer.predict_emotions(
                                face_rgb, logits=False
                            )
                            dominant = _HSEMOTION_LABEL_MAP.get(raw_label, "unknown")
                            confidence = float(np.max(scores))
                            if dominant == "happy":
                                threshold = EMOTION_CONFIDENCE_THRESHOLD_HAPPY
                            elif dominant == "surprise":
                                threshold = EMOTION_CONFIDENCE_THRESHOLD_SURPRISE
                            elif dominant in ("sad", "angry", "fear", "disgust"):
                                threshold = EMOTION_CONFIDENCE_THRESHOLD_NEGATIVE
                            else:
                                threshold = EMOTION_CONFIDENCE_THRESHOLD_DEFAULT
                            if confidence >= threshold:
                                label = dominant
                        except Exception as exc:
                            result_queue.put({"status": "warning", "warning": f"emotion_error:{exc}"})
                    emotion_votes.append((captured_at, label))
                    while (
                        emotion_votes
                        and captured_at - emotion_votes[0][0]
                        > EMOTION_SMOOTHING_WINDOW_SECONDS
                    ):
                        emotion_votes.popleft()
                    counts = {}
                    for _, item in emotion_votes:
                        counts[item] = counts.get(item, 0) + 1
                    current_emotion = max(counts, key=counts.get) if counts else "unknown"
                if (
                    identity_enabled and deepface is not None
                    and local_face_area_ratio * face_area_scale >= 0.02
                    and captured_at - last_identity_at >= 1.0
                ):
                    last_identity_at = captured_at
                    identity_face_crop = frame[face_y1:face_y2, face_x1:face_x2].copy()
                    if identity_face_crop.size:
                        try:
                            eyes = _eye_centers(
                                landmarks, width, height,
                                offset_x=face_x1, offset_y=face_y1,
                            )
                            aligned = (
                                _align_face_by_eyes(identity_face_crop, eyes)
                                if eyes is not None else identity_face_crop
                            )
                            represented = deepface.represent(
                                img_path=aligned,
                                model_name="SFace",
                                detector_backend="skip" if eyes is not None else "centerface",
                                enforce_detection=False,
                            )
                            face_embedding = represented[0]["embedding"]
                        except Exception as exc:
                            result_queue.put({
                                "status": "warning",
                                "warning": f"face_identity_error:{exc}",
                            })
                            identity_face_crop = None
            else:
                while eye_votes and captured_at - eye_votes[0][0] > 0.5:
                    eye_votes.popleft()
                eye_contact = sum(value for _, value in eye_votes) > len(eye_votes) / 2 if eye_votes else False
        label, score, command_stop = temporal.update(raw_label, raw_score, raw_x, captured_at)
        result = {
            "status": "running",
            "captured_at": captured_at,
            "hand_gesture": label,
            "hand_gesture_score": round(score, 4),
            "command_stop_gesture": command_stop,
            "face_detected": face_detected,
            "face_emotion": current_emotion if face_detected else "unknown",
            "eye_contact": eye_contact,
            "face_head_pose": face_pose,
            "primary_user_face_area_ratio": local_face_area_ratio * face_area_scale,
            "_face_embedding": face_embedding,
            "_face_crop_bgr": identity_face_crop,
        }
        try:
            result_queue.put_nowait(result)
        except queue.Full:
            try:
                result_queue.get_nowait()
            except queue.Empty:
                pass
            result_queue.put_nowait(result)

    gesture_recognizer.close()
    if pose_landmarker is not None:
        pose_landmarker.close()
    if face_landmarker is not None:
        face_landmarker.close()


class LocalGestureRuntime:
    """Latest-frame IPC wrapper; inference never blocks the camera callback."""

    def __init__(self, max_age_seconds=1.0):
        self.max_age_seconds = max_age_seconds
        self.gesture_model_path = _candidate_model_path("BOMB_GESTURE_MODEL_PATH", "gesture_recognizer.task")
        self.pose_model_path = _candidate_model_path("BOMB_POSE_MODEL_PATH", "pose_landmarker_lite.task")
        self.face_model_path = _candidate_model_path("BOMB_FACE_MODEL_PATH", "face_landmarker.task")
        self.enabled = os.environ.get("BOMB_LOCAL_GESTURE_ENABLED", "1").lower() not in {"0", "false", "no", "off"}
        self._context = mp.get_context("spawn")
        self._frames = self._context.Queue(maxsize=1)
        self._results = self._context.Queue(maxsize=2)
        self._process = None
        self._latest = {}
        self.status = "disabled"

    def start(self):
        if not self.enabled:
            return
        if not self.gesture_model_path:
            self.status = "model_missing"
            return
        if self._process is not None and self._process.is_alive():
            return
        self._process = self._context.Process(
            target=_worker,
            args=(self._frames, self._results, self.gesture_model_path, self.pose_model_path,
                  self.face_model_path, float(os.environ.get("BOMB_GESTURE_MIN_SCORE", "0.6")),
                  os.environ.get("BOMB_FACE_EMOTION_ENABLED", "1").lower()
                  not in {"0", "false", "no", "off"},
                  os.environ.get("BOMB_FACE_ID_ENABLED", "1").lower()
                  not in {"0", "false", "no", "off"}),
            daemon=True,
        )
        self._process.start()
        self.status = "starting"

    def submit(self, frame, captured_at, face_area_scale=1.0):
        if self._process is None or not self._process.is_alive() or frame is None:
            return
        message = {
            "frame": frame,
            "captured_at": float(captured_at),
            "face_area_scale": float(face_area_scale),
        }
        try:
            self._frames.put_nowait(message)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(message)
            except queue.Full:
                pass

    def latest(self, now=None):
        now = time.monotonic() if now is None else now
        while True:
            try:
                result = self._results.get_nowait()
            except queue.Empty:
                break
            if result.get("status") == "error":
                self.status = f"error:{result.get('error', 'unknown')}"
            elif result.get("status") == "warning":
                self.status = result.get("warning", "warning")
            elif result.get("status") == "ready":
                self.status = "ready" if result.get("pose_available") else "ready_without_pose"
            else:
                self.status = "running"
                self._latest = result
        if now - float(self._latest.get("captured_at", 0.0)) > self.max_age_seconds:
            return {
                "hand_gesture": "none", "hand_gesture_score": 0.0,
                "command_stop_gesture": False, "face_detected": False,
                "face_emotion": "unknown", "eye_contact": False,
            }
        return dict(self._latest)

    def close(self):
        if self._process is None:
            return
        try:
            self._frames.put_nowait(None)
        except queue.Full:
            pass
        self._process.join(timeout=1.0)
        if self._process.is_alive():
            self._process.terminate()
        self._process = None
