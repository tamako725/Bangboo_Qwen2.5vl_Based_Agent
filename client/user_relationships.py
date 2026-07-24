"""Identity, enrollment, friendliness and familiarity glue for the local loop."""

from __future__ import annotations

import os
import time

import user_library


class UserRelationshipManager:
    """Apply the Rule-Based project's B.11-B.13 lifecycle around one rule tick."""

    def __init__(self, library=None):
        enabled = os.environ.get("BOMB_FACE_ID_ENABLED", "1").lower() not in {
            "0", "false", "no", "off"
        }
        self.library = library or user_library.UserLibrary(enabled=enabled)
        self.enrollment = user_library.EnrollmentTracker()
        self.recognized_user_id = None
        self.last_match_distance = None
        self.last_embedding = None
        self.last_face_crop = None
        self.identity_locked = False
        self._identity_version = None
        self._previous_interaction_time = None
        self._previous_interaction_user_id = None
        self._last_relationship_event = None

    def observe(self, vision_state, now=None):
        now = time.monotonic() if now is None else float(now)
        state = vision_state or {}
        identity_version = state.get("primary_user_identity_version")
        if identity_version != self._identity_version:
            self._identity_version = identity_version
            self.identity_locked = False

        embedding = state.get("_face_embedding")
        if embedding is None:
            return
        self.last_embedding = embedding
        face_crop = state.get("_face_crop_bgr")
        if face_crop is not None:
            self.last_face_crop = face_crop
        if self.identity_locked:
            return
        user_id, distance = self.library.match(embedding)
        self.last_match_distance = distance
        self.recognized_user_id = user_id
        if user_id is not None:
            self.identity_locked = True

    def friendliness_score(self):
        if self.recognized_user_id is None:
            return None
        return self.library.users.get(self.recognized_user_id, {}).get(
            "friendliness_score", user_library.FRIENDLINESS_BASELINE
        )

    def after_decision(self, decision, vision_state, now=None):
        now = time.monotonic() if now is None else float(now)
        state = vision_state or {}
        primary_present = bool(state.get("primary_user_detected"))
        identity_version = state.get("primary_user_identity_version", 0)
        self.enrollment.update(identity_version, primary_present, decision.get("M"), now)

        user_id = self.recognized_user_id
        if user_id is not None and primary_present:
            self.library.touch(user_id, now)
            if (
                self._previous_interaction_user_id == user_id
                and self._previous_interaction_time is not None
            ):
                self.library.accumulate_interaction_time(
                    user_id, now - self._previous_interaction_time
                )
            self._previous_interaction_time = now
            self._previous_interaction_user_id = user_id

            if self.last_embedding is not None:
                self.library.add_embedding_sample(user_id, self.last_embedding)
                self.last_embedding = None
            for fired_key in decision.get("fired_stimuli", []):
                delta = self.library.apply_friendliness_event(user_id, fired_key)
                if delta:
                    self._last_relationship_event = {
                        "source": "local_rule",
                        "event_key": fired_key,
                        "score_delta": float(delta),
                    }
        else:
            self._clear_interaction_clock()

        if self.enrollment.should_attempt_enrollment(now) and user_id is None:
            face_area_ratio = float(state.get("primary_user_face_area_ratio", 0.0) or 0.0)
            if (
                face_area_ratio >= user_library.MIN_FACE_AREA_RATIO_FOR_ENROLLMENT
                and self.last_embedding is not None
            ):
                matched_user_id, distance = self.library.match(self.last_embedding)
                if matched_user_id is None:
                    self.library.enroll(
                        self.last_embedding, self.last_face_crop, now
                    )
                else:
                    self.library.touch(matched_user_id, now)
                    self.recognized_user_id = matched_user_id
                self.last_match_distance = distance
                self.identity_locked = self.recognized_user_id is not None
                self.enrollment.mark_decided()

    def apply_qwen_result(self, result, *, eligible=True, audio_state=None,
                          stimulus_keys=None):
        """Convert one novel Qwen social scene into a persistent relationship event."""
        result = result or {}
        scene = str(result.get("scene_cue") or "")

        if not eligible or self.recognized_user_id is None or not stimulus_keys:
            return False
        total_delta = 0.0
        for event_key in stimulus_keys:
            total_delta += float(
                self.library.apply_friendliness_event(
                    self.recognized_user_id, event_key
                ) or 0.0
            )
        self._last_relationship_event = {
            "source": "qwen3_offline_rules",
            "scene_cue": scene,
            "speech_intent": str(result.get("speech_intent") or "none"),
            "gesture_type": str(result.get("gesture_type") or "none"),
            "event_keys": list(stimulus_keys),
            "score_delta": total_delta,
        }
        return True

    def summary(self):
        user_id = self.recognized_user_id
        score = self.friendliness_score()
        familiarity = self.library.familiarity_coefficient(user_id)
        record = self.library.users.get(user_id, {}) if user_id is not None else {}
        return {
            "enabled": bool(self.library.enabled),
            "user_id": user_id,
            "display_label": self.library.display_label(user_id),
            "match_distance": self.last_match_distance,
            "friendliness_score": score,
            "friendliness_tier": (
                user_library.friendliness_tier_name(score) if score is not None else None
            ),
            "familiarity_coefficient": familiarity,
            "familiarity_tier": user_library.familiarity_tier_name(familiarity),
            "cumulative_interaction_seconds": float(
                record.get("cumulative_interaction_seconds", 0.0) or 0.0
            ),
            "last_relationship_event": dict(self._last_relationship_event or {}),
        }

    def _clear_interaction_clock(self):
        self._previous_interaction_time = None
        self._previous_interaction_user_id = None
