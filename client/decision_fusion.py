"""Fuse cloud Qwen decisions with local touch/IMU decisions."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time


DEFAULT_DECISION_ENGINE_PATH = os.path.expanduser(
    os.environ.get(
        "BOMB_DECISION_ENGINE_PATH",
        "/Users/lzx/projects/Bangboo_Rule_Based_Agent/decision_engine.py",
    )
)
VALID_QWEN_ACTIONS = {"M2", "M3", "M4"}
QWEN_EUI_EVENT_SCALE = float(os.environ.get("BOMB_QWEN_EUI_EVENT_SCALE", "10.0"))
TOUCH_EVENT_LATCH_SECONDS = float(
    os.environ.get("BOMB_TOUCH_EVENT_LATCH_SECONDS", "0.2")
)
PHYSICAL_STATE_STALE_SECONDS = float(
    os.environ.get("BOMB_PHYSICAL_STATE_STALE_SECONDS", "1.0")
)


def load_decision_engine(path=DEFAULT_DECISION_ENGINE_PATH):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"规则引擎文件不存在: {path}")
    spec = importlib.util.spec_from_file_location("bangboo_rule_decision_engine", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载规则引擎: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class LocalDecisionFusion:
    """Use rule-engine priority/action selection around Qwen and local D-line data.

    Qwen owns the non-contact candidate and emits short-lived E/U/I event
    suggestions. The old rule-based EUIEngine owns the actual continuous EUI
    state, target pursuit, event decay, shake bonus and hysteresis. D.2 touch
    and D.3 movement bypass Qwen and locally override the M channel.
    """

    def __init__(self, rule_module=None, touch_active_seconds=None, vision_stale_seconds=3.0,
                 physical_stale_seconds=PHYSICAL_STATE_STALE_SECONDS):
        self.rules = rule_module or load_decision_engine()
        self._selector = self.rules.ActionSelector()
        self._eui_engine = self.rules.EUIEngine()
        self._lock = threading.RLock()
        self._qwen_result = {}
        self._qwen_action = "M4"
        self._qwen_active_until = 0.0
        self._vision_state = {}
        self._vision_updated_at = 0.0
        self._vision_stale_seconds = vision_stale_seconds
        self._touch_state = dict(
            touch_detected=False,
            touch_type="none",
            touch_area="unknown",
            duration_ms=0,
        )
        self._physical_state = {"physical_state": "idle", "fall_detected": False}
        self._physical_updated_at = 0.0
        self._physical_stale_seconds = physical_stale_seconds
        self._audio_state = {}
        self._last_eui_owner = "rule_engine"
        self._last_qwen_delta_applied = False
        self._touch_active_until = 0.0
        self._safety_active_until = 0.0
        self._touch_active_seconds = (
            TOUCH_EVENT_LATCH_SECONDS
            if touch_active_seconds is None
            else max(0.0, float(touch_active_seconds))
        )
        self._cover_camera_since = None

        self.E = float(self.rules.E_BASELINE)
        self.U = float(self.rules.U_BASELINE)
        self.I = float(self.rules.I_BASELINE)
        self.E_bit = self._eui_engine.E_bit
        self.U_bit = self._eui_engine.U_bit
        self.I_bit = self._eui_engine.I_bit
        self._latest = self._evaluate(time.monotonic())

    def accept_qwen(self, result, audio_state=None, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if isinstance(result, dict):
                self._qwen_result = dict(result)
                if audio_state is not None:
                    self._audio_state = self._normalize_audio_state(audio_state)
                action = result.get("action")
                if result.get("scene_cue") == "command_stop":
                    self._qwen_action = "COMMAND_STOP"
                elif action in VALID_QWEN_ACTIONS:
                    self._qwen_action = action
                else:
                    # M1 is deliberately not accepted from Qwen. It is resolved
                    # from local B-line vision/interest signals below.
                    self._qwen_action = "M4"
                self._qwen_active_until = now + self.rules.DEFAULT_ACTION_DURATION
                eui_owner = self._eui_owner_for_qwen(result, now)
                events = self._rule_events_from_audio() if eui_owner == "rule_engine" else {}
                self._advance_eui(now, events=events)
                self._last_eui_owner = eui_owner
                self._last_qwen_delta_applied = eui_owner == "qwen"
                if self._last_qwen_delta_applied:
                    self._inject_qwen_delta(result)
            self._latest = self._evaluate(now)
            return self.snapshot()

    def accept_vision_state(self, vision_state, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._vision_state = dict(vision_state or {})
            self._vision_updated_at = now
            self._advance_eui(now)
            self._latest = self._evaluate(now)
            return self.snapshot()

    def accept_local_state(self, touch_state=None, physical_state=None, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if touch_state and touch_state.get("touch_detected"):
                self._touch_state = dict(touch_state)
                self._touch_active_until = max(
                    self._touch_active_until, now + self._touch_active_seconds
                )
            if physical_state:
                self._physical_state = dict(physical_state)
                self._physical_updated_at = now
                if physical_state.get("fall_detected"):
                    self._safety_active_until = max(
                        self._safety_active_until,
                        now + self.rules.SAFETY_OVERRIDE_DURATION,
                    )
            self._advance_eui(now)
            self._latest = self._evaluate(now)
            return self.snapshot()

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._advance_eui(now)
            self._latest = self._evaluate(now)
            return self.snapshot()

    def snapshot(self):
        with self._lock:
            return {
                "qwen3": dict(self._qwen_result),
                "vision": dict(self._vision_state),
                "tactile": dict(self._touch_state),
                "physical": dict(self._physical_state),
                "fused_decision": dict(self._latest),
            }

    def _evaluate(self, now):
        self._expire_touch(now)
        physical_state = self._current_physical_state(now)
        physical_label = physical_state.get("physical_state", "idle")
        qwen_active = now < self._qwen_active_until
        local_m1_reasons = self._local_m1_reasons(now)
        cover_camera_confirmed = self._cover_camera_confirmed(now)
        if now < self._safety_active_until:
            m = "SAFETY_OVERRIDE"
            source = "local_safety"
        elif qwen_active and self._qwen_action == "COMMAND_STOP":
            m = "COMMAND_STOP"
            source = "qwen3_command"
        elif (
            now < self._touch_active_until
            or physical_label in ("being_carried", "shaking")
            or cover_camera_confirmed
        ):
            m = "M3"
            source = "local_cover_camera" if cover_camera_confirmed else "local_tactile"
        elif qwen_active and self._qwen_action in ("M2", "M3"):
            m = self._qwen_action
            source = "qwen3"
        elif local_m1_reasons:
            m = "M1"
            source = "local_vision"
        else:
            m = "M4"
            source = "local_idle"

        bits = {"E_bit": self.E_bit, "U_bit": self.U_bit, "I_bit": self.I_bit}
        code = self.rules.build_action_code(m, bits)
        action = self._selector.update(code, now)
        return {
            "source": source,
            "target_reasons": local_m1_reasons,
            "M": m,
            "E": round(self.E, 1),
            "U": round(self.U, 1),
            "I": round(self.I, 1),
            "eui_owner": self._last_eui_owner,
            "qwen_delta_applied": self._last_qwen_delta_applied,
            **bits,
            **action,
        }

    def _local_m1_reasons(self, now):
        if now - self._vision_updated_at > self._vision_stale_seconds:
            return []
        reasons = []
        if self._vision_state.get("primary_user_detected"):
            reasons.append("primary_user_detected")
        if self._vision_state.get("distance_trend") == "approaching":
            reasons.append("user_approaching")
        if self._vision_state.get("interesting_event"):
            reasons.append("interesting_visual_event")
        return reasons

    def _advance_eui(self, now, events=None):
        self._expire_touch(now)
        vision_state = (
            self._vision_state
            if now - self._vision_updated_at <= self._vision_stale_seconds
            else {}
        )
        audio_state = dict(self._audio_state) if now < self._qwen_active_until else {}
        # D.2 touch selects M3 only. It does not masquerade as a speech intent
        # or modify EUI unless decision_engine.py defines an explicit touch rule.
        state = self._eui_engine.update(
            vision_state,
            audio_state,
            events or {},
            self._current_physical_state(now),
            now,
        )
        self._sync_eui(state)

    def _inject_qwen_delta(self, result):
        """Write Qwen's suggestion into the old engine's decaying event layer."""
        for key, attr in (
            ("delta_E", "E_excess"),
            ("delta_U", "U_excess"),
            ("delta_I", "I_excess"),
        ):
            try:
                delta = max(-2.0, min(2.0, float(result.get(key, 0))))
            except (TypeError, ValueError):
                delta = 0.0
            setattr(
                self._eui_engine,
                attr,
                getattr(self._eui_engine, attr) + delta * QWEN_EUI_EVENT_SCALE,
            )
        E, U, I = self._eui_engine._combined()
        self._eui_engine.E_bit = self.rules._to_bit(
            E, self._eui_engine.E_bit,
            self.rules.E_HYSTERESIS_UP, self.rules.E_HYSTERESIS_DOWN,
        )
        self._eui_engine.U_bit = self.rules._to_bit(
            U, self._eui_engine.U_bit,
            self.rules.U_HYSTERESIS_UP, self.rules.U_HYSTERESIS_DOWN,
        )
        self._eui_engine.I_bit = self.rules._to_bit(
            I, self._eui_engine.I_bit,
            self.rules.I_HYSTERESIS_UP, self.rules.I_HYSTERESIS_DOWN,
        )
        self._sync_eui({
            "E": E, "U": U, "I": I,
            "E_bit": self._eui_engine.E_bit,
            "U_bit": self._eui_engine.U_bit,
            "I_bit": self._eui_engine.I_bit,
        })

    def _sync_eui(self, state):
        self.E = float(state["E"])
        self.U = float(state["U"])
        self.I = float(state["I"])
        self.E_bit = int(state["E_bit"])
        self.U_bit = int(state["U_bit"])
        self.I_bit = int(state["I_bit"])

    def _rule_events_from_audio(self):
        return {
            "loud_noise": False,
            "keyword_just_detected": bool(
                self._audio_state.get("keyword")
                and self._audio_state.get("keyword") != "none"
            ),
            # A gesture recognized only by Qwen belongs to the Qwen route. It
            # must not also become the old engine's +15 gesture event.
            "gesture_just_detected": False,
        }

    def _eui_owner_for_qwen(self, result, now):
        """Choose exactly one EUI route for the event represented by this result."""
        scene_cue = result.get("scene_cue")

        # Local tactile/IMU state is authoritative when present. Qwen may still
        # select an M candidate, but must not add a second EUI contribution.
        physical_state = self._current_physical_state(now)
        physical_label = physical_state.get("physical_state", "idle")
        if (
            now < self._touch_active_until
            or physical_label in ("being_carried", "shaking", "fallen")
            or physical_state.get("fall_detected")
        ):
            return "rule_engine"

        # The old engine has explicit mappings for these audio facts. Unknown
        # speech/commands have no old-rule EUI mapping and remain Qwen-owned.
        semantic_intent = self._audio_state.get("semantic_intent", "unknown")
        speech_emotion = self._audio_state.get("speech_emotion", "unknown")
        keyword = self._audio_state.get("keyword", "none")
        if (
            semantic_intent in {
                "greeting", "praise", "question", "comfort_seeking",
                "emotional_disclosure", "touch_affection", "teasing", "goodbye",
            }
            or speech_emotion in {
                "happy", "surprise", "sad", "angry", "fear", "disgust",
            }
            or keyword not in (None, "", "none")
        ):
            return "rule_engine"

        if scene_cue == "command_stop":
            return "rule_engine"

        # B-line already owns presence, appearance and approach when its fresh
        # local state confirms the same event.
        vision_fresh = now - self._vision_updated_at <= self._vision_stale_seconds
        if vision_fresh:
            if self._vision_state.get("gesture") == "cover_camera":
                return "rule_engine"
            if scene_cue in {"user_present_no_interaction", "user_appearing"} and (
                self._vision_state.get("person_present")
                or self._vision_state.get("primary_user_detected")
            ):
                return "rule_engine"
            if scene_cue == "user_approaching" and (
                self._vision_state.get("distance_trend") == "approaching"
            ):
                return "rule_engine"
            if scene_cue == "no_user" and not self._vision_state.get("person_present"):
                return "rule_engine"

        return "qwen"

    @staticmethod
    def _normalize_audio_state(audio_state):
        state = dict(audio_state or {})
        if "intent" in state and "semantic_intent" not in state:
            state["semantic_intent"] = state["intent"]
        return state

    def _expire_touch(self, now):
        if now >= self._touch_active_until and self._touch_state.get("touch_detected"):
            self._touch_state = dict(
                touch_detected=False,
                touch_type="none",
                touch_area="unknown",
                duration_ms=0,
            )

    def _current_physical_state(self, now):
        if now - self._physical_updated_at <= self._physical_stale_seconds:
            return self._physical_state
        return {
            "physical_state": "idle",
            "fall_detected": False,
            "shake_detected": False,
            "shake_intensity_active": False,
        }

    def _cover_camera_confirmed(self, now):
        vision_fresh = now - self._vision_updated_at <= self._vision_stale_seconds
        is_covered = vision_fresh and self._vision_state.get("gesture") == "cover_camera"
        if not is_covered:
            self._cover_camera_since = None
            return False
        if self._cover_camera_since is None:
            self._cover_camera_since = now
        return now - self._cover_camera_since >= self.rules.COVER_CAMERA_M3_MIN_SECONDS
