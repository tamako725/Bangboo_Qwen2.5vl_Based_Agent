"""Run the complete local rule engine and add Qwen as a bounded overlay.

Callbacks only publish state.  ``tick`` is the sole clock for the rule engine,
so cloud latency and callback frequency cannot change the local personality.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import threading
import time


BUNDLED_DECISION_ENGINE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "bundled_decision_engine.py"
)
DEFAULT_DECISION_ENGINE_PATH = os.path.expanduser(
    os.environ.get("BOMB_DECISION_ENGINE_PATH", BUNDLED_DECISION_ENGINE_PATH)
)

VALID_QWEN_ACTIONS = {"M2", "M3", "M4"}
AUDIO_STATE_HOLD_SECONDS = float(os.environ.get("BOMB_AUDIO_STATE_HOLD_SECONDS", "3.0"))
TOUCH_EVENT_LATCH_SECONDS = float(os.environ.get("BOMB_TOUCH_EVENT_LATCH_SECONDS", "0.2"))
PHYSICAL_STATE_STALE_SECONDS = float(os.environ.get("BOMB_PHYSICAL_STATE_STALE_SECONDS", "1.0"))
QWEN_ACTION_HOLD_SECONDS = float(os.environ.get("BOMB_QWEN_ACTION_HOLD_SECONDS", "2.0"))
QWEN_EUI_MAX_OFFSET = float(os.environ.get("BOMB_QWEN_EUI_MAX_OFFSET", "8.0"))
QWEN_EUI_DELTA_SCALE = float(os.environ.get("BOMB_QWEN_EUI_DELTA_SCALE", "4.0"))
QWEN_EUI_ATTACK_HALF_LIFE = float(os.environ.get("BOMB_QWEN_EUI_ATTACK_HALF_LIFE", "0.45"))
QWEN_EUI_RELEASE_HALF_LIFE = float(os.environ.get("BOMB_QWEN_EUI_RELEASE_HALF_LIFE", "4.0"))


def load_decision_engine(path=DEFAULT_DECISION_ENGINE_PATH):
    if not os.path.isfile(path):
        if path != BUNDLED_DECISION_ENGINE_PATH and os.path.isfile(BUNDLED_DECISION_ENGINE_PATH):
            print(f"⚠️ 指定规则引擎不存在，改用内置离线规则: {path}")
            path = BUNDLED_DECISION_ENGINE_PATH
        else:
            raise FileNotFoundError(f"规则引擎文件不存在: {path}")
    spec = importlib.util.spec_from_file_location("bangboo_rule_decision_engine", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载规则引擎: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _BundledRuleEngineAdapter:
    """Expose the bundled compatibility engine through the complete-engine API."""

    def __init__(self, rules):
        self.eui_engine = rules.EUIEngine()
        self.action_selector = rules.ActionSelector()

    def update(self, vision_state, audio_state, touch_state=None, safety_state=None,
               physical_state=None, events=None, now=None):
        now = time.monotonic() if now is None else now
        events = events or {}
        eui = self.eui_engine.update(
            vision_state, audio_state, events, physical_state, now
        )
        physical_label = (physical_state or {}).get("physical_state")
        if (safety_state or {}).get("is_triggered"):
            m = "SAFETY_OVERRIDE"
        elif events.get("command_stop_just_detected"):
            m = "COMMAND_STOP"
        elif (touch_state or {}).get("touch_detected") or physical_label in ("being_carried", "shaking"):
            m = "M3"
        elif (
            vision_state.get("primary_user_detected")
            and (
                audio_state.get("keyword", "none") != "none"
                or vision_state.get("hand_gesture") == "open_palm"
                or audio_state.get("semantic_intent") == "command"
                or (audio_state.get("speech_detected") and vision_state.get("eye_contact"))
            )
        ):
            m = "M2"
        elif (
            vision_state.get("primary_user_detected")
            or vision_state.get("distance_trend") == "approaching"
            or events.get("loud_noise")
            or events.get("environmental_play_just_detected")
        ):
            m = "M1"
        else:
            m = "M4"
        code = self._rules.build_action_code(m, eui) if hasattr(self, "_rules") else None
        if code is None:
            code = f"{m}U{eui['U_bit']}I{eui['I_bit']}E{eui['E_bit']}" if m.startswith("M") else m
        return {"M": m, **eui, **self.action_selector.update(code, now)}


class LocalDecisionFusion:
    """The rule system is authoritative; Qwen supplies a smooth enhancement."""

    def __init__(self, rule_module=None, touch_active_seconds=None,
                 vision_stale_seconds=3.0,
                 physical_stale_seconds=PHYSICAL_STATE_STALE_SECONDS):
        self.rules = rule_module or load_decision_engine()
        if hasattr(self.rules, "RuleBasedDecisionEngine"):
            self._rule_engine = self.rules.RuleBasedDecisionEngine()
        else:
            self._rule_engine = _BundledRuleEngineAdapter(self.rules)
            self._rule_engine._rules = self.rules
        self._eui_engine = self._rule_engine.eui_engine
        # A separate selector preserves the local engine's internal timeline while
        # allowing a cloud M candidate to be fused without rewriting local state.
        self._selector = self.rules.ActionSelector()
        self._lock = threading.RLock()
        self._vision_state = {}
        self._vision_updated_at = float("-inf")
        self._vision_stale_seconds = float(vision_stale_seconds)
        self._audio_state = {}
        self._audio_active_until = 0.0
        self._touch_state = self._empty_touch()
        self._touch_active_until = 0.0
        self._touch_active_seconds = (
            TOUCH_EVENT_LATCH_SECONDS if touch_active_seconds is None
            else max(0.0, float(touch_active_seconds))
        )
        self._physical_state = self._idle_physical()
        self._physical_updated_at = float("-inf")
        self._physical_stale_seconds = float(physical_stale_seconds)
        self._safety_active_until = 0.0
        self._pending_events = {}

        self._cloud_available = False
        self._qwen_result = {}
        self._qwen_action = "M4"
        self._qwen_active_until = 0.0
        self._cloud_target = {"E": 0.0, "U": 0.0, "I": 0.0}
        self._cloud_offset = {"E": 0.0, "U": 0.0, "I": 0.0}
        self._cloud_overlay_updated_at = None
        self._cloud_delta_owned = False

        self.E = float(self.rules.E_BASELINE)
        self.U = float(self.rules.U_BASELINE)
        self.I = float(self.rules.I_BASELINE)
        self.E_bit = self.U_bit = self.I_bit = 0
        self._latest = {
            "source": "local_idle", "target_reasons": [], "M": "M4",
            "E": self.E, "U": self.U, "I": self.I,
            "E_bit": 0, "U_bit": 0, "I_bit": 0,
            "eui_owner": "rule_engine", "qwen_delta_applied": False,
            "cloud_eui_offset": {"E": 0.0, "U": 0.0, "I": 0.0},
            "action_code": "M4U0I0E1", "action_name": "待机", "duration_so_far": 0.0,
        }

    def accept_vision_state(self, vision_state, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            state = dict(vision_state or {})
            if state.get("command_stop_gesture"):
                self._pending_events["command_stop_just_detected"] = True
            self._vision_state = state
            self._vision_updated_at = now
            return self.snapshot()

    def accept_audio_state(self, audio_state, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            state = self._normalize_audio_state(audio_state)
            self._audio_state = state
            self._audio_active_until = now + AUDIO_STATE_HOLD_SECONDS
            keyword = state.get("keyword", "none")
            intent = state.get("semantic_intent", "unknown")
            self._pending_events["loud_noise"] = bool(state.get("loud_noise"))
            self._pending_events["keyword_just_detected"] = keyword not in (None, "", "none")
            self._pending_events["command_stop_just_detected"] = intent == "command_stop"
            self._pending_events["environmental_play_just_detected"] = intent == "environmental_play"
            return self.snapshot()

    def accept_audio_observation(self, observation, now=None):
        """Publish continuous C-line state and edge events without replaying ASR."""
        now = time.monotonic() if now is None else now
        with self._lock:
            state = dict(observation or {})
            if "speech_detected" in state:
                self._audio_state["speech_detected"] = bool(state["speech_detected"])
                if state["speech_detected"]:
                    self._audio_active_until = max(self._audio_active_until, now + 0.25)
            if "beat_detected" in state:
                self._audio_state["beat_detected"] = bool(state["beat_detected"])
                self._audio_active_until = max(self._audio_active_until, now + 0.25)
            if state.get("loud_noise"):
                self._pending_events["loud_noise"] = True
            return self.snapshot()

    def accept_command_stop(self, audio_state=None, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._audio_state = self._normalize_audio_state(audio_state)
            self._audio_active_until = now + AUDIO_STATE_HOLD_SECONDS
            self._pending_events["command_stop_just_detected"] = True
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
                        now + float(getattr(self.rules, "SAFETY_OVERRIDE_DURATION", 0.5)),
                    )
            return self.snapshot()

    def accept_qwen(self, result, audio_state=None, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if not isinstance(result, dict):
                return self.snapshot()
            self._cloud_available = True
            self._qwen_result = dict(result)
            if audio_state is not None and now >= self._audio_active_until:
                # Cloud transport may echo local audio, but it must not replay the
                # local rule event or extend its hold window.
                self._audio_state = self._normalize_audio_state(audio_state)
            action = result.get("action")
            if result.get("scene_cue") == "command_stop":
                self._qwen_action = "COMMAND_STOP"
            elif action in VALID_QWEN_ACTIONS:
                self._qwen_action = action
            else:
                self._qwen_action = "M4"
            hold = (
                float(getattr(self.rules, "COMMAND_STOP_OVERRIDE_DURATION", 0.5))
                if self._qwen_action == "COMMAND_STOP" else QWEN_ACTION_HOLD_SECONDS
            )
            self._qwen_active_until = now + hold

            self._cloud_delta_owned = self._qwen_event_is_novel(result, now)
            for key in ("E", "U", "I"):
                raw = result.get(f"delta_{key}", 0.0) if self._cloud_delta_owned else 0.0
                try:
                    raw = max(-2.0, min(2.0, float(raw)))
                except (TypeError, ValueError):
                    raw = 0.0
                self._cloud_target[key] = max(
                    -QWEN_EUI_MAX_OFFSET,
                    min(QWEN_EUI_MAX_OFFSET, raw * QWEN_EUI_DELTA_SCALE),
                )
            return self.snapshot()

    def set_cloud_available(self, available, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._cloud_available = bool(available)
            if not available:
                self._qwen_active_until = min(self._qwen_active_until, now)
                self._cloud_target = {"E": 0.0, "U": 0.0, "I": 0.0}
            return self.snapshot()

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._expire_states(now)
            vision = (
                dict(self._vision_state)
                if now - self._vision_updated_at <= self._vision_stale_seconds else {}
            )
            audio = dict(self._audio_state) if now < self._audio_active_until else {}
            physical = self._current_physical_state(now)
            touch = dict(self._touch_state)
            safety = {"is_triggered": now < self._safety_active_until}
            events, self._pending_events = self._pending_events, {}

            local = self._rule_engine.update(
                vision, audio, touch_state=touch, safety_state=safety,
                physical_state=physical, events=events, now=now,
            )
            self._advance_cloud_overlay(now)
            fused = self._fuse(local, vision, audio, physical, now)
            self._latest = fused
            return self.snapshot()

    def snapshot(self):
        with self._lock:
            return {
                "qwen3": dict(self._qwen_result),
                "cloud_available": self._cloud_available,
                "vision": dict(self._vision_state),
                "tactile": dict(self._touch_state),
                "physical": dict(self._physical_state),
                "fused_decision": dict(self._latest),
            }

    def _fuse(self, local, vision, audio, physical, now):
        values = {
            key: max(0.0, min(100.0, float(local[key]) + self._cloud_offset[key]))
            for key in ("E", "U", "I")
        }
        self.E, self.U, self.I = values["E"], values["U"], values["I"]
        overlay_present = any(abs(v) >= 0.05 for v in self._cloud_offset.values())
        if overlay_present:
            self.E_bit = self.rules._to_bit(
                self.E, self.E_bit, self.rules.E_HYSTERESIS_UP, self.rules.E_HYSTERESIS_DOWN
            )
            self.U_bit = self.rules._to_bit(
                self.U, self.U_bit, self.rules.U_HYSTERESIS_UP, self.rules.U_HYSTERESIS_DOWN
            )
            self.I_bit = self.rules._to_bit(
                self.I, self.I_bit, self.rules.I_HYSTERESIS_UP, self.rules.I_HYSTERESIS_DOWN
            )
        else:
            self.E_bit, self.U_bit, self.I_bit = (
                int(local["E_bit"]), int(local["U_bit"]), int(local["I_bit"])
            )
        bits = {"E_bit": self.E_bit, "U_bit": self.U_bit, "I_bit": self.I_bit}

        local_m = local["M"]
        qwen_active = self._cloud_available and now < self._qwen_active_until
        if local_m == "SAFETY_OVERRIDE":
            m, source = local_m, self._source_for_local(local_m, vision, physical)
        elif local_m == "COMMAND_STOP":
            m, source = local_m, self._source_for_local(local_m, vision, physical)
        elif qwen_active and self._qwen_action == "COMMAND_STOP":
            m, source = self._qwen_action, "qwen3"
        elif local_m == "M3":
            m, source = local_m, self._source_for_local(local_m, vision, physical)
        elif qwen_active and self._qwen_action == "M3":
            m, source = self._qwen_action, "qwen3"
        elif local_m == "M2":
            m, source = local_m, self._source_for_local(local_m, vision, physical)
        elif qwen_active and self._qwen_action == "M2":
            m, source = self._qwen_action, "qwen3"
        else:
            m, source = local_m, self._source_for_local(local_m, vision, physical)

        cloud_changes_m = m != local_m
        if not overlay_present and not cloud_changes_m:
            target_code = local["action_code"]
            action = {
                "action_code": local["action_code"],
                "action_name": local["action_name"],
                "duration_so_far": local["duration_so_far"],
            }
            self._sync_fused_selector_from_local()
        else:
            target_code = self.rules.build_action_code(m, bits)
            action = self._selector.update(target_code, now)
        offset = {key: round(value, 2) for key, value in self._cloud_offset.items()}
        return {
            "source": source,
            "target_reasons": self._target_reasons(local_m, vision, audio, physical),
            "M": m,
            "local_M": local_m,
            "E": round(self.E, 1), "U": round(self.U, 1), "I": round(self.I, 1),
            **bits,
            "local_EUI": {key: float(local[key]) for key in ("E", "U", "I")},
            "cloud_eui_offset": offset,
            "eui_owner": "fused" if any(abs(v) >= 0.05 for v in self._cloud_offset.values()) else "rule_engine",
            "qwen_delta_applied": self._cloud_delta_owned and any(abs(v) >= 0.05 for v in self._cloud_offset.values()),
            **action,
        }

    def _sync_fused_selector_from_local(self):
        local_selector = self._rule_engine.action_selector
        for name in (
            "current_action_code", "action_started_at", "pending_code", "pending_since",
            "last_completed_loops", "completed_loops",
        ):
            if hasattr(local_selector, name) and hasattr(self._selector, name):
                setattr(self._selector, name, getattr(local_selector, name))

    def _advance_cloud_overlay(self, now):
        if self._cloud_overlay_updated_at is None:
            self._cloud_overlay_updated_at = now
            return
        dt = max(0.0, now - self._cloud_overlay_updated_at)
        self._cloud_overlay_updated_at = now
        active = self._cloud_available and now < self._qwen_active_until
        target = self._cloud_target if active else {"E": 0.0, "U": 0.0, "I": 0.0}
        for key in ("E", "U", "I"):
            rising = abs(target[key]) > abs(self._cloud_offset[key])
            half_life = QWEN_EUI_ATTACK_HALF_LIFE if rising else QWEN_EUI_RELEASE_HALF_LIFE
            factor = 0.0 if half_life <= 0 else math.pow(0.5, dt / half_life)
            self._cloud_offset[key] = target[key] + (self._cloud_offset[key] - target[key]) * factor
            if abs(self._cloud_offset[key]) < 0.005:
                self._cloud_offset[key] = 0.0

    def _qwen_event_is_novel(self, result, now):
        scene_cue = result.get("scene_cue")
        physical = self._current_physical_state(now)
        if (
            now < self._touch_active_until
            or physical.get("physical_state") in ("being_carried", "shaking", "fallen")
            or physical.get("fall_detected")
        ):
            return False
        vision_fresh = now - self._vision_updated_at <= self._vision_stale_seconds
        if vision_fresh:
            if self._vision_state.get("gesture") == "cover_camera":
                return False
            if scene_cue == "user_gesture_to_robot" and (
                self._vision_state.get("hand_gesture") not in (None, "", "none", "unknown")
                or self._vision_state.get("command_stop_gesture")
            ):
                return False
            if scene_cue in {"user_present_no_interaction", "user_appearing"} and (
                self._vision_state.get("person_present") or self._vision_state.get("primary_user_detected")
            ):
                return False
            if scene_cue == "user_approaching" and self._vision_state.get("distance_trend") == "approaching":
                return False
            if scene_cue == "no_user" and not self._vision_state.get("person_present"):
                return False
        audio = self._audio_state if now < self._audio_active_until else {}
        if scene_cue == "user_speaking" and (
            audio.get("semantic_intent") not in (None, "", "unknown")
            or audio.get("speech_emotion") not in (None, "", "unknown")
        ):
            return False
        return scene_cue != "command_stop"

    def _expire_states(self, now):
        if now >= self._touch_active_until:
            self._touch_state = self._empty_touch()

    def _current_physical_state(self, now):
        if now - self._physical_updated_at <= self._physical_stale_seconds:
            return dict(self._physical_state)
        return self._idle_physical()

    @staticmethod
    def _source_for_local(m, vision, physical):
        if m == "SAFETY_OVERRIDE": return "local_safety"
        if m == "COMMAND_STOP": return "local_command_stop"
        if m == "M3":
            return "local_cover_camera" if vision.get("gesture") == "cover_camera" else "local_tactile"
        if m == "M2": return "local_interaction"
        if m == "M1": return "local_attention"
        return "local_idle"

    @staticmethod
    def _target_reasons(m, vision, audio, physical):
        reasons = []
        if vision.get("primary_user_detected"): reasons.append("primary_user_detected")
        if vision.get("distance_trend") == "approaching": reasons.append("user_approaching")
        if vision.get("hand_gesture") == "open_palm": reasons.append("open_palm")
        if audio.get("keyword", "none") != "none": reasons.append("keyword")
        if audio.get("semantic_intent") == "command": reasons.append("command")
        if physical.get("physical_state") in ("being_carried", "shaking"): reasons.append(physical["physical_state"])
        return reasons

    @staticmethod
    def _normalize_audio_state(audio_state):
        state = dict(audio_state or {})
        if "intent" in state and "semantic_intent" not in state:
            state["semantic_intent"] = state["intent"]
        if "emotion" in state and "speech_emotion" not in state:
            state["speech_emotion"] = state["emotion"] or "unknown"
        if not state.get("keyword"):
            state["keyword"] = "none"
        # A completed ASR sentence is a speech event even when the recognizer did
        # not explicitly return this field.
        if state.get("text") and "speech_detected" not in state:
            state["speech_detected"] = True
        return state

    @staticmethod
    def _empty_touch():
        return {"touch_detected": False, "touch_type": "none", "touch_area": "unknown", "duration_ms": 0}

    @staticmethod
    def _idle_physical():
        return {"physical_state": "idle", "fall_detected": False, "shake_detected": False,
                "shake_intensity_active": False}
