"""Use Qwen perception labels with the exact local Rule-Based EUI engine.

Callbacks only publish state. ``tick`` is the sole clock. While Qwen is
healthy, only duplicate local speech/gesture semantics are suppressed; the exact
offline ambient and sensor EUI keeps advancing. When Qwen fails, local semantic
classification resumes on the next tick without resetting the shared EUI state.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time

from user_relationships import UserRelationshipManager


BUNDLED_DECISION_ENGINE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "bundled_decision_engine.py"
)
DEFAULT_DECISION_ENGINE_PATH = os.path.expanduser(
    os.environ.get("BOMB_DECISION_ENGINE_PATH", BUNDLED_DECISION_ENGINE_PATH)
)

VALID_QWEN_ACTIONS = {"M1", "M2", "M3", "M4"}
AUDIO_STATE_HOLD_SECONDS = float(os.environ.get("BOMB_AUDIO_STATE_HOLD_SECONDS", "3.0"))
TOUCH_EVENT_LATCH_SECONDS = float(os.environ.get("BOMB_TOUCH_EVENT_LATCH_SECONDS", "0.2"))
PHYSICAL_STATE_STALE_SECONDS = float(os.environ.get("BOMB_PHYSICAL_STATE_STALE_SECONDS", "1.0"))
QWEN_ACTION_HOLD_SECONDS = float(os.environ.get("BOMB_QWEN_ACTION_HOLD_SECONDS", "2.0"))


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
        self.m4_idle_cycler = rules.M4IdleCycler()
        self.action_selector = rules.ActionSelector()

    def update(self, vision_state, audio_state, touch_state=None, safety_state=None,
               physical_state=None, events=None, now=None, friendliness_score=None):
        now = time.monotonic() if now is None else now
        events = events or {}
        eui = self.eui_engine.update(
            vision_state, audio_state, events, physical_state, now,
            touch_state=touch_state, friendliness_score=friendliness_score,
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
        code = self.m4_idle_cycler.update(m, code, now)
        return {"M": m, **eui, **self.action_selector.update(code, now)}


class LocalDecisionFusion:
    """Qwen owns perception online; Rule-Based code owns EUI in every mode."""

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
        self._relationships = UserRelationshipManager()
        # Online and offline must share the exact Rule-Based M4 timeline. This
        # preserves weighted idle selection, 15-25 loop holds, sleep suppression,
        # loop-boundary switching and reset behavior across cloud transitions.
        self._m4_idle_cycler = self._rule_engine.m4_idle_cycler
        self._selector = self._rule_engine.action_selector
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
        # Qwen only classifies perception. A dedicated copy of the exact offline
        # EUI engine converts those labels into the Rule-Based stimulus table.
        self._cloud_rule_eui = self.rules.EUIEngine()
        self._cloud_impulse_categories = self._cloud_rule_eui._impulse_categories
        self._cloud_offset = {"E": 0.0, "U": 0.0, "I": 0.0}
        self._cloud_overlay_updated_at = None
        self._cloud_rule_event_owned = False
        self._online_face_updated_at = None
        self._online_face_active = False
        self._online_face_has_effect = False
        self._online_face_fired = []
        self._last_qwen_gesture_signature = None

        self.E = float(self.rules.E_BASELINE)
        self.U = float(self.rules.U_BASELINE)
        self.I = float(self.rules.I_BASELINE)
        self.E_bit = self.U_bit = self.I_bit = 0
        self._latest = {
            "source": "local_idle", "target_reasons": [], "M": "M4",
            "E": self.E, "U": self.U, "I": self.I,
            "E_bit": 0, "U_bit": 0, "I_bit": 0,
            "eui_owner": "rule_engine", "qwen_rule_event_applied": False,
            "cloud_eui_offset": {"E": 0.0, "U": 0.0, "I": 0.0},
            "action_code": "M4U0I0E1", "action_name": "待机", "duration_so_far": 0.0,
        }
        self._last_local = {
            "M": "M4", "m_reason": "无信号(默认兜底)",
            "E": self.E, "U": self.U, "I": self.I,
            "E_bit": 0, "U_bit": 0, "I_bit": 0,
            "eui_reasons": [], "eui_reasons_by_dimension": {}, "fired_stimuli": [],
            "action_code": "M4U0I0E1", "action_name": "待机", "duration_so_far": 0.0,
        }

    def accept_vision_state(self, vision_state, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            state = dict(vision_state or {})
            self._relationships.observe(state, now)
            state.pop("_face_embedding", None)
            state.pop("_face_crop_bgr", None)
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
            was_cloud_available = self._cloud_available
            self._advance_cloud_impulses(now)
            self._cloud_available = True
            self._qwen_result = dict(result)
            current_audio_local_applied = (
                None if audio_state is None
                else bool(audio_state.get("_local_semantics_applied", False))
            )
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

            self._cloud_rule_event_owned = self._qwen_event_is_novel(
                result, now, current_audio_local_applied, audio_state,
                was_cloud_available=was_cloud_available,
            )
            if result.get("scene_cue") == "user_exist":
                # user_exist EUI is exclusively owned by the local offline face
                # detector and never creates a Qwen-selected rule stimulus.
                self._cloud_rule_event_owned = False
                self._refresh_cloud_offset()
            stimulus_keys = (
                self._offline_stimuli_for_qwen(result)
                if self._cloud_rule_event_owned else []
            )
            self._relationships.apply_qwen_result(
                result,
                eligible=self._cloud_rule_event_owned,
                audio_state=audio_state,
                stimulus_keys=stimulus_keys,
            )
            if stimulus_keys:
                for stimulus_key in stimulus_keys:
                    self._fire_cloud_impulse(stimulus_key)
                self._refresh_cloud_offset()
            return self.snapshot()

    def set_cloud_available(self, available, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._cloud_available = bool(available)
            if not available:
                self._qwen_active_until = min(self._qwen_active_until, now)
                self._online_face_updated_at = None
                self._online_face_active = False
                self._online_face_has_effect = False
                self._online_face_fired = []
            return self.snapshot()

    def is_cloud_available(self):
        with self._lock:
            return self._cloud_available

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

            if self._cloud_available:
                # Qwen is the sole high-level perception owner. Do not run the
                # duplicate local speech/gesture semantics. The exact same local
                # EUI engine still advances ambient, touch/physical/environment
                # and the user_exist face path, so cloud switching cannot freeze
                # or jump primary_user_detected and other local state.
                online_eui = self._advance_local_online_eui(
                    vision, audio, touch, physical, events, now
                )
                local = self._cloud_mode_local_decision(
                    vision, audio, touch, physical, safety, events, now,
                    online_eui=online_eui,
                )
            else:
                local = self._rule_engine.update(
                    vision, audio, touch_state=touch, safety_state=safety,
                    physical_state=physical, events=events, now=now,
                    friendliness_score=self._relationships.friendliness_score(),
                )
                self._last_local = dict(local)
            self._advance_cloud_impulses(now)
            fused = self._fuse(local, vision, audio, physical, now)
            self._relationships.after_decision(
                fused if self._cloud_available else local, vision, now
            )
            self._latest = fused
            return self.snapshot()

    def _cloud_mode_local_decision(self, vision, audio, touch, physical, safety, events, now,
                                   online_eui=None):
        """Resolve only local non-EUI overrides while the model is healthy."""
        local = dict(self._last_local)
        online_eui = dict(online_eui or {})
        local.update({
            key: online_eui.get(key, local.get(key))
            for key in ("E", "U", "I", "E_bit", "U_bit", "I_bit")
        })
        bits = {
            "E_bit": int(local.get("E_bit", 0)),
            "U_bit": int(local.get("U_bit", 0)),
            "I_bit": int(local.get("I_bit", 0)),
        }
        physical_label = physical.get("physical_state")
        if safety.get("is_triggered") or physical.get("fall_detected"):
            m, reason = "SAFETY_OVERRIDE", "local_safety"
        elif events.get("command_stop_just_detected"):
            m, reason = "COMMAND_STOP", "command_stop_just_detected"
        elif (
            touch.get("touch_detected")
            or physical_label in ("being_carried", "shaking")
            or vision.get("gesture") == "cover_camera"
        ):
            m, reason = "M3", "local_tactile_or_physical"
        elif events.get("loud_noise") or audio.get("beat_detected"):
            m, reason = "M1", "local_audio_environment"
        else:
            m, reason = "M4", "无信号(默认兜底)"
        code = self.rules.build_action_code(m, bits)
        return {
            **local,
            "M": m,
            "m_reason": reason,
            "eui_reasons": list(online_eui.get("reasons", [])),
            "eui_reasons_by_dimension": dict(
                online_eui.get("reasons_by_dimension", {})
            ),
            "fired_stimuli": list(online_eui.get("fired_stimuli", [])),
            "action_code": code,
            "action_name": getattr(self.rules, "ACTION_NAMES", {}).get(code, code),
            "duration_so_far": 0.0,
        }

    def _advance_local_online_eui(self, vision, audio, touch, physical, events, now):
        """Advance exact offline EUI while suppressing Qwen-owned semantics."""
        online_vision = dict(vision or {})
        online_audio = dict(audio or {})
        online_events = dict(events or {})

        # These semantic paths are supplied by Qwen through _cloud_rule_eui.
        # Neutralize the local equivalents so an utterance/gesture is not doubled.
        online_vision["hand_gesture"] = "none"
        online_audio.update({
            "keyword": "none",
            "semantic_intent": "unknown",
            "intent": "unknown",
            "speech_emotion": "unknown",
        })
        online_events["keyword_just_detected"] = False

        # Local face EUI remains exclusive to user_exist. Ambient primary-user
        # presence stays active in every online scene, exactly as it does offline.
        self._online_face_active = self._qwen_result.get("scene_cue") == "user_exist"
        if not self._online_face_active:
            online_vision["face_emotion"] = "unknown"

        result = self._eui_engine.update(
            online_vision,
            online_audio,
            online_events,
            physical_state=physical,
            now=now,
            speech_counts=False,
            touch_state=touch,
            friendliness_score=self._relationships.friendliness_score(),
        )
        self._online_face_updated_at = now
        self._online_face_fired = [
            key for key in result.get("fired_stimuli", [])
            if key.startswith("emotion:face:")
        ]
        self._online_face_has_effect = any(
            abs(state[dim]) >= 0.05
            for key, state in self._eui_engine._impulse_categories.items()
            if key.startswith("emotion:face:")
            for dim in ("E", "U", "I")
        )
        self._last_local.update({
            "E": result["E"], "U": result["U"], "I": result["I"],
            "E_bit": result["E_bit"], "U_bit": result["U_bit"],
            "I_bit": result["I_bit"],
            "eui_reasons": list(result.get("reasons", [])),
            "eui_reasons_by_dimension": dict(result.get("reasons_by_dimension", {})),
            "fired_stimuli": list(result.get("fired_stimuli", [])),
        })
        return result

    def snapshot(self):
        with self._lock:
            return {
                "qwen3": dict(self._qwen_result),
                "cloud_available": self._cloud_available,
                "vision": dict(self._vision_state),
                "audio": dict(self._audio_state),
                "tactile": dict(self._touch_state),
                "physical": dict(self._physical_state),
                "user_relationship": self._relationships.summary(),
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
        elif qwen_active and self._qwen_action == "M1":
            m, source = self._qwen_action, "qwen3"
        elif qwen_active and self._qwen_action == "M4" and local_m == "M4":
            m, source = self._qwen_action, "qwen3"
        else:
            m, source = local_m, self._source_for_local(local_m, vision, physical)

        # Always pass the final fused M through the exact Rule-Based M4 cycler.
        # In offline ticks RuleBasedDecisionEngine has already called these same
        # shared objects once at the same timestamp; the second call is idempotent.
        natural_code = self.rules.build_action_code(m, bits)
        target_code = self._m4_idle_cycler.update(m, natural_code, now)
        action = self._selector.update(target_code, now)
        offset = {key: round(value, 2) for key, value in self._cloud_offset.items()}
        reasons_by_dimension = {
            dim: {
                "ambient": list(
                    ((local.get("eui_reasons_by_dimension") or {}).get(dim) or {}).get(
                        "ambient", []
                    )
                ),
                "impulse": list(
                    ((local.get("eui_reasons_by_dimension") or {}).get(dim) or {}).get(
                        "impulse", []
                    )
                ),
            }
            for dim in ("E", "U", "I")
        }
        cloud_reason_lines = []
        for stimulus_key, state in self._cloud_impulse_categories.items():
            parts = []
            base_ceilings = getattr(self.rules, "STIMULUS_CEILINGS", {}).get(
                stimulus_key, (0.0, 0.0, 0.0)
            )
            for dim, ceiling in zip(("E", "U", "I"), base_ceilings):
                value = state[dim]
                if abs(value) < 0.05:
                    continue
                pct = min(100.0, abs(value / ceiling) * 100.0) if ceiling else 0.0
                reasons_by_dimension[dim]["impulse"].append(
                    f"大模型→{stimulus_key}{value:+.1f}(余{pct:.0f}%)"
                )
                parts.append(f"{dim}{value:+.1f}")
            if parts:
                cloud_reason_lines.append(
                    f"[事件] 大模型→{stimulus_key} ({', '.join(parts)})"
                )
        m_reason = local.get("m_reason", "")
        if source == "qwen3":
            scene = str(self._qwen_result.get("scene_cue") or "unclear_scene")
            speech_intent = str(self._qwen_result.get("speech_intent") or "none")
            gesture_type = str(self._qwen_result.get("gesture_type") or "none")
            detail = speech_intent if speech_intent != "none" else gesture_type
            m_reason = f"大模型→{scene}"
            if detail != "none":
                m_reason += f"/{detail}"
        return {
            "source": source,
            "target_reasons": self._target_reasons(local_m, vision, audio, physical),
            "m_reason": m_reason,
            "eui_reasons": list(local.get("eui_reasons", [])) + cloud_reason_lines,
            "eui_reasons_by_dimension": reasons_by_dimension,
            "fired_stimuli": list(local.get("fired_stimuli", [])),
            "M": m,
            "local_M": local_m,
            "E": round(self.E, 1), "U": round(self.U, 1), "I": round(self.I, 1),
            **bits,
            "local_EUI": {key: float(local[key]) for key in ("E", "U", "I")},
            "cloud_eui_offset": offset,
            "eui_owner": (
                (
                    "offline_rules(qwen_semantics+local_face)"
                    if self._online_face_has_effect and any(
                        abs(value) >= 0.05 for value in self._cloud_offset.values()
                    )
                    else "local_face_rules"
                    if self._online_face_active or self._online_face_has_effect
                    else "offline_rules_from_qwen"
                )
                if self._cloud_available
                else ("fused" if any(abs(v) >= 0.05 for v in self._cloud_offset.values()) else "rule_engine")
            ),
            # Local ambient/sensor EUI never pauses; only duplicate local
            # speech/gesture semantic triggers are suppressed while Qwen is healthy.
            "local_eui_paused": False,
            "local_face_eui_active": self._cloud_available and self._online_face_active,
            "qwen_rule_event_applied": self._cloud_rule_event_owned and any(
                abs(v) >= 0.05 for v in self._cloud_offset.values()
            ),
            **action,
        }

    def _advance_cloud_impulses(self, now):
        if self._cloud_overlay_updated_at is None:
            self._cloud_overlay_updated_at = now
            return
        dt = max(0.0, now - self._cloud_overlay_updated_at)
        self._cloud_overlay_updated_at = now
        if dt <= 0:
            return
        self._cloud_rule_eui._decay_impulse_categories(
            dt, self._relationships.friendliness_score()
        )
        self._refresh_cloud_offset()

    def _fire_cloud_impulse(self, stimulus_key):
        """Fire one exact Rule-Based stimulus selected by Qwen perception."""
        self._cloud_rule_eui._fired_stimuli_this_frame = []
        self._cloud_rule_eui._fire_stimulus(
            stimulus_key, self._relationships.friendliness_score()
        )

    def _refresh_cloud_offset(self):
        self._cloud_offset = {
            key: sum(state[key] for state in self._cloud_impulse_categories.values())
            for key in ("E", "U", "I")
        }

    def _qwen_event_is_novel(self, result, now, current_audio_local_applied=None,
                             audio_state=None,
                             was_cloud_available=False):
        scene_cue = str(result.get("scene_cue") or "")
        if scene_cue.startswith("user_gesture_"):
            gesture_signature = (
                scene_cue,
                str(result.get("gesture_type") or "none"),
            )
            gesture_edge = gesture_signature != self._last_qwen_gesture_signature
            self._last_qwen_gesture_signature = gesture_signature
        else:
            gesture_edge = True
            self._last_qwen_gesture_signature = None

        if was_cloud_available:
            if scene_cue.startswith("user_speaking_"):
                return bool(str((audio_state or {}).get("text") or "").strip())
            if scene_cue.startswith("user_gesture_"):
                return gesture_edge
            return False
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
            if scene_cue.startswith("user_gesture_") and (
                self._vision_state.get("hand_gesture") not in (None, "", "none", "unknown")
                or self._vision_state.get("command_stop_gesture")
            ):
                return False
        if scene_cue.startswith("user_speaking_"):
            # False means this sentence deliberately bypassed local BGE
            # semantics, so Qwen perception selects its offline stimulus key.
            if current_audio_local_applied is False:
                return True
            audio = self._audio_state if now < self._audio_active_until else {}
            if current_audio_local_applied is True or (
                audio.get("semantic_intent") not in (None, "", "unknown")
                or audio.get("speech_emotion") not in (None, "", "unknown")
            ):
                return False
        if scene_cue.startswith("user_speaking_"):
            return bool(str((audio_state or {}).get("text") or "").strip())
        if scene_cue.startswith("user_gesture_"):
            return gesture_edge
        return False

    @staticmethod
    def _offline_stimuli_for_qwen(result):
        scene = str((result or {}).get("scene_cue") or "")
        speech_intent = str((result or {}).get("speech_intent") or "none")
        speech_map = {
            "praise": ["intent:praise"],
            "touch_affection": ["intent:touch_affection"],
            "greeting": ["intent:greeting"],
            "greeting_with_name": ["intent:greeting", "keyword"],
            "question": ["intent:question"],
            "emotional_disclosure": ["intent:emotional_disclosure"],
            "goodbye": ["intent:goodbye"],
            "teasing": ["intent:teasing"],
            # The current Rule-Based project has no separate verbal_abuse
            # stimulus; retain the perception distinction but reuse its only
            # malicious-language EUI mechanism exactly.
            "verbal_abuse": ["intent:teasing"],
        }
        if scene.startswith("user_speaking_"):
            return list(speech_map.get(speech_intent, []))
        gesture_type = str((result or {}).get("gesture_type") or "none")
        gesture_map = {
            "open_palm": "gesture:open_palm",
            "thumbs_up": "gesture:thumbs_up",
            "victory": "gesture:victory",
            "love_you": "gesture:love_you",
            "thumbs_down": "gesture:thumbs_down",
        }
        if scene == "user_gesture_positive" and gesture_type in {
            "open_palm", "thumbs_up", "victory", "love_you",
        }:
            return [gesture_map[gesture_type]]
        if scene == "user_gesture_negative" and gesture_type == "thumbs_down":
            return [gesture_map[gesture_type]]
        return []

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
