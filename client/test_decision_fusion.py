import os
import time
import unittest
from unittest import mock

from decision_fusion import (
    BUNDLED_DECISION_ENGINE_PATH,
    DEFAULT_DECISION_ENGINE_PATH,
    LocalDecisionFusion,
    load_decision_engine,
)


@unittest.skipUnless(os.path.isfile(DEFAULT_DECISION_ENGINE_PATH), "rule engine is not available")
class LocalDecisionFusionTests(unittest.TestCase):
    def setUp(self):
        self.now = time.monotonic()
        self.fusion = LocalDecisionFusion()

    def test_callbacks_publish_state_but_only_tick_advances_decision(self):
        before = self.fusion.snapshot()["fused_decision"]
        after_publish = self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True}, now=self.now
        )["fused_decision"]
        self.assertEqual(after_publish, before)
        self.fusion.tick(now=self.now)
        after_tick = self.fusion.tick(now=self.now + 1.0)["fused_decision"]
        self.assertEqual(after_tick["M"], "M1")
        self.assertGreater(after_tick["I"], before["I"])

    def test_novel_qwen_scene_is_forwarded_to_shared_relationship_manager(self):
        relationship_update = mock.Mock(return_value=True)
        self.fusion._relationships.apply_qwen_result = relationship_update
        audio = {"text": "你真棒，邦布", "_local_semantics_applied": False}
        result = {
            "scene_cue": "user_speaking_positive", "action": "M2",
            "speech_intent": "praise",
        }
        self.fusion.accept_qwen(result, audio_state=audio, now=self.now)
        relationship_update.assert_called_once_with(
            result, eligible=True, audio_state=audio,
            stimulus_keys=["intent:praise"],
        )

    def test_qwen_m_and_eui_reasons_are_marked_as_model_origin(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "eye_contact": True}, now=self.now,
        )
        self.fusion.accept_qwen(
            {"scene_cue": "user_speaking_positive", "action": "M2",
             "speech_intent": "praise", "gesture_type": "none"},
            audio_state={"text": "你真棒", "_local_semantics_applied": False},
            now=self.now,
        )
        decision = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(decision["m_reason"], "大模型→user_speaking_positive/praise")
        impulse_text = " ".join(
            decision["eui_reasons_by_dimension"][dim]["impulse"][0]
            for dim in ("E", "U", "I")
        )
        self.assertIn("大模型→intent:praise", impulse_text)

    def test_offline_tick_matches_complete_reference_rule_engine(self):
        rules = load_decision_engine(DEFAULT_DECISION_ENGINE_PATH)
        direct = rules.RuleBasedDecisionEngine()
        vision = {
            "person_present": True,
            "primary_user_detected": True,
            "distance_trend": "approaching",
            "distance_level": "medium",
            "eye_contact": False,
            "face_emotion": "unknown",
            "hand_gesture": "none",
        }
        self.fusion.accept_vision_state(vision, now=self.now)
        fused = self.fusion.tick(now=self.now)["fused_decision"]
        expected = direct.update(vision, {}, touch_state={}, safety_state={},
                                 physical_state={}, events={}, now=self.now)
        for key in ("M", "E", "U", "I", "E_bit", "U_bit", "I_bit", "action_code"):
            self.assertEqual(fused[key], expected[key], key)

    def test_callback_count_does_not_change_eui_speed(self):
        one = LocalDecisionFusion()
        many = LocalDecisionFusion()
        state = {"person_present": True, "primary_user_detected": True}
        one.accept_vision_state(state, now=self.now)
        for index in range(30):
            many.accept_vision_state(state, now=self.now + index * 0.001)
        a = one.tick(now=self.now + 0.1)["fused_decision"]
        b = many.tick(now=self.now + 0.1)["fused_decision"]
        self.assertEqual((a["E"], a["U"], a["I"]), (b["E"], b["U"], b["I"]))

    def test_rule_m2_still_requires_primary_user_and_confirmation(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "hand_gesture": "open_palm"}, now=self.now
        )
        first = self.fusion.tick(now=self.now)["fused_decision"]
        confirmed = self.fusion.tick(
            now=self.now + self.fusion.rules.M2_CONFIRM_SECONDS
        )["fused_decision"]
        self.assertEqual(first["M"], "M1")
        self.assertEqual(confirmed["M"], "M2")

    def test_speech_without_primary_user_does_not_become_m2(self):
        self.fusion.accept_audio_state(
            {"text": "你好邦布", "intent": "greeting", "keyword": "邦布"}, now=self.now
        )
        result = self.fusion.tick(now=self.now + 0.6)["fused_decision"]
        self.assertNotEqual(result["M"], "M2")

    def test_unknown_speech_has_no_custom_m1_rule(self):
        self.fusion.accept_audio_state(
            {"text": "远处有人讲话", "intent": "unknown", "keyword": "none"}, now=self.now
        )
        self.assertEqual(self.fusion.tick(now=self.now)["fused_decision"]["M"], "M4")

    def test_loud_noise_and_beat_observation_reach_rule_m1(self):
        self.fusion.accept_audio_observation(
            {"speech_detected": False, "beat_detected": False, "loud_noise": True},
            now=self.now,
        )
        self.assertEqual(self.fusion.tick(now=self.now)["fused_decision"]["M"], "M1")

        fusion = LocalDecisionFusion()
        fusion.accept_audio_observation(
            {"speech_detected": False, "beat_detected": False}, now=self.now
        )
        fusion.tick(now=self.now)
        fusion.accept_audio_observation(
            {"speech_detected": False, "beat_detected": True}, now=self.now + 0.1
        )
        self.assertEqual(fusion.tick(now=self.now + 0.1)["fused_decision"]["M"], "M1")

    def test_teasing_is_one_shot_jump_and_reaches_u1(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "eye_contact": True}, now=self.now,
        )
        self.fusion.accept_audio_state(
            {"text": "逗你玩的", "intent": "teasing", "keyword": "none",
             "speech_detected": True},
            now=self.now,
        )
        first = self.fusion.tick(now=self.now)["fused_decision"]
        second = self.fusion.tick(now=self.now + 10.0)["fused_decision"]
        self.assertGreaterEqual(first["U"], self.fusion.rules.U_HYSTERESIS_UP)
        self.assertEqual(first["U_bit"], 1)
        self.assertLess(first["I"], self.fusion.rules.I_BASELINE)
        self.assertLess(second["U"], first["U"])

    def test_local_stop_and_fall_keep_priority(self):
        self.fusion.accept_command_stop({"intent": "command_stop"}, now=self.now)
        stopped = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(stopped["M"], "COMMAND_STOP")
        self.fusion.accept_local_state(
            physical_state={"physical_state": "fallen", "fall_detected": True},
            now=self.now + 0.1,
        )
        fallen = self.fusion.tick(now=self.now + 0.1)["fused_decision"]
        self.assertEqual(fallen["M"], "SAFETY_OVERRIDE")

    def test_touch_enters_rule_engine_m3(self):
        self.fusion.accept_local_state(
            touch_state={"touch_detected": True, "touch_type": "tap",
                         "touch_area": "head", "duration_ms": 100},
            now=self.now,
        )
        result = self.fusion.tick(now=self.now + 0.1)["fused_decision"]
        self.assertEqual(result["M"], "M3")
        self.assertEqual(result["local_M"], "M3")

    def test_qwen_can_enhance_m_without_replacing_local_priority(self):
        self.fusion.accept_qwen(
            {"scene_cue": "unclear_scene", "action": "M2",
             "speech_intent": "none"}, now=self.now
        )
        qwen = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(qwen["local_M"], "M4")
        self.assertEqual(qwen["M"], "M2")
        self.fusion.accept_local_state(
            touch_state={"touch_detected": True, "touch_type": "tap",
                         "touch_area": "head", "duration_ms": 100}, now=self.now + 0.1
        )
        local = self.fusion.tick(now=self.now + 0.1)["fused_decision"]
        self.assertEqual(local["M"], "M3")
        self.assertEqual(local["source"], "local_tactile")

    def test_qwen_user_exist_can_select_m1(self):
        self.fusion.accept_qwen(
            {"scene_cue": "user_exist", "action": "M1",
             "speech_intent": "none"}, now=self.now
        )
        result = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(result["M"], "M1")
        self.assertEqual(result["source"], "qwen3")

    def test_cloud_m4_uses_the_shared_rule_based_idle_cycler(self):
        cycler = self.fusion._rule_engine.m4_idle_cycler
        self.assertIs(self.fusion._m4_idle_cycler, cycler)
        self.assertIs(self.fusion._selector, self.fusion._rule_engine.action_selector)

        with mock.patch.object(
            self.fusion.rules,
            "_weighted_random_choice_excluding",
            return_value="M4U1I1E1",
        ), mock.patch.object(self.fusion.rules.random, "randint", return_value=15):
            self.fusion.accept_qwen(
                {"scene_cue": "unclear_scene", "action": "M4",
                 "speech_intent": "none", "gesture_type": "none"},
                now=self.now,
            )
            first = self.fusion.tick(now=self.now)["fused_decision"]
            self.assertEqual(first["M"], "M4")
            self.assertEqual(first["m_reason"], "大模型→unclear_scene")
            self.assertTrue(cycler.cycling_active)
            self.assertEqual(cycler.current_override_code, "M4U1I1E1")
            self.assertEqual(cycler.loops_target, 15)
            started_at = cycler.cycle_started_at

            # The same online M4 session keeps the chosen sub-state instead of
            # rebuilding a natural M4 code on every cloud response.
            self.fusion.accept_qwen(
                {"scene_cue": "unclear_scene", "action": "M4",
                 "speech_intent": "none", "gesture_type": "none"},
                now=self.now + 1.0,
            )
            self.fusion.tick(now=self.now + 1.0)
            self.assertEqual(cycler.current_override_code, "M4U1I1E1")
            self.assertEqual(cycler.cycle_started_at, started_at)

            # Leaving M4 resets the same state, matching Rule-Based behavior.
            self.fusion.accept_qwen(
                {"scene_cue": "user_exist", "action": "M1",
                 "speech_intent": "none", "gesture_type": "none"},
                now=self.now + 1.1,
            )
            self.fusion.tick(now=self.now + 1.1)
            self.assertFalse(cycler.cycling_active)
            self.assertIsNone(cycler.m4_entered_at)

    def test_cloud_speech_semantics_use_exact_offline_greeting_and_keyword_events(self):
        self.fusion.accept_qwen(
            {"scene_cue": "user_speaking_normal", "action": "M2",
             "speech_intent": "greeting_with_name"},
            audio_state={
                "text": "你好邦布", "intent": "unknown", "keyword": "邦布",
                "speech_emotion": "happy", "_local_semantics_applied": False,
            },
            now=self.now,
        )
        self.fusion.tick(now=self.now)
        result = self.fusion.tick(now=self.now + 0.5)["fused_decision"]
        self.assertTrue(result["qwen_rule_event_applied"])
        self.assertEqual(result["cloud_eui_offset"]["E"], 0.0)
        self.assertEqual(result["cloud_eui_offset"]["U"], 0.0)
        self.assertGreater(result["cloud_eui_offset"]["I"], 0.0)

    def test_healthy_cloud_sanitizes_local_asr_eui_events(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "eye_contact": True}, now=self.now
        )
        before = self.fusion.tick(now=self.now)["fused_decision"]["local_EUI"]
        self.fusion.set_cloud_available(True, now=self.now)
        self.fusion.accept_audio_state(
            {"text": "你真棒", "intent": "praise", "keyword": "邦布",
             "speech_emotion": "happy", "_local_semantics_applied": True},
            now=self.now,
        )
        online = self.fusion.tick(now=self.now + 0.5)["fused_decision"]
        self.assertEqual(online["local_EUI"]["E"], before["E"])
        self.assertEqual(online["local_EUI"]["U"], before["U"])
        self.assertGreater(online["local_EUI"]["I"], before["I"])
        self.assertIn(
            "primary_user_detected+5",
            online["eui_reasons_by_dimension"]["I"]["ambient"],
        )
        self.assertNotIn("intent:praise", " ".join(online["eui_reasons"]))
        self.assertFalse(online["local_eui_paused"])
        self.assertEqual(online["eui_owner"], "offline_rules_from_qwen")

    def test_primary_user_i_ambient_matches_offline_across_cloud_switch(self):
        control = LocalDecisionFusion()
        vision = {
            "person_present": True,
            "primary_user_detected": True,
            "eye_contact": True,
            "face_emotion": "unknown",
            "hand_gesture": "none",
        }
        self.fusion.accept_vision_state(vision, now=self.now)
        control.accept_vision_state(vision, now=self.now)
        self.fusion.tick(now=self.now)
        control.tick(now=self.now)

        self.fusion.accept_qwen(
            {"scene_cue": "user_exist", "action": "M1",
             "speech_intent": "none", "gesture_type": "none"},
            now=self.now,
        )
        online = self.fusion.tick(now=self.now + 1.0)["fused_decision"]
        offline_control = control.tick(now=self.now + 1.0)["fused_decision"]
        self.assertEqual(online["local_EUI"]["I"], offline_control["local_EUI"]["I"])
        self.assertIn(
            "primary_user_detected+5",
            online["eui_reasons_by_dimension"]["I"]["ambient"],
        )

        self.fusion.set_cloud_available(False, now=self.now + 1.0)
        switched = self.fusion.tick(now=self.now + 2.0)["fused_decision"]
        offline_control = control.tick(now=self.now + 2.0)["fused_decision"]
        self.assertEqual(switched["local_EUI"]["I"], offline_control["local_EUI"]["I"])

    def test_cloud_disconnect_resumes_local_eui_on_next_tick(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "eye_contact": True, "face_emotion": "unknown"}, now=self.now
        )
        self.fusion.tick(now=self.now)
        self.fusion.set_cloud_available(True, now=self.now)
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "eye_contact": True, "face_emotion": "happy"}, now=self.now + 1.0
        )
        paused = self.fusion.tick(now=self.now + 1.0)["fused_decision"]
        self.assertEqual(paused["local_EUI"]["E"], self.fusion.rules.E_BASELINE)

        self.fusion.set_cloud_available(False, now=self.now + 1.0)
        resumed = self.fusion.tick(now=self.now + 1.1)["fused_decision"]
        self.assertFalse(resumed["local_eui_paused"])
        self.assertGreater(resumed["local_EUI"]["E"], paused["local_EUI"]["E"])

    def test_local_stop_and_safety_still_override_healthy_cloud(self):
        self.fusion.set_cloud_available(True, now=self.now)
        self.fusion.accept_command_stop(
            {"text": "停下来", "intent": "command_stop"}, now=self.now
        )
        stopped = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(stopped["M"], "COMMAND_STOP")

        self.fusion.accept_local_state(
            physical_state={"physical_state": "fallen", "fall_detected": True},
            now=self.now + 0.1,
        )
        fallen = self.fusion.tick(now=self.now + 0.1)["fused_decision"]
        self.assertEqual(fallen["M"], "SAFETY_OVERRIDE")

    def test_qwen_perception_does_not_accept_model_eui_and_does_not_mutate_local_engine(self):
        control = LocalDecisionFusion()
        self.fusion.accept_qwen(
            {"scene_cue": "unclear_scene", "action": "M4",
             "speech_intent": "none", "delta_E": 99, "delta_U": -99,
             "delta_I": 99}, now=self.now
        )
        self.fusion.tick(now=self.now)
        enhanced = self.fusion.tick(now=self.now + 1.0)["fused_decision"]
        control.tick(now=self.now)
        baseline = control.tick(now=self.now + 1.0)["fused_decision"]
        self.assertEqual(enhanced["cloud_eui_offset"], {"E": 0.0, "U": 0.0, "I": 0.0})
        self.assertEqual(enhanced["local_EUI"], baseline["local_EUI"])

    def test_qwen_teasing_uses_exact_offline_sixty_percent_impulse_step(self):
        audio = {"text": "小笨蛋", "_local_semantics_applied": False}
        self.fusion.accept_qwen(
            {"scene_cue": "user_speaking_negative", "action": "M2",
             "speech_intent": "teasing"}, audio_state=audio, now=self.now
        )
        first = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(first["cloud_eui_offset"]["U"], 30.0)
        self.assertEqual(first["cloud_eui_offset"]["I"], -18.0)
        self.assertEqual(first["U"], self.fusion.rules.U_BASELINE + 30.0)

    def test_repeated_new_teasing_utterances_approach_offline_ceiling(self):
        event = {
            "scene_cue": "user_speaking_negative", "action": "M2",
            "speech_intent": "teasing",
        }
        audio = {"text": "小笨蛋", "_local_semantics_applied": False}
        self.fusion.accept_qwen(event, audio_state=audio, now=self.now)
        self.assertEqual(
            self.fusion.tick(now=self.now)["fused_decision"]["cloud_eui_offset"]["U"],
            30.0,
        )
        self.fusion.accept_qwen(event, audio_state=audio, now=self.now)
        second = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(second["cloud_eui_offset"]["U"], 42.0)
        for _ in range(20):
            self.fusion.accept_qwen(event, audio_state=audio, now=self.now)
        saturated = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertLessEqual(saturated["cloud_eui_offset"]["U"], 50.0)
        self.assertGreater(saturated["cloud_eui_offset"]["U"], 49.9)

    def test_qwen_teasing_uses_offline_recovery_half_life_override(self):
        self.fusion.accept_qwen(
            {"scene_cue": "user_speaking_negative", "action": "M2",
             "speech_intent": "teasing"},
            audio_state={"text": "逗你的", "_local_semantics_applied": False},
            now=self.now,
        )
        self.fusion.tick(now=self.now)
        recovered = self.fusion.tick(now=self.now + 200.0)["fused_decision"]
        self.assertAlmostEqual(recovered["cloud_eui_offset"]["U"], 15.0, places=2)

    def test_all_qwen_speech_intents_map_to_offline_stimulus_keys(self):
        expected = {
            "praise": ["intent:praise"],
            "touch_affection": ["intent:touch_affection"],
            "greeting": ["intent:greeting"],
            "greeting_with_name": ["intent:greeting", "keyword"],
            "question": ["intent:question"],
            "emotional_disclosure": ["intent:emotional_disclosure"],
            "goodbye": ["intent:goodbye"],
            "teasing": ["intent:teasing"],
            "verbal_abuse": ["intent:teasing"],
        }
        for speech_intent, keys in expected.items():
            with self.subTest(speech_intent=speech_intent):
                self.assertEqual(
                    self.fusion._offline_stimuli_for_qwen({
                        "scene_cue": "user_speaking_normal",
                        "speech_intent": speech_intent,
                    }),
                    keys,
                )

    def test_sustained_qwen_gesture_fires_once_and_rearms_after_user_exist(self):
        self.fusion.accept_qwen(
            {"scene_cue": "user_exist", "action": "M1", "speech_intent": "none"},
            now=self.now,
        )
        gesture = {
            "scene_cue": "user_gesture_positive", "action": "M2",
            "speech_intent": "none",
            "gesture_type": "open_palm",
        }
        self.fusion.accept_qwen(gesture, now=self.now)
        first = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(first["cloud_eui_offset"]["E"], 9.0)
        self.assertEqual(first["cloud_eui_offset"]["U"], -3.0)

        self.fusion.accept_qwen(gesture, now=self.now)
        repeated = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(repeated["cloud_eui_offset"], first["cloud_eui_offset"])

        self.fusion.accept_qwen(
            {"scene_cue": "user_exist", "action": "M1", "speech_intent": "none"},
            now=self.now,
        )
        self.fusion.accept_qwen(gesture, now=self.now)
        rearmed = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertGreater(rearmed["cloud_eui_offset"]["E"], first["cloud_eui_offset"]["E"])

    def test_qwen_gesture_types_map_to_exact_offline_stimulus_keys(self):
        expected = {
            "open_palm": "gesture:open_palm",
            "thumbs_up": "gesture:thumbs_up",
            "victory": "gesture:victory",
            "love_you": "gesture:love_you",
        }
        for gesture_type, event_key in expected.items():
            with self.subTest(gesture_type=gesture_type):
                self.assertEqual(
                    self.fusion._offline_stimuli_for_qwen({
                        "scene_cue": "user_gesture_positive",
                        "speech_intent": "none",
                        "gesture_type": gesture_type,
                    }),
                    [event_key],
                )
        self.assertEqual(
            self.fusion._offline_stimuli_for_qwen({
                "scene_cue": "user_gesture_negative",
                "speech_intent": "none",
                "gesture_type": "thumbs_down",
            }),
            ["gesture:thumbs_down"],
        )
        self.assertEqual(
            self.fusion._offline_stimuli_for_qwen({
                "scene_cue": "user_gesture_normal",
                "speech_intent": "none",
                "gesture_type": "other",
            }),
            [],
        )

    def test_changing_positive_gesture_type_creates_a_new_offline_edge(self):
        first_gesture = {
            "scene_cue": "user_gesture_positive", "action": "M2",
            "speech_intent": "none", "gesture_type": "open_palm",
        }
        second_gesture = {
            "scene_cue": "user_gesture_positive", "action": "M2",
            "speech_intent": "none", "gesture_type": "thumbs_up",
        }
        self.fusion.accept_qwen(first_gesture, now=self.now)
        first = self.fusion.tick(now=self.now)["fused_decision"]
        self.fusion.accept_qwen(second_gesture, now=self.now)
        second = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertGreater(second["cloud_eui_offset"]["E"], first["cloud_eui_offset"]["E"])
        self.assertTrue(second["qwen_rule_event_applied"])

    def test_user_exist_ignores_model_eui_and_uses_local_face_rule(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "face_emotion": "angry"}, now=self.now
        )
        self.fusion.accept_qwen(
            {"scene_cue": "user_exist", "action": "M1",
             "speech_intent": "none"}, now=self.now
        )
        first = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(first["cloud_eui_offset"], {"E": 0.0, "U": 0.0, "I": 0.0})
        self.assertEqual(first["U"], self.fusion.rules.U_BASELINE + 12.0)
        self.assertEqual(first["I"], self.fusion.rules.I_BASELINE)
        self.assertTrue(first["local_face_eui_active"])
        self.assertEqual(first["eui_owner"], "local_face_rules")
        self.assertIn("emotion:face:angry", " ".join(first["fired_stimuli"]))

        # The same sustained local face label is edge-triggered exactly once;
        # it decays instead of being re-fired every cloud polling cycle.
        repeated = self.fusion.tick(now=self.now + 0.7)["fused_decision"]
        self.assertLess(repeated["U"], first["U"])
        self.assertEqual(repeated["fired_stimuli"], [])

    def test_local_face_rule_is_not_triggered_outside_user_exist(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "face_emotion": "angry"}, now=self.now
        )
        self.fusion.accept_qwen(
            {"scene_cue": "user_speaking_normal", "action": "M2",
             "speech_intent": "question"}, now=self.now
        )
        result = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(result["U"], self.fusion.rules.U_BASELINE)
        self.assertFalse(result["local_face_eui_active"])

    def test_disconnect_releases_overlay_smoothly(self):
        self.fusion.accept_qwen(
            {"scene_cue": "user_speaking_positive", "action": "M2",
             "speech_intent": "praise"},
            audio_state={"text": "你真棒", "_local_semantics_applied": False},
            now=self.now,
        )
        self.fusion.tick(now=self.now)
        online = self.fusion.tick(now=self.now + 1.0)["fused_decision"]
        self.fusion.set_cloud_available(False, now=self.now + 1.0)
        just_offline = self.fusion.tick(now=self.now + 1.1)["fused_decision"]
        later = self.fusion.tick(now=self.now + 5.1)["fused_decision"]
        self.assertGreater(just_offline["cloud_eui_offset"]["E"], 0.0)
        self.assertLess(just_offline["cloud_eui_offset"]["E"], online["cloud_eui_offset"]["E"])
        self.assertLess(later["cloud_eui_offset"]["E"], just_offline["cloud_eui_offset"]["E"])

    def test_locally_seen_open_palm_is_not_counted_twice(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True,
             "hand_gesture": "open_palm"}, now=self.now
        )
        self.fusion.accept_qwen(
            {"scene_cue": "user_gesture_positive", "action": "M2",
             "speech_intent": "none", "gesture_type": "open_palm"}, now=self.now
        )
        self.fusion.tick(now=self.now)
        result = self.fusion.tick(now=self.now + 0.5)["fused_decision"]
        self.assertEqual(result["cloud_eui_offset"], {"E": 0.0, "U": 0.0, "I": 0.0})
        self.assertFalse(result["qwen_rule_event_applied"])

    def test_cloud_loss_does_not_reset_local_eui(self):
        state = {"person_present": True, "primary_user_detected": True}
        self.fusion.accept_vision_state(state, now=self.now)
        self.fusion.tick(now=self.now)
        before = self.fusion.tick(now=self.now)["fused_decision"]["local_EUI"]["I"]
        self.fusion.set_cloud_available(False, now=self.now + 0.1)
        after = self.fusion.tick(now=self.now + 1.1)["fused_decision"]["local_EUI"]["I"]
        self.assertGreater(after, before)

    def test_bundled_rule_engine_remains_available(self):
        fusion = LocalDecisionFusion(rule_module=load_decision_engine(BUNDLED_DECISION_ENGINE_PATH))
        fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True}, now=self.now
        )
        self.assertEqual(fusion.tick(now=self.now)["fused_decision"]["M"], "M1")


if __name__ == "__main__":
    unittest.main()
