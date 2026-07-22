import os
import time
import unittest

from decision_fusion import (
    BUNDLED_DECISION_ENGINE_PATH,
    DEFAULT_DECISION_ENGINE_PATH,
    QWEN_EUI_MAX_OFFSET,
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
        after_tick = self.fusion.tick(now=self.now)["fused_decision"]
        self.assertEqual(after_tick["M"], "M1")
        self.assertGreater(after_tick["I"], before["I"])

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

    def test_verbal_abuse_is_one_shot_jump_and_reaches_u1(self):
        self.fusion.accept_audio_state(
            {"text": "你真垃圾", "intent": "verbal_abuse", "keyword": "none"},
            now=self.now,
        )
        first = self.fusion.tick(now=self.now)["fused_decision"]
        second = self.fusion.tick(now=self.now + 0.1)["fused_decision"]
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
             "delta_E": 1, "delta_U": 0, "delta_I": 1}, now=self.now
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

    def test_qwen_eui_is_bounded_and_does_not_mutate_local_engine(self):
        control = LocalDecisionFusion()
        self.fusion.accept_qwen(
            {"scene_cue": "unclear_scene", "action": "M4",
             "delta_E": 99, "delta_U": -99, "delta_I": 99}, now=self.now
        )
        self.fusion.tick(now=self.now)
        enhanced = self.fusion.tick(now=self.now + 1.0)["fused_decision"]
        control.tick(now=self.now)
        baseline = control.tick(now=self.now + 1.0)["fused_decision"]
        for key in ("E", "U", "I"):
            self.assertAlmostEqual(
                getattr(self.fusion._eui_engine, f"{key}_base"),
                getattr(control._eui_engine, f"{key}_base"), places=6,
            )
            self.assertLessEqual(abs(enhanced["cloud_eui_offset"][key]), QWEN_EUI_MAX_OFFSET)
        self.assertEqual(enhanced["local_EUI"], baseline["local_EUI"])

    def test_disconnect_releases_overlay_smoothly(self):
        self.fusion.accept_qwen(
            {"scene_cue": "unclear_scene", "action": "M4",
             "delta_E": 2, "delta_U": 0, "delta_I": 2}, now=self.now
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
            {"scene_cue": "user_gesture_to_robot", "action": "M2",
             "delta_E": 2, "delta_U": -2, "delta_I": 2}, now=self.now
        )
        self.fusion.tick(now=self.now)
        result = self.fusion.tick(now=self.now + 0.5)["fused_decision"]
        self.assertEqual(result["cloud_eui_offset"], {"E": 0.0, "U": 0.0, "I": 0.0})
        self.assertFalse(result["qwen_delta_applied"])

    def test_cloud_loss_does_not_reset_local_eui(self):
        state = {"person_present": True, "primary_user_detected": True}
        self.fusion.accept_vision_state(state, now=self.now)
        self.fusion.tick(now=self.now)
        before = self.fusion._eui_engine.I_base
        self.fusion.set_cloud_available(False, now=self.now + 0.1)
        self.fusion.tick(now=self.now + 0.1)
        self.assertGreater(self.fusion._eui_engine.I_base, before)

    def test_bundled_rule_engine_remains_available(self):
        fusion = LocalDecisionFusion(rule_module=load_decision_engine(BUNDLED_DECISION_ENGINE_PATH))
        fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True}, now=self.now
        )
        self.assertEqual(fusion.tick(now=self.now)["fused_decision"]["M"], "M1")


if __name__ == "__main__":
    unittest.main()
