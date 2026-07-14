import os
import time
import unittest

from decision_fusion import DEFAULT_DECISION_ENGINE_PATH, LocalDecisionFusion


@unittest.skipUnless(os.path.isfile(DEFAULT_DECISION_ENGINE_PATH), "rule engine is not available")
class LocalDecisionFusionTests(unittest.TestCase):
    def setUp(self):
        self.now = time.monotonic()
        self.fusion = LocalDecisionFusion()

    def test_touch_overrides_qwen_with_m3(self):
        self.fusion.accept_qwen(
            {"action": "M2", "delta_E": 1, "delta_U": 0, "delta_I": 1},
            now=self.now,
        )
        result = self.fusion.accept_local_state(
            touch_state={
                "touch_detected": True,
                "touch_type": "tap",
                "touch_area": "head",
                "duration_ms": 100,
            },
            now=self.now + 0.1,
        )
        self.assertEqual(result["fused_decision"]["M"], "M3")
        self.assertTrue(result["fused_decision"]["action_code"].startswith("M3"))

    def test_fall_has_highest_priority(self):
        result = self.fusion.accept_local_state(
            physical_state={"physical_state": "fallen", "fall_detected": True},
            now=self.now,
        )
        self.assertEqual(result["fused_decision"]["M"], "SAFETY_OVERRIDE")
        self.assertEqual(result["fused_decision"]["action_code"], "SAFETY_OVERRIDE")

    def test_fall_is_a_bounded_safety_event(self):
        fusion = LocalDecisionFusion(physical_stale_seconds=0.5)
        fusion.accept_local_state(
            physical_state={"physical_state": "fallen", "fall_detected": True},
            now=self.now,
        )
        result = fusion.tick(now=self.now + 0.6)
        self.assertEqual(result["fused_decision"]["M"], "M4")

    def test_touch_state_expires(self):
        fusion = LocalDecisionFusion(touch_active_seconds=0.5)
        fusion.accept_local_state(
            touch_state={
                "touch_detected": True,
                "touch_type": "pat",
                "touch_area": "hand",
                "duration_ms": 300,
            },
            now=self.now,
        )
        result = fusion.tick(now=self.now + 0.6)
        self.assertFalse(result["tactile"]["touch_detected"])

    def test_default_touch_is_an_event_not_a_three_second_state(self):
        self.fusion.accept_local_state(
            touch_state={
                "touch_detected": True,
                "touch_type": "tap",
                "touch_area": "head",
                "duration_ms": 100,
            },
            now=self.now,
        )
        result = self.fusion.tick(now=self.now + 0.3)
        self.assertFalse(result["tactile"]["touch_detected"])
        self.assertEqual(result["fused_decision"]["M"], "M4")
        # ActionSelector still protects the already-started M3 animation.
        self.assertTrue(result["fused_decision"]["action_code"].startswith("M3"))

    def test_qwen_cannot_trigger_m1(self):
        result = self.fusion.accept_qwen(
            {"action": "M1", "delta_E": 1, "delta_U": 0, "delta_I": 0},
            now=self.now,
        )
        self.assertEqual(result["fused_decision"]["M"], "M4")
        self.assertEqual(result["fused_decision"]["source"], "local_idle")

    def test_qwen_delta_enters_old_engine_event_layer(self):
        result = self.fusion.accept_qwen(
            {"action": "M4", "delta_E": 1, "delta_U": 0, "delta_I": 2},
            now=self.now,
        )
        decision = result["fused_decision"]
        self.assertGreaterEqual(decision["E"], 45.0)
        self.assertGreaterEqual(decision["I"], 59.0)
        self.assertEqual(decision["I_bit"], 1)
        self.assertEqual(decision["eui_owner"], "qwen")
        self.assertTrue(decision["qwen_delta_applied"])

    def test_locally_confirmed_user_event_does_not_double_apply_qwen_delta(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True},
            now=self.now,
        )
        result = self.fusion.accept_qwen(
            {
                "scene_cue": "user_present_no_interaction",
                "action": "M4",
                "delta_E": 2,
                "delta_U": 1,
                "delta_I": 2,
            },
            now=self.now + 0.1,
        )["fused_decision"]
        self.assertEqual(result["eui_owner"], "rule_engine")
        self.assertFalse(result["qwen_delta_applied"])
        self.assertEqual(self.fusion._eui_engine.E_excess, 0.0)
        self.assertEqual(self.fusion._eui_engine.U_excess, 0.0)
        self.assertEqual(self.fusion._eui_engine.I_excess, 0.0)

    def test_old_audio_rule_suppresses_same_event_qwen_delta(self):
        result = self.fusion.accept_qwen(
            {
                "scene_cue": "user_speaking",
                "action": "M2",
                "delta_E": 2,
                "delta_U": -1,
                "delta_I": 2,
            },
            audio_state={"intent": "praise", "keyword": "none"},
            now=self.now,
        )["fused_decision"]
        self.assertEqual(result["eui_owner"], "rule_engine")
        self.assertFalse(result["qwen_delta_applied"])
        self.assertEqual(self.fusion._eui_engine.E_excess, 0.0)
        self.assertEqual(self.fusion._eui_engine.I_excess, 0.0)

    def test_qwen_gesture_is_not_also_old_engine_gesture_bump(self):
        result = self.fusion.accept_qwen(
            {
                "scene_cue": "user_gesture_to_robot",
                "action": "M2",
                "delta_E": 0,
                "delta_U": 0,
                "delta_I": 1,
            },
            now=self.now,
        )["fused_decision"]
        self.assertEqual(result["eui_owner"], "qwen")
        self.assertAlmostEqual(self.fusion._eui_engine.I_excess, 10.0)

    def test_primary_user_drives_old_engine_interest_target(self):
        before = self.fusion.snapshot()["fused_decision"]["I"]
        result = self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True},
            now=self.now,
        )
        self.assertGreater(result["fused_decision"]["I"], before)

    def test_touch_selects_m3_without_custom_eui_mapping(self):
        before = self.fusion.snapshot()["fused_decision"]
        result = self.fusion.accept_local_state(
            touch_state={
                "touch_detected": True,
                "touch_type": "hold",
                "touch_area": "head",
                "duration_ms": 900,
            },
            now=self.now,
        )["fused_decision"]
        self.assertEqual(result["M"], "M3")
        self.assertEqual(result["E"], before["E"])
        self.assertEqual(result["I"], before["I"])

    def test_pat_does_not_masquerade_as_teasing_intent(self):
        self.fusion.accept_vision_state(
            {"person_present": True, "primary_user_detected": True},
            now=self.now,
        )
        before = self.fusion.snapshot()["fused_decision"]
        result = self.fusion.accept_local_state(
            touch_state={
                "touch_detected": True,
                "touch_type": "pat",
                "touch_area": "belly",
                "duration_ms": 250,
            },
            now=self.now,
        )["fused_decision"]
        self.assertEqual(result["U"], before["U"])
        self.assertGreater(result["I"], before["I"])

    def test_cover_camera_requires_confirmation_then_triggers_m3(self):
        state = {
            "person_present": False,
            "primary_user_detected": False,
            "gesture": "cover_camera",
            "interesting_event": True,
        }
        first = self.fusion.accept_vision_state(state, now=self.now)["fused_decision"]
        self.assertEqual(first["M"], "M1")
        confirmed = self.fusion.accept_vision_state(
            state,
            now=self.now + self.fusion.rules.COVER_CAMERA_M3_MIN_SECONDS,
        )["fused_decision"]
        self.assertEqual(confirmed["M"], "M3")
        self.assertEqual(confirmed["source"], "local_cover_camera")

    def test_cover_camera_eui_is_not_double_counted_by_qwen(self):
        self.fusion.accept_vision_state(
            {
                "person_present": False,
                "gesture": "cover_camera",
                "interesting_event": True,
            },
            now=self.now,
        )
        result = self.fusion.accept_qwen(
            {
                "scene_cue": "unclear_scene",
                "action": "M1",
                "delta_E": 1,
                "delta_U": 2,
                "delta_I": 0,
            },
            now=self.now + 0.1,
        )["fused_decision"]
        self.assertEqual(result["eui_owner"], "rule_engine")
        self.assertFalse(result["qwen_delta_applied"])
        self.assertEqual(self.fusion._eui_engine.U_excess, 0.0)

    def test_stale_physical_state_stops_selecting_m3(self):
        fusion = LocalDecisionFusion(physical_stale_seconds=0.5)
        active = fusion.accept_local_state(
            physical_state={
                "physical_state": "being_carried",
                "fall_detected": False,
                "shake_intensity_active": False,
            },
            now=self.now,
        )["fused_decision"]
        self.assertEqual(active["M"], "M3")
        stale = fusion.tick(now=self.now + 0.6)["fused_decision"]
        self.assertEqual(stale["M"], "M4")

    def test_continuous_shake_uses_new_rule_engine_bonus(self):
        for index in range(25):
            result = self.fusion.accept_local_state(
                physical_state={
                    "physical_state": "shaking",
                    "fall_detected": False,
                    "shake_detected": index % 3 == 0,
                    "shake_trigger_count": index // 3,
                    "shake_intensity_active": True,
                },
                now=self.now + index * 0.1,
            )
        self.assertGreater(self.fusion._eui_engine.U_shake_bonus, 30.0)
        self.assertEqual(result["fused_decision"]["M"], "M3")

    def test_primary_user_triggers_local_m1(self):
        result = self.fusion.accept_vision_state(
            {
                "primary_user_detected": True,
                "distance_trend": "stable",
                "interesting_event": False,
            },
            now=self.now,
        )
        self.assertEqual(result["fused_decision"]["M"], "M1")
        self.assertEqual(result["fused_decision"]["source"], "local_vision")
        self.assertIn(
            "primary_user_detected", result["fused_decision"]["target_reasons"]
        )

    def test_interesting_visual_event_triggers_local_m1(self):
        result = self.fusion.accept_vision_state(
            {
                "primary_user_detected": False,
                "distance_trend": "unknown",
                "interesting_event": True,
            },
            now=self.now,
        )
        self.assertEqual(result["fused_decision"]["M"], "M1")

    def test_qwen_m2_has_priority_over_local_m1(self):
        self.fusion.accept_vision_state(
            {"primary_user_detected": True}, now=self.now
        )
        result = self.fusion.accept_qwen(
            {"action": "M2", "delta_E": 1, "delta_U": 0, "delta_I": 1},
            now=self.now + 0.1,
        )
        self.assertEqual(result["fused_decision"]["M"], "M2")

    def test_stale_vision_no_longer_triggers_m1(self):
        fusion = LocalDecisionFusion(vision_stale_seconds=0.5)
        fusion.accept_vision_state(
            {"primary_user_detected": True}, now=self.now
        )
        result = fusion.tick(now=self.now + 0.6)
        self.assertEqual(result["fused_decision"]["M"], "M4")


if __name__ == "__main__":
    unittest.main()
