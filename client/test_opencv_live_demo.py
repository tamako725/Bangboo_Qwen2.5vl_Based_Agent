import unittest
from unittest import mock

import numpy as np

import qwen_live_demo as demo
from decision_fusion import LocalDecisionFusion


class OpenCvLiveDemoTests(unittest.TestCase):
    def test_cloud_transport_defaults_to_point_seven_seconds(self):
        self.assertEqual(demo.runtime.FRAME_SEND_INTERVAL_SECONDS, 0.7)

    def test_chinese_font_and_offline_status_summary(self):
        font = demo._ui_font(18)
        self.assertNotEqual(font.getbbox("中文状态"), font.getbbox("????"))
        with mock.patch.dict("os.environ", {"BOMB_CLOUD_ENABLED": "0"}):
            with mock.patch.object(demo.runtime, "ws_connected", False):
                version, available, unavailable = demo._availability_summary("running")
        self.assertIn("纯离线", version)
        self.assertIn("未接入大模型", version)
        self.assertIn("摄像头", available)
        self.assertIn("麦克风", available)
        self.assertIn("不可用输入", unavailable)

    def test_overlay_renders_complete_local_snapshot(self):
        demo.runtime.decision_fusion = LocalDecisionFusion()
        demo.runtime.decision_fusion.accept_vision_state({
            "person_present": True,
            "primary_user_detected": True,
            "primary_user_face_area_ratio": 0.03,
            "distance_trend": "stable",
            "distance_level": "mid",
            "detected_persons": [{
                "bbox": [900, 120, 1180, 680],
                "face_bbox": [970, 150, 1080, 280],
                "face_area_ratio": 0.03,
                "confidence": 0.9,
                "is_primary": True,
            }],
        }, now=100.0)
        snapshot = demo.runtime.decision_fusion.tick(now=100.1)
        frame = np.full((720, 1280, 3), 255, dtype=np.uint8)
        demo._draw_panel(frame, snapshot, "running", 30.0)
        self.assertFalse(np.all(frame == 255))
        self.assertTrue(np.any(frame[120:680, 900:1180, 2] > frame[120:680, 900:1180, 1]))

    def test_online_overlay_uses_offline_layout_and_marks_qwen_in_reasons(self):
        demo.runtime.decision_fusion = LocalDecisionFusion()
        snapshot = {
            "cloud_available": True,
            "qwen3": {
                "scene_cue": "user_speaking_positive",
                "action": "M2",
                "speech_intent": "praise",
                "confidence": 0.9,
                "reason": "用户友好地向邦布问候",
            },
            "fused_decision": {
                "M": "M2", "m_reason": "大模型→user_speaking_positive/praise",
                "action_code": "M2U0I1E1", "action_name": "温柔回应",
                "E": 45.0, "U": 12.0, "I": 58.0,
                "E_bit": 0, "U_bit": 0, "I_bit": 1,
                "duration_so_far": 0.7,
                "eui_reasons_by_dimension": {
                    "E": {"ambient": [], "impulse": ["大模型→intent:praise+9.0(余60%)"]},
                    "U": {"ambient": [], "impulse": ["大模型→intent:praise-3.0(余60%)"]},
                    "I": {"ambient": [], "impulse": ["大模型→intent:praise+18.0(余60%)"]},
                },
            },
            "vision": {}, "audio": {}, "tactile": {}, "physical": {},
            "user_relationship": {},
        }
        captured = {}

        def capture_lines(_frame, lines, line_height=24):
            captured["text"] = "\n".join(line[0] for line in lines)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with mock.patch.object(demo, "_draw_unicode_text_lines", side_effect=capture_lines):
            demo._draw_panel(frame, snapshot, "running", 30.0)
        text = captured["text"]
        self.assertIn(">>> M=M2[大模型→user_speaking_positive/praise]", text)
        self.assertIn("E 事件: 大模型→intent:praise+9.0(余60%)", text)
        self.assertNotIn("大模型系统", text)
        self.assertNotIn("scene_cue", text)
        self.assertNotIn("模型输出", text)
        self.assertNotIn("EUI负责人", text)
        self.assertNotIn("最终融合", text)

    def test_offline_overlay_only_adds_retry_countdown(self):
        lines = demo._cloud_notice_lines({
            "cloud_available": False,
            "qwen3": {
                "scene_cue": "user_speaking_positive", "action": "M2",
                "reason": "这条旧结果在离线后不应显示",
            },
        }, retry_seconds=87, cloud_status="local_only")
        text = "\n".join(line[0] for line in lines)
        self.assertIn("大模型离线：87秒后重新尝试连接", text)
        self.assertNotIn("scene_cue", text)
        self.assertNotIn("这条旧结果", text)

    def test_cloud_retry_countdown_uses_next_probe_time(self):
        with mock.patch.object(demo.runtime, "ws_connected", False), \
             mock.patch.object(demo.runtime, "cloud_status", "local_only"), \
             mock.patch.object(demo.runtime, "cloud_retry_at", 112.2):
            self.assertEqual(demo.runtime.cloud_retry_seconds(now=100.0), 13)

    def test_online_overlay_reads_latest_asr_display_cache(self):
        demo.runtime.decision_fusion = LocalDecisionFusion()
        snapshot = demo.runtime.decision_fusion.snapshot()
        snapshot["cloud_available"] = True
        snapshot["qwen3"] = {
            "scene_cue": "user_speaking_normal", "action": "M2",
            "speech_intent": "greeting_with_name",
        }
        captured = {}

        def capture_lines(_frame, lines, line_height=24):
            captured["text"] = "\n".join(line[0] for line in lines)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with mock.patch.object(demo.runtime, "latest_transcript_display", "你好，邦布"), \
             mock.patch.object(demo, "_draw_unicode_text_lines", side_effect=capture_lines):
            demo._draw_panel(frame, snapshot, "running", 30.0)
        self.assertIn("ASR文本：你好，邦布", captured["text"])

    def test_online_overlay_shows_shared_relationship_state_and_qwen_event(self):
        snapshot = {
            "cloud_available": True,
            "qwen3": {"scene_cue": "user_gesture_positive", "action": "M2",
                      "speech_intent": "none", "gesture_type": "open_palm"},
            "vision": {}, "audio": {}, "tactile": {}, "physical": {},
            "user_relationship": {
                "display_label": "known01",
                "friendliness_score": 3.175,
                "friendliness_tier": "清晰信号",
                "familiarity_coefficient": 1.1,
                "familiarity_tier": "临时授权",
                "cumulative_interaction_seconds": 372.0,
                "last_relationship_event": {
                    "source": "qwen3_offline_rules",
                    "scene_cue": "user_gesture_positive",
                    "speech_intent": "none",
                    "gesture_type": "open_palm",
                    "event_keys": ["gesture:open_palm"],
                    "score_delta": 0.175,
                },
            },
            "fused_decision": {},
        }
        captured = {}

        def capture_lines(_frame, lines, line_height=24):
            captured["text"] = "\n".join(line[0] for line in lines)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with mock.patch.object(demo, "_draw_unicode_text_lines", side_effect=capture_lines):
            demo._draw_panel(frame, snapshot, "running", 30.0)
        self.assertIn("用户关系：user=known01", captured["text"])
        self.assertIn("熟悉度=1.1 [临时授权]", captured["text"])
        self.assertIn("累计存在时长=00:06:12", captured["text"])
        self.assertNotIn("大模型感知→离线关系规则", captured["text"])
        self.assertNotIn("事件=gesture:open_palm", captured["text"])

    def test_relationship_friendliness_is_rendered_with_one_decimal(self):
        text = "\n".join(line[0] for line in demo._relationship_lines({
            "display_label": "known01",
            "friendliness_score": 3.175,
            "friendliness_tier": "清晰信号",
            "familiarity_coefficient": 1.1,
            "familiarity_tier": "临时授权",
            "cumulative_interaction_seconds": 1.0,
        }))
        self.assertIn("好感度=3.2", text)
        self.assertNotIn("3.175", text)


if __name__ == "__main__":
    unittest.main()
