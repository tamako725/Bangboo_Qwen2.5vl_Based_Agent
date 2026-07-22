import base64
import json
import tempfile
import unittest
from pathlib import Path

from sim.qwen_sim_bridge import QwenSimBridge, QwenSimBridgeError


class QwenSimBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.state_path = Path(self.temp_dir.name) / "decision.json"
        self.requests = []

    def bridge_for(self, response):
        def transport(url, payload, timeout):
            self.requests.append((url, payload, timeout))
            return dict(response)

        return QwenSimBridge(
            "ws://model.test/ws",
            state_path=self.state_path,
            timeout=7,
            transport=transport,
        )

    def test_text_inference_writes_full_simulator_action(self):
        bridge = self.bridge_for({
            "action": "M2",
            "delta_E": 1,
            "delta_U": 0,
            "delta_I": 1,
            "confidence": 0.8,
            "scene_cue": "user_speaking",
        })

        result = bridge.infer({"speech_text": "你好", "intent": "greeting"})

        self.assertEqual(result["decision"]["action_code"], "M2U0I1E1")
        self.assertEqual(result["decision"]["M"], "M2")
        self.assertEqual(result["decision"]["I"], 49.6)
        written = json.loads(self.state_path.read_text())
        self.assertEqual(written["action_code"], "M2U0I1E1")
        self.assertEqual(written["debug"]["source"], "qwen3_vl_sim_bridge")
        _, payload, timeout = self.requests[0]
        self.assertEqual(payload["speech_text"], "你好")
        self.assertTrue(payload["speech_detected"])
        self.assertFalse(payload["vision_context"]["camera_active"])
        self.assertEqual(timeout, 7)

    def test_uploaded_data_url_is_normalized(self):
        bridge = self.bridge_for({
            "action": "M1",
            "delta_E": 0,
            "delta_U": 0,
            "delta_I": 0,
            "scene_cue": "environment_target",
        })
        encoded = base64.b64encode(b"fake-jpeg").decode("ascii")

        bridge.infer({"image": f"data:image/jpeg;base64,{encoded}"})

        payload = self.requests[0][1]
        self.assertEqual(payload["image"], encoded)
        self.assertTrue(payload["vision_context"]["camera_active"])
        self.assertEqual(payload["vision_context"]["visual_mode"], "simulation_upload")

    def test_command_stop_uses_special_simulator_action(self):
        bridge = self.bridge_for({
            "action": "M4",
            "delta_E": -1,
            "delta_U": 0,
            "delta_I": 0,
            "scene_cue": "command_stop",
        })

        result = bridge.infer({"speech_text": "停下", "intent": "command_stop"})

        self.assertEqual(result["decision"]["action_code"], "COMMAND_STOP")
        self.assertEqual(result["decision"]["M"], "COMMAND_STOP")

    def test_model_error_does_not_write_decision(self):
        bridge = self.bridge_for({"error": "模型推理失败", "detail": "out of memory"})

        with self.assertRaisesRegex(QwenSimBridgeError, "out of memory"):
            bridge.infer({"speech_text": "你好"})

        self.assertFalse(self.state_path.exists())

    def test_empty_request_is_rejected_before_transport(self):
        bridge = self.bridge_for({"action": "M4"})

        with self.assertRaisesRegex(QwenSimBridgeError, "请提供"):
            bridge.infer({})

        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
