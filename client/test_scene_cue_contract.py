import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SCENES = {
    "user_speaking_positive", "user_speaking_normal", "user_speaking_negative",
    "user_gesture_positive", "user_gesture_normal", "user_gesture_negative",
    "command_stop", "user_exist", "unclear_scene",
}
SPEECH_INTENTS = {
    "none", "praise", "touch_affection", "greeting", "greeting_with_name",
    "question", "emotional_disclosure", "goodbye", "teasing", "verbal_abuse",
}
GESTURE_TYPES = {
    "none", "open_palm", "thumbs_up", "victory", "love_you",
    "thumbs_down", "other",
}


class SceneCueContractTests(unittest.TestCase):
    def setUp(self):
        self.prompt = (ROOT / "server" / "bomb_action_system_prompt.txt").read_text(
            encoding="utf-8"
        )
        self.schema = json.loads(
            (ROOT / "server" / "bomb_action_output_schema.json").read_text(
                encoding="utf-8"
            )
        )

    def test_model_output_is_perception_only(self):
        self.assertEqual(
            set(self.schema["required"]),
            {"scene_cue", "action_class", "speech_intent", "gesture_type"},
        )
        self.assertEqual(set(self.schema["properties"]["scene_cue"]["enum"]), SCENES)
        self.assertEqual(
            set(self.schema["properties"]["speech_intent"]["enum"]), SPEECH_INTENTS
        )
        self.assertEqual(
            set(self.schema["properties"]["gesture_type"]["enum"]), GESTURE_TYPES
        )
        for delta in ("delta_E", "delta_U", "delta_I"):
            self.assertNotIn(delta, self.schema["properties"])
        self.assertIn("你不判断、不输出、不计算E/U/I变化", self.prompt)
        self.assertIn('"gesture_type":"..."', self.prompt)

    def test_speech_subtypes_match_current_contract(self):
        required = (
            "scene_cue=user_speaking_positive时必须二选一",
            "- praise：", "- touch_affection：",
            "scene_cue=user_speaking_normal时必须五选一",
            "- greeting：", "- greeting_with_name：", "- question：",
            "- emotional_disclosure：", "- goodbye：",
            "scene_cue=user_speaking_negative时必须二选一",
            "- teasing：", "- verbal_abuse：",
        )
        for text in required:
            with self.subTest(text=text):
                self.assertIn(text, self.prompt)

    def test_non_speech_uses_none_and_open_palm_is_positive(self):
        self.assertIn("非user_speaking_*场景固定输出none", self.prompt)
        self.assertIn("scene_cue=user_gesture_positive时必须四选一", self.prompt)
        for gesture_type in ("open_palm", "thumbs_up", "victory", "love_you"):
            self.assertIn(f"- {gesture_type}：", self.prompt)
        self.assertIn("- thumbs_down：", self.prompt)
        self.assertIn("- other：", self.prompt)
        self.assertIn("不要求看到左右摆动", self.prompt)

    def test_primary_user_and_eye_contact_gates_remain(self):
        self.assertIn("只有B线确认primary_user_detected=true时才会调用你", self.prompt)
        self.assertIn("录音期间至少发生过一次主用户对视", self.prompt)

    def test_previous_output_is_passed_for_temporal_stability(self):
        pipeline = (ROOT / "server" / "bomb_action_pipeline_vllm.py").read_text(
            encoding="utf-8"
        )
        server = (ROOT / "server" / "bomb_server.py").read_text(encoding="utf-8")
        self.assertIn("previous_model_output", self.prompt)
        self.assertIn('"previous_model_output": previous_model_output or None', pipeline)
        self.assertIn("previous_model_output = None", server)
        self.assertIn("previous_model_output=previous_model_output", server)
        self.assertIn('"speech_intent": speech_intent', server)
        self.assertIn('"gesture_type": gesture_type', server)

    def test_removed_legacy_scene_names_are_not_offered(self):
        for cue in (
            "no_user", "user_present_no_interaction", "environment_target",
            "user_appearing", "user_approaching", "gentle_touch", "abrupt_touch",
            "safety_risk", "user_speaking", "user_gesture_to_robot",
        ):
            self.assertIsNone(re.search(rf"scene_cue\s*=\s*{cue}\b", self.prompt))
            self.assertNotIn(f"- {cue}：", self.prompt)


if __name__ == "__main__":
    unittest.main()
