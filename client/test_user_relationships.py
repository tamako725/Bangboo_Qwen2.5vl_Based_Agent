import os
import tempfile
import unittest

import numpy as np

import user_library
from user_relationships import UserRelationshipManager


class UserRelationshipManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.library = user_library.UserLibrary(
            enabled=True,
            index_path=os.path.join(self.temp.name, "index.json"),
            photos_dir=os.path.join(self.temp.name, "photos"),
        )
        self.embedding = np.arange(1, 9, dtype=float).tolist()
        self.user_id = self.library.enroll(self.embedding, None, now=1.0)
        self.manager = UserRelationshipManager(self.library)
        self.vision = {
            "primary_user_detected": True,
            "primary_user_identity_version": 1,
            "primary_user_face_area_ratio": 0.03,
            "_face_embedding": self.embedding,
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_match_event_scoring_and_familiarity(self):
        self.manager.observe(self.vision, now=10.0)
        self.assertEqual(self.manager.recognized_user_id, self.user_id)
        self.manager.after_decision(
            {"M": "M1", "fired_stimuli": ["gesture:thumbs_up"]},
            self.vision,
            now=10.0,
        )
        self.manager.after_decision(
            {"M": "M1", "fired_stimuli": []}, self.vision, now=12.0
        )
        record = self.library.users[self.user_id]
        self.assertGreater(record["friendliness_score"], user_library.FRIENDLINESS_BASELINE)
        self.assertEqual(record["cumulative_interaction_seconds"], 2.0)

    def test_identity_is_locked_until_tracker_version_changes(self):
        self.manager.observe(self.vision, now=10.0)
        far_embedding = (-np.arange(1, 9, dtype=float)).tolist()
        self.manager.observe({**self.vision, "_face_embedding": far_embedding}, now=11.0)
        self.assertEqual(self.manager.recognized_user_id, self.user_id)
        self.manager.observe(
            {**self.vision, "primary_user_identity_version": 2,
             "_face_embedding": far_embedding},
            now=12.0,
        )
        self.assertIsNone(self.manager.recognized_user_id)

    def test_qwen_praise_reuses_exact_offline_friendliness_event(self):
        self.manager.observe(self.vision, now=10.0)
        result = {
            "scene_cue": "user_speaking_positive",
            "speech_intent": "praise",
        }
        self.assertTrue(self.manager.apply_qwen_result(
            result, eligible=True, audio_state={"text": "你真棒，邦布"},
            stimulus_keys=["intent:praise"],
        ))
        record = self.library.users[self.user_id]
        self.assertAlmostEqual(record["friendliness_score"], 3.175)
        self.assertAlmostEqual(
            record["friendliness_categories"]["intent:praise"], 0.175
        )

        # A visual-only cloud poll cannot replay the previous ASR sentence.
        self.assertFalse(self.manager.apply_qwen_result(
            result, eligible=False, audio_state=None, stimulus_keys=[]
        ))
        self.assertAlmostEqual(record["friendliness_score"], 3.175)

    def test_qwen_gesture_is_edge_triggered_and_rearms_after_user_exist(self):
        self.manager.observe(self.vision, now=10.0)
        gesture = {
            "scene_cue": "user_gesture_negative",
            "speech_intent": "none",
            "gesture_type": "thumbs_down",
        }
        self.assertTrue(self.manager.apply_qwen_result(
            gesture, eligible=True, stimulus_keys=["gesture:thumbs_down"]
        ))
        first = self.library.users[self.user_id]["friendliness_score"]
        self.assertAlmostEqual(first, 2.65)
        self.assertFalse(self.manager.apply_qwen_result(
            gesture, eligible=False, stimulus_keys=[]
        ))
        self.assertAlmostEqual(self.library.users[self.user_id]["friendliness_score"], first)

        self.assertFalse(self.manager.apply_qwen_result(
            {"scene_cue": "user_exist", "delta_E": 0, "delta_U": 0, "delta_I": 0},
            eligible=False, stimulus_keys=[],
        ))
        self.assertTrue(self.manager.apply_qwen_result(
            gesture, eligible=True, stimulus_keys=["gesture:thumbs_down"]
        ))
        self.assertLess(self.library.users[self.user_id]["friendliness_score"], first)

    def test_neutral_qwen_scenes_do_not_change_friendliness(self):
        self.manager.observe(self.vision, now=10.0)
        for scene in (
            "user_speaking_normal", "user_gesture_normal", "user_exist",
            "unclear_scene", "command_stop",
        ):
            self.assertFalse(self.manager.apply_qwen_result(
                {"scene_cue": scene, "speech_intent": "none"},
                eligible=True,
                audio_state={"text": "测试"},
                stimulus_keys=[],
            ))
        self.assertEqual(
            self.library.users[self.user_id]["friendliness_score"],
            user_library.FRIENDLINESS_BASELINE,
        )

    def test_summary_exposes_shared_presence_time_and_relationship_event(self):
        self.manager.observe(self.vision, now=10.0)
        self.manager.after_decision({"M": "M1", "fired_stimuli": []}, self.vision, now=10.0)
        self.manager.after_decision({"M": "M1", "fired_stimuli": []}, self.vision, now=15.0)
        summary = self.manager.summary()
        self.assertEqual(summary["cumulative_interaction_seconds"], 5.0)
        self.assertEqual(summary["familiarity_coefficient"], 1.0)


if __name__ == "__main__":
    unittest.main()
