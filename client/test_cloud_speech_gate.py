import unittest

from cloud_speech_gate import EyeContactDuringSpeechGate


class EyeContactDuringSpeechGateTests(unittest.TestCase):
    def test_no_eye_contact_rejects_completed_utterance(self):
        gate = EyeContactDuringSpeechGate()
        self.assertIsNone(gate.observe_speech(True, True, False))
        gate.observe_vision(True, False)
        self.assertFalse(gate.observe_speech(False, True, False))

    def test_one_eye_contact_frame_accepts_completed_utterance(self):
        gate = EyeContactDuringSpeechGate()
        gate.observe_speech(True, True, False)
        gate.observe_vision(True, True)
        gate.observe_vision(True, False)
        self.assertTrue(gate.observe_speech(False, True, False))

    def test_eye_contact_before_speech_does_not_count(self):
        gate = EyeContactDuringSpeechGate()
        gate.observe_vision(True, True)
        gate.observe_speech(True, True, False)
        self.assertFalse(gate.observe_speech(False, True, False))

    def test_eye_contact_without_primary_user_does_not_count(self):
        gate = EyeContactDuringSpeechGate()
        gate.observe_speech(True, False, True)
        gate.observe_vision(False, True)
        self.assertFalse(gate.observe_speech(False, False, True))

    def test_each_utterance_resets_the_latch(self):
        gate = EyeContactDuringSpeechGate()
        gate.observe_speech(True, True, True)
        self.assertTrue(gate.observe_speech(False))
        gate.observe_speech(True, True, False)
        self.assertFalse(gate.observe_speech(False))


if __name__ == "__main__":
    unittest.main()
