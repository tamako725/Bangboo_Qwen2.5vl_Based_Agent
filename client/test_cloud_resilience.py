import unittest

from cloud_resilience import CloudResilienceState


class CloudResilienceStateTests(unittest.TestCase):
    def test_failure_waits_exactly_two_minutes_by_default(self):
        state = CloudResilienceState()
        state.failed(10.0, "offline")
        self.assertFalse(state.should_probe(129.9))
        self.assertTrue(state.should_probe(130.0))

    def test_success_resets_failure_state(self):
        state = CloudResilienceState()
        state.failed(10.0, "timeout")
        state.connected(130.0)
        self.assertEqual(state.mode, "enhanced")
        self.assertEqual(state.consecutive_failures, 0)
        self.assertEqual(state.last_error, "")


if __name__ == "__main__":
    unittest.main()
