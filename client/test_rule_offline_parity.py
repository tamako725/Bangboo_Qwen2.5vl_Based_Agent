import os
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
REFERENCE = Path("/Users/lzx/projects/Bangboo_Rule_Based_Agent")
COPIED_FILES = (
    "bombu_live_demo.py",
    "decision_engine.py",
    "line_b_dev.py",
    "line_c_dev.py",
    "line_d_dev.py",
    "audio_process_worker.py",
    "imu_touch_process_worker.py",
    "user_library.py",
    "manage_user_library.py",
)


class RuleOfflineParityTests(unittest.TestCase):
    @unittest.skipUnless(REFERENCE.is_dir(), "local Rule-Based reference is unavailable")
    def test_offline_runtime_files_are_byte_identical_to_reference(self):
        for filename in COPIED_FILES:
            with self.subTest(filename=filename):
                self.assertEqual(
                    (HERE / "rule_offline" / filename).read_bytes(),
                    (REFERENCE / filename).read_bytes(),
                )

    def test_cloud_first_is_the_default_mode(self):
        old = os.environ.pop("BOMB_CLOUD_ENABLED", None)
        try:
            import bombu_live_demo

            self.assertTrue(bombu_live_demo._cloud_enabled())
        finally:
            if old is not None:
                os.environ["BOMB_CLOUD_ENABLED"] = old


if __name__ == "__main__":
    unittest.main()
