import json
import unittest

import numpy as np

from json_compat import dumps, to_json_native


class JsonCompatibilityTests(unittest.TestCase):
    def test_nested_numpy_scalars_are_serializable(self):
        state = {
            "vision": {
                "detected": np.bool_(True),
                "score": np.float32(0.75),
                "count": np.int64(2),
            },
            "flags": [np.bool_(False), np.bool_(True)],
        }
        encoded = dumps(state, ensure_ascii=False)
        decoded = json.loads(encoded)
        self.assertIs(decoded["vision"]["detected"], True)
        self.assertEqual(decoded["vision"]["count"], 2)
        self.assertEqual(decoded["flags"], [False, True])

    def test_numpy_arrays_become_lists(self):
        converted = to_json_native({"values": np.array([1, 2, 3])})
        self.assertEqual(converted, {"values": [1, 2, 3]})


if __name__ == "__main__":
    unittest.main()
