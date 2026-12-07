import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "data_collection"))

from capture_config import load_capture_flags, parse_flag  # noqa: E402


class CaptureFlagTests(unittest.TestCase):
    def test_defaults_enable_both_modalities(self):
        self.assertEqual(load_capture_flags({}), (True, True))

    def test_false_values(self):
        for value in ("0", "false", "False", "off", "no"):
            with self.subTest(value=value):
                self.assertFalse(parse_flag(value))

    def test_true_values(self):
        for value in ("1", "true", "True", "on", "yes"):
            with self.subTest(value=value):
                self.assertTrue(parse_flag(value))

    def test_environment_flags_are_independent(self):
        self.assertEqual(
            load_capture_flags({
                "ZW_RECORD_COLOR": "0",
                "ZW_RECORD_DEPTH": "1",
            }),
            (False, True),
        )


if __name__ == "__main__":
    unittest.main()
