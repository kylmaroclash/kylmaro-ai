"""Creator credits and finding MuMu."""
import json
import unittest
from pathlib import Path

import kylmaro_core as C

ROOT = Path(__file__).resolve().parents[1]


class Creators(unittest.TestCase):
    def test_every_shipped_model_has_a_creator(self):
        names = [line.split()[1] for line in (ROOT / "models/SHA256SUMS.txt").read_text("utf-8").splitlines()]
        credits = (ROOT / "CREDITS.md").read_text("utf-8")
        self.assertGreaterEqual(len(names), 7)
        for name in names:
            c = C.model_creator(name)
            self.assertTrue(c["by"] and c["license"] and C.model_note(name), name)
            self.assertTrue(c["url"].startswith("https://") and c["url"] in credits, name)

    def test_kylmaro_model_names_both(self):
        c = C.model_creator("Kylmaro-PlanC-u280.pt")
        self.assertEqual(c["by"], "Superbaaaaber")
        self.assertIn("Kylmaro", c["extra"])

    def test_own_model(self):
        self.assertEqual(C.model_creator("my_model.pt")["by"], "")


class Instances(unittest.TestCase):
    def test_only_running_ones(self):
        one = {"index": "0", "name": "A", "is_android_started": True, "adb_host_ip": "127.0.0.1", "adb_port": 16384}
        off = {"index": "1", "name": "B", "is_android_started": False}
        self.assertEqual(C.parse_instances(json.dumps({"0": one, "1": off})), [("A", "127.0.0.1:16384")])
        self.assertEqual(C.parse_instances(json.dumps(one)), [("A", "127.0.0.1:16384")])


if __name__ == "__main__":
    unittest.main()
