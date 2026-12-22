"""合成样例，只验证离线判断。数值不代表真实价格。"""
import json
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/skills/xiaofeng-game-prop-production/scripts"
sys.path.insert(0, str(SCRIPTS))
from studio_plan import review, unique_pairs


class PlanTest(unittest.TestCase):
    base = dict(part="月牙", protect=["柜体","书本"], model="offline-sample",
                estimate=6, cap=8, views={"front":"A","right":"B"}, confirmed_views=["right","front"])

    def test_no_execution_state(self):
        result = review(self.base)
        self.assertEqual(result["status"], "await_user_confirmation")
        self.assertFalse(result["texture"])
        self.assertEqual(result["tool"], "tripo_multiview_to_model")
        self.assertEqual(review(dict(self.base, estimate=0))["status"], "await_user_confirmation")

    def test_single(self):
        plan = dict(self.base, views={"single":"A"}, confirmed_views=["single"])
        self.assertEqual(review(plan)["tool"], "tripo_image_to_model")

    def test_protect_and_scope(self):
        for change in (dict(part="柜体"), dict(approved=True), dict(channel="cli"), dict(texture=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                review(dict(self.base, **change))
        original = review(self.base)["scope_sha256"]
        self.assertEqual(review(dict(self.base, confirmed_views=["front","right"]))["scope_sha256"], original)
        for change in (dict(views={"front":"B","right":"A"}), dict(cap=9), dict(model="other")):
            self.assertNotEqual(review(dict(self.base, **change))["scope_sha256"], original)

    def test_views(self):
        for change in (dict(views={"left":"A","right":"B"}, confirmed_views=["left","right"]),
                       dict(views={"front":"A","right":"A"}), dict(confirmed_views=["front","left"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                review(dict(self.base, **change))
        with self.assertRaises(ValueError):
            json.loads('{"left":"A","left":"B"}', object_pairs_hook=unique_pairs)

    def test_unknown_and_over_budget(self):
        for price in (None, -1, True):
            self.assertEqual(review(dict(self.base, estimate=price))["status"], "verify_quote")
        self.assertEqual(review(dict(self.base, estimate=9))["status"], "over_cap")

    def test_recover_only(self):
        for previous in (dict(task_id="example"),
                         dict(pending_key="example", creation_tool="tripo_image_to_model")):
            result = review(dict(self.base, **previous))
            self.assertEqual(result["status"], "lookup_only")
            self.assertNotIn("tool",result)

    def test_disconnect_without_original_identifiers(self):
        for partial in (dict(submission_unknown=True), dict(pending_key="key"),
                        dict(creation_tool="tripo_image_to_model"), dict(task_id="")):
            self.assertEqual(review(dict(self.base, **partial))["status"], "pause_unresolved")

    def test_old_entry_disabled(self):
        result = subprocess.run([sys.executable, "-IB", str(SCRIPTS / "tripo_api_adapter.py"),
                                 "--execute", "--mode", "text-to-model", "--prompt", "sample"],
                                capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
