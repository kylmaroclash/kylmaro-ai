"""Tests for session_rules: rating tracking, stop rules, end-screen number picking, failure counting."""
import io
import sys
import unittest

import session_rules as SR


def _cfg(**kw):
    base = {"ladder": "trophies", "drop_from": "peak", "floor_on": False}
    base.update(kw)
    return SR.RuleConfig.from_cfg(base)


class TrackerTests(unittest.TestCase):
    def test_net_peak_drawdown(self):
        t = SR.RatingTracker()
        for d in (30, 30, 30, -30, -30):
            t.add(d)
        self.assertEqual((t.net, t.peak, t.drawdown), (30, 90, 60))
        self.assertEqual(t.last_loss, 30)

    def test_steps_from_result(self):
        self.assertEqual([SR.step_delta(w) for w in (True, False, None)], [1, -1, 0])


class RuleTests(unittest.TestCase):
    def test_up_rule(self):
        t = SR.RatingTracker(); t.add(60)
        self.assertIsNone(SR.rating_stop_reason(_cfg(tr_up=61), t))
        self.assertIn("up +60", SR.rating_stop_reason(_cfg(tr_up=60), t))

    def test_drop_from_peak_vs_start(self):
        t = SR.RatingTracker()
        for d in (30, 30, 30, -30, -30):      # +90 peak, net +30: still up overall
            t.add(d)
        self.assertIn("from the session peak", SR.rating_stop_reason(_cfg(tr_down=60), t))
        self.assertIsNone(SR.rating_stop_reason(_cfg(tr_down=60, drop_from="start"), t))

    def test_per_ladder_keys(self):
        t = SR.RatingTracker(); t.add(-3)
        self.assertIsNone(SR.rating_stop_reason(_cfg(ladder="steps", tr_down=3), t))
        self.assertIn("steps dropped 3", SR.rating_stop_reason(_cfg(ladder="steps", st_down=3), t))

    def test_floor_and_target(self):
        t = SR.RatingTracker()
        self.assertIn("floor protection", SR.rating_stop_reason(_cfg(floor_on=True, tr_cur=5025, tr_floor=5000), t))
        self.assertIsNone(SR.rating_stop_reason(_cfg(floor_on=True, tr_cur=5031, tr_floor=5000), t))
        t.add(-40)                              # a bigger loss raises the risk estimate
        self.assertIn("~40", SR.rating_stop_reason(_cfg(floor_on=True, tr_cur=5035, tr_floor=5000), t))
        self.assertIn("new arena", SR.rating_stop_reason(_cfg(floor_on=True, tr_cur=5500, tr_target=5500), SR.RatingTracker()))
        self.assertIsNone(SR.rating_stop_reason(_cfg(floor_on=False, tr_cur=5500, tr_target=5500), SR.RatingTracker()))

    def test_needs_reading(self):
        self.assertFalse(_cfg().needs_reading)
        self.assertTrue(_cfg(tr_down=50).needs_reading)
        self.assertFalse(_cfg(ladder="steps", st_down=2).needs_reading)
        self.assertTrue(_cfg(ladder="medals", floor_on=True, md_floor=1000).needs_reading)


class PickDeltaTests(unittest.TestCase):
    H = 2000

    def w(self, t, y):
        return {"t": t, "x": 400, "y": y, "w": 60, "h": 40}

    def test_own_half_and_sign(self):
        words = [self.w("+31", 300), self.w("-29", 1300)]
        self.assertEqual(SR.pick_delta(words, self.H, False), -29)
        self.assertIsNone(SR.pick_delta(words, self.H, True))       # +31 is the opponent's half
        self.assertIsNone(SR.pick_delta(words, self.H, None))       # draw / unknown: never guess

    def test_split_sign_and_unicode_minus(self):
        self.assertEqual(SR.pick_delta([self.w("+", 1300), {**self.w("30", 1302), "x": 430}], self.H, True), 30)
        self.assertEqual(SR.pick_delta([self.w("−28", 1300)], self.H, False), -28)

    def test_ambiguous_is_none(self):
        self.assertIsNone(SR.pick_delta([self.w("+30", 1200), self.w("+12", 1500)], self.H, True))
        self.assertIsNone(SR.pick_delta([self.w("+450", 1200)], self.H, True))


class FailureTests(unittest.TestCase):
    def test_limit_and_reset(self):
        f = SR.FailureCounter(limit=2)
        self.assertFalse(f.add("a")); self.assertTrue(f.add("b"))
        f.reset(); self.assertFalse(f.add("c"))
        self.assertFalse(SR.FailureCounter(limit=0).add("x"))

    def test_connection_words(self):
        self.assertTrue(SR.is_connection_error("probe inactive (battle manager lost): stopping"))
        self.assertTrue(SR.is_connection_error("probe started refusing commands: stopping"))
        self.assertFalse(SR.is_connection_error("side 1 missing from observation"))


@unittest.skipUnless(sys.platform == "win32", "Windows OCR")
class OcrTests(unittest.TestCase):
    def test_reads_outlined_number(self):
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new("RGB", (900, 2000), (40, 60, 140))
        d = ImageDraw.Draw(im)
        f = ImageFont.truetype("arialbd.ttf", 64)
        d.text((300, 300), "+31", font=f, fill="white")
        d.text((380, 1300), "-29", font=f, fill="white", stroke_width=4, stroke_fill="black")
        buf = io.BytesIO(); im.save(buf, "PNG")
        self.assertEqual(SR.read_result_delta(buf.getvalue(), False)[0], -29)


if __name__ == "__main__":
    unittest.main()
