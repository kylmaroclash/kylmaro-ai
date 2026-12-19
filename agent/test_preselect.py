"""Pre-select (--preselect): which taps reach the game. Uses a fake Touch: no emulator, no ADB."""
import time
import unittest

import kylmaro_bridge as B


class FakeGeometry:
    width, height = 900, 2000

    def card_point(self, i):
        return (300 + 150 * i, 1800)

    def arena_point(self, col, row, owner):
        return (100 + col * 40, 300 + row * 30)


def make_touch():
    t = B.Touch.__new__(B.Touch)
    t.geometry, t.dry_run, t.pause_ms = FakeGeometry(), False, 120
    t.log, t.last_play = [], 0.0
    t.selected_slot = t.selected_card = None
    t.last_select, t.play_label = 0.0, None
    t._fast = None
    t.taps, t.places = [], []
    t.tap = lambda x, y: t.taps.append((x, y))
    t._adb_shell = lambda *a: t.places.append(a)
    return t


def raw(hand):
    return {"players": [{"owner": 0, "hand": [{"handIndex": i, "cardId": c} for i, c in enumerate(hand)]}]}


def viz(*probs):
    return {"slots": [{"slot": i, "prob": p} for i, p in enumerate(probs)]}


class Tracker:
    expired_count = 0


class PreselectTests(unittest.TestCase):
    def setUp(self):
        self.t = make_touch()
        self.st = {"cand": None, "since": 0.0, "expired": 0}
        self.tr = Tracker()
        self.hand = raw([11, 22, 33, 44])

    def step(self, probs, played=False, hand=None):
        self.t.last_play = 0.0            # far in the past: not right after a play
        B._preselect_step(self.t, self.tr, self.st, viz(*probs), hand or self.hand, 0, 0.33, played)

    def test_selects_top_card_above_threshold(self):
        self.step((0.02, 0.68, 0.07, 0.23))
        self.assertEqual(self.t.selected_slot, 1)
        self.assertEqual(self.t.taps, [(450, 1800)])

    def test_nothing_at_or_below_33(self):
        self.step((0.30, 0.33, 0.20, 0.17))
        self.assertIsNone(self.t.selected_slot)
        self.assertEqual(self.t.taps, [])

    def test_never_taps_selected_card_again(self):
        self.step((0.1, 0.7, 0.1, 0.1))
        self.step((0.1, 0.8, 0.05, 0.05))
        self.assertEqual(len(self.t.taps), 1)   # a second tap would deselect it

    def test_close_cards_do_not_flip(self):
        self.step((0.45, 0.40, 0.1, 0.05))
        self.step((0.40, 0.46, 0.1, 0.04))       # lead of 6 points < 10: keep slot 0
        self.assertEqual(self.t.selected_slot, 0)

    def test_switch_needs_lead_held(self):
        self.step((0.6, 0.2, 0.1, 0.1))
        self.step((0.1, 0.7, 0.1, 0.1))           # new leader seen: wait
        self.assertEqual(self.t.selected_slot, 0)
        self.st["since"] -= 0.5                    # lead held 0.5 s
        self.t.last_select -= 0.5
        self.step((0.1, 0.7, 0.1, 0.1))
        self.assertEqual(self.t.selected_slot, 1)

    def test_cycled_card_clears_selection(self):
        self.step((0.1, 0.7, 0.1, 0.1))
        self.step((0.3, 0.3, 0.2, 0.2), hand=raw([11, 99, 33, 44]))
        self.assertIsNone(self.t.selected_slot)

    def test_failed_play_clears_selection(self):
        self.step((0.1, 0.7, 0.1, 0.1))
        self.tr.expired_count = 1
        self.step((0.3, 0.3, 0.2, 0.2))
        self.assertIsNone(self.t.selected_slot)

    def test_no_tap_on_a_step_that_played(self):
        self.step((0.1, 0.7, 0.1, 0.1), played=True)
        self.assertEqual(self.t.taps, [])

    def test_no_tap_right_after_a_play(self):
        self.t.last_play = time.monotonic()
        B._preselect_step(self.t, self.tr, self.st, viz(0.1, 0.7, 0.1, 0.1), self.hand, 0, 0.33, False)
        self.assertEqual(self.t.taps, [])


class PlayPathTests(unittest.TestCase):
    def test_selection_does_not_hold_back_the_play(self):
        t = make_touch()
        t.select(1, 22)
        self.assertEqual(t.last_play, 0.0)        # a selection is not a play: no 250 ms play gap
        t0 = time.monotonic()
        t.play(0, 1, 5, 10, use_swipe=False)
        self.assertLess(time.monotonic() - t0, 0.08)

    def test_preselected_card_gets_tile_tap_only(self):
        t = make_touch()
        t.selected_slot = 2
        rec = t.play(0, 2, 5, 10, use_swipe=False)
        self.assertEqual(rec["mode"], "tile_tap")
        self.assertEqual(t.taps, [(300, 600)])    # the tile, not the card
        self.assertIsNone(t.selected_slot)

    def test_other_card_selected_uses_card_then_tile(self):
        t = make_touch()
        t.selected_slot = 1
        rec = t.play(0, 2, 5, 10, use_swipe=False)
        self.assertEqual(rec["mode"], "tap")      # card tap (switches selection) then tile
        self.assertEqual(t.taps, [])
        self.assertIn("input tap 600 1800", t.places[0][0])
        self.assertIsNone(t.selected_slot)


if __name__ == "__main__":
    unittest.main()
