"""Placement fixes: sub-tile offset, cards stay 'on the way' until they land, landing measurement."""
import dataclasses
import unittest

import kylmaro_bridge as B


def _geo():
    g = B.Geometry.from_profile(B.DEFAULT_GEOMETRY_PROFILES, "900x2000")
    return dataclasses.replace(g, bottom_margin=70.0, tap_top=None, tap_bottom=None)


class OffsetTests(unittest.TestCase):
    def test_no_offset_is_tile_centre(self):
        g = _geo()
        self.assertEqual(g.arena_point(8, 20, 1), g.arena_point(8, 20, 1, None))
        self.assertEqual(g.arena_point(8, 20, 1), g.arena_point(8, 20, 1, (0.0, 0.0)))

    def test_offset_moves_half_a_tile_and_flips_for_side_0(self):
        g = _geo()
        x0, y0 = g.arena_point(8, 20, 1)
        x1, y1 = g.arena_point(8, 20, 1, (0.5, 0.5))
        self.assertGreater(x1, x0); self.assertGreater(y1, y0)
        a0, b0 = g.arena_point(9, 11, 0)
        a1, b1 = g.arena_point(9, 11, 0, (0.5, 0.5))
        self.assertLess(a1, a0); self.assertLess(b1, b0)      # board seen rotated 180 degrees
        tile_w = (g.tap_right - g.tap_left) / 18.0
        self.assertAlmostEqual(x1 - x0, tile_w / 2, delta=1)

    def test_outer_columns_use_measured_edges(self):
        g = _geo()
        self.assertLess(g.arena_point(0, 20, 1)[0], 45)        # 16..884 px edges, not 40..860
        self.assertGreater(g.arena_point(17, 20, 1)[0], 855)


class LandingTests(unittest.TestCase):
    def setUp(self):
        self._owner_of = B._owner_of
        B._owner_of = lambda raw, owner: raw["players"][0]

    def tearDown(self):
        B._owner_of = self._owner_of

    def _confirm(self):
        t = B.PendingActionTracker(block_duration_s=1.0)
        t.register(owner=1, hand_slot=0, card_id=26000005, cost=4, col=8, row=20, tick=100,
                   pre_elixir=8, pre_object_ids=frozenset({1}), now=0.0)
        t.reconcile({"tick": 104, "players": [{"owner": 1, "elixir": 4.1, "hand": []}], "objects": []}, now=0.2)
        return t

    def test_confirmed_card_stays_on_the_way_without_reserving_elixir(self):
        t = self._confirm()
        self.assertEqual(len(t.pending), 0)
        self.assertEqual(len(t.landing), 1)
        self.assertEqual(t.reserved_elixir, 0)
        self.assertTrue(t.decision_ready)
        c = t.to_contracts()
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0].expected_execution_tick, 100 + B.COMMAND_DELAY_TICKS)

    def test_landing_is_measured(self):
        t = self._confirm()
        unit = {"owner": 1, "cardId": 26000005, "nativeObjectId": 9, "x": 8500, "y": 20500}
        t.reconcile({"tick": 121, "players": [{"owner": 1, "elixir": 4.5, "hand": []}], "objects": [unit]}, now=1.0)
        self.assertEqual(t.landing, [])
        self.assertEqual(t.place_log[0]["dx_tiles"], 0.0)
        self.assertEqual(t.place_log[0]["dy_tiles"], 0.0)
        self.assertEqual(t.place_log[0]["late_ticks"], 1)

    def test_unseen_card_expires(self):
        t = self._confirm()
        t.reconcile({"tick": 100 + B.COMMAND_DELAY_TICKS + t.LAND_GRACE_TICKS + 1,
                     "players": [{"owner": 1, "elixir": 5, "hand": []}], "objects": []}, now=2.0)
        self.assertEqual(t.landing, [])
        self.assertEqual(t.place_log, [])



class TestNullsRowShift(unittest.TestCase):
    def test_row_shift_moves_taps_one_row_up_and_keeps_back_row_limit(self):
        import dataclasses
        g0 = B.Geometry.from_profile(B.DEFAULT_GEOMETRY_PROFILES, "900x2000")
        g0 = dataclasses.replace(g0, tap_top=None, tap_bottom=None, bottom_margin=70.0)
        g = dataclasses.replace(g0, row_shift=-1.0)
        rh = (g.arena_bottom - g.arena_top) / 32.0
        _, y0 = g0.arena_point(5, 20, 1)
        _, y1 = g.arena_point(5, 20, 1)
        self.assertAlmostEqual(y0 - y1, rh, delta=1.0)          # one row higher on screen
        _, yb = g.arena_point(5, 31, 1)                         # own back row: still capped by the margin
        self.assertLessEqual(yb, g.arena_bottom - 70.0 + 0.5)
        _, ys = g.arena_point(12, 0, 0)                         # side 0 sees it rotated: same screen row
        self.assertEqual(yb, ys)

if __name__ == "__main__":
    unittest.main()
