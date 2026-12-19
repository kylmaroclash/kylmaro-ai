"""Play confirmation only by this card, Hero unit landings, tap settings in identity.json."""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kylmaro_bridge as sb
from test_kylmaro_bridge import _sample_raw

FURNACE_SPIRIT = {"nativeObjectId": 300, "owner": 0, "kind": "troop", "cardId": 26000031, "dataGlobalId": 5000010,
                  "x": 5000, "y": 9000, "hp": 90, "maxHp": 90}


def _unit(card_id: int, oid: int = 301, x: int = 5500, y: int = 10500) -> dict:
    return {"nativeObjectId": oid, "owner": 0, "kind": "troop", "cardId": card_id, "dataGlobalId": 5000011,
            "x": x, "y": y, "hp": 500, "maxHp": 500}


class ConfirmTests(unittest.TestCase):
    def _tracker(self, card_id: int, raw_before: dict) -> sb.PendingActionTracker:
        pt = sb.PendingActionTracker(block_duration_s=1.0)
        pre = frozenset(int(o["nativeObjectId"]) for o in raw_before["objects"])
        pt.register(owner=0, hand_slot=0, card_id=card_id, cost=3.0, col=5, row=10, tick=100,
                    pre_elixir=7.0, pre_object_ids=pre, now=0.0)
        return pt

    def test_other_unit_spawning_does_not_confirm_a_missed_tap(self) -> None:
        before = _sample_raw(tick=100, elixir=7.0, hand0_cid=26000001)
        pt = self._tracker(26000001, before)
        after = _sample_raw(tick=104, elixir=7.2, hand0_cid=26000001, extra_objects=[FURNACE_SPIRIT])
        self.assertFalse(pt.is_confirmed(pt.pending[0], after))
        pt.reconcile(after, now=5.0)           # past the timeout: counted as failed, not confirmed
        self.assertEqual((pt.confirmed_count, pt.expired_count), (0, 1))

    def test_own_unit_hand_change_or_elixir_drop_confirm(self) -> None:
        before = _sample_raw(tick=100, elixir=7.0, hand0_cid=26000001)
        pt = self._tracker(26000001, before)
        e = pt.pending[0]
        self.assertTrue(pt.is_confirmed(e, _sample_raw(104, 7.2, 26000001, [_unit(26000001)])))
        self.assertTrue(pt.is_confirmed(e, _sample_raw(104, 7.2, 26000014)))
        self.assertTrue(pt.is_confirmed(e, _sample_raw(104, 4.0, 26000001)))

    def test_hero_unit_confirms_and_lands(self) -> None:
        before = _sample_raw(tick=100, elixir=7.0, hand0_cid=26000042)
        pt = self._tracker(26000042, before)
        hero = _unit(26000042 + sb.HERO_UNIT_OFFSET)
        self.assertEqual(hero["cardId"], 203000042)
        pt.reconcile(_sample_raw(104, 7.2, 26000042, [hero]), now=0.2)
        self.assertEqual(pt.confirmed_count, 1)
        pt.reconcile(_sample_raw(105, 7.2, 26000042, [hero]), now=0.25)   # landing is read on the next frame
        self.assertEqual(len(pt.place_log), 1)
        self.assertEqual(pt.place_log[0]["card"], 26000042)
        self.assertEqual(pt.place_log[0]["dx_tiles"], 0.0)

    def test_non_troop_cards_have_no_hero_id(self) -> None:
        self.assertEqual(sb._card_object_ids(28000000), {28000000})
        self.assertEqual(sb._card_object_ids(26000000), {26000000, 203000000})


class GeometryTests(unittest.TestCase):
    def test_identity_geometry_has_tap_settings(self) -> None:
        import dataclasses
        g = sb.Geometry.from_profile(sb.DEFAULT_GEOMETRY_PROFILES, "900x2000")
        g = dataclasses.replace(g, bottom_margin=70.0, row_shift=-1.0)
        d = g.to_dict()
        self.assertEqual((d["row_shift"], d["bottom_margin"]), (-1.0, 70.0))


class PreselectAbTests(unittest.TestCase):
    def test_pattern_crosses_defense_assist(self) -> None:
        import argparse
        ns = lambda n, mode="ab", on=True: argparse.Namespace(preselect=on, preselect_mode=mode, _match_no=n)  # noqa: E731
        self.assertEqual([sb.presel_on_for_match(ns(n)) for n in range(1, 9)],
                         [True, True, False, False, True, True, False, False])
        mixes = {(n % 2 == 1, sb.presel_on_for_match(ns(n))) for n in range(1, 5)}
        self.assertEqual(len(mixes), 4)                    # every assist/pre-select mix in each 4 matches
        self.assertTrue(sb.presel_on_for_match(ns(3, mode="on")))
        self.assertFalse(sb.presel_on_for_match(ns(1, on=False)))

    def test_parse_args_defaults(self) -> None:
        a = sb.parse_args(["--preselect"])
        # Dec 16: no more on/off experiments by default; both follow the app's switches every match.
        self.assertEqual((a.preselect_mode, a.defend_assist), ("on", "off"))
        self.assertTrue(all(sb.presel_on_for_match(argparse.Namespace(preselect=True, preselect_mode=a.preselect_mode,
                                                                       _match_no=m)) for m in range(1, 9)))
        self.assertEqual(sb.parse_args(["--defend-assist", "off"]).defend_assist, "off")

    def test_app_passes_the_defense_switch(self) -> None:
        src = (Path(sb.__file__).parent / "kylmaro_app.py").read_text(encoding="utf-8")
        self.assertIn('cmd += ["--defend-assist", "on" if c["defend"] else "off"]', src)
        self.assertIn('"defend": False', src)
        html = (Path(sb.__file__).parent / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-sw="defend"', html)
        self.assertNotIn('data-sw="attest"', html)


class OpponentDeckFormTests(unittest.TestCase):
    def test_form_codes_from_card_parameter(self) -> None:
        deck = [{"cardId": 27000010, "cardParameter": 0x21}, {"cardId": 26000042, "cardParameter": 2},
                {"cardId": 26000036, "formCode": 1}, {"cardId": 28000001, "cardParameter": None}]
        self.assertEqual([sb._hand_form_code(c) for c in deck], [1, 2, 1, 0])

    def test_opponent_deck_saved_in_result(self) -> None:
        src = Path(sb.__file__).read_text(encoding="utf-8")
        self.assertIn('"opponent_deck": opponent_deck', src)
        self.assertGreaterEqual(sb.BRIDGE_REV, "2026-12-15c")


class TowerTroopTests(unittest.TestCase):
    def test_tower_troops_found_per_side(self) -> None:
        found: dict = {}
        sb._note_tower_troops({"objects": [{"owner": 0, "cardId": 159000002}, {"owner": 1, "cardId": 159000000},
                                           {"owner": 1, "cardId": 159000004}, {"owner": 0, "cardId": 26000001}]}, found)
        self.assertEqual(found, {0: "dagger-duchess", 1: "tower-princess"})   # first one seen per side is kept


def _packed(cost, slot, form=0, evo_slot=False, hero=False, progress=0):
    """cardParameter exactly as nulls_reader.c card_packed_of builds it."""
    extra = 0x100000 if hero else (0x80000 | ((progress + 1) << 7) if evo_slot else 0)
    return (cost << 28) | ((slot + 1) << 22) | extra | 0x3C00 | form


class DeckSlotFormTests(unittest.TestCase):
    def test_uncharged_evo_slot_is_evo(self):
        entry = {"cardId": 27000010, "cardParameter": _packed(5, 2, form=0, evo_slot=True, progress=0)}
        self.assertEqual(sb._hand_form_code(entry), 0)      # current form: not charged
        self.assertEqual(sb._deck_slot_form(entry), 1)      # deck slot: evolution

    def test_charged_evo_slot_is_evo(self):
        entry = {"cardId": 27000010, "cardParameter": _packed(5, 2, form=1, evo_slot=True, progress=2)}
        self.assertEqual(sb._deck_slot_form(entry), 1)

    def test_hero_and_normal(self):
        self.assertEqual(sb._deck_slot_form({"cardParameter": _packed(4, 1, form=2, hero=True)}), 2)
        self.assertEqual(sb._deck_slot_form({"cardParameter": _packed(3, 5)}), 0)

    def test_missing_parameter_falls_back(self):
        self.assertEqual(sb._deck_slot_form({"cardParameter": None}), 0)
        self.assertEqual(sb._deck_slot_form({"formCode": 1}), 1)


class LiveTowerLabelTests(unittest.TestCase):
    def test_matches_training_environment_for_every_troop_and_tower(self):
        from native_runner.battle_env import BattleEnvV1
        for troop in (159000000, 159000001, 159000002, 159000004):
            for kind in ("king", "princess_left", "princess_right"):
                self.assertEqual(sb._live_tower_troop_id(troop, kind), BattleEnvV1._tower_troop_id(troop, kind),
                                 (troop, kind))

    def test_royal_chef_on_king(self):
        self.assertEqual(sb._live_tower_troop_id(159000004, "king"), 159000004)
        self.assertEqual(sb._live_tower_troop_id(159000004, "princess_left"), 159000000)


if __name__ == "__main__":
    unittest.main()
