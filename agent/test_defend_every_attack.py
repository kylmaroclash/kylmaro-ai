"""Defend every attack: reacts earlier and to slow damage, ignores defenders that cannot fight, stays separate."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kylmaro_bridge as sb
from defend_every_attack import EveryAttackDefense, building_only_cards
from defense_assist import DefenseAssist
from test_defense_assist import GIANT, frame

KNIGHT = dict(GIANT, cardId=26000000, dataGlobalId=34000000, hp=1500, maxHp=1500)
MY_RAM = {"nativeObjectId": 400, "owner": 0, "kind": "troop", "cardId": 26000036, "dataGlobalId": 34000036,
          "x": 14500, "y": 9000, "hp": 3000, "maxHp": 3000, "shield": 0}       # Battle Ram: hits buildings only
MY_KNIGHT = dict(MY_RAM, cardId=26000000, dataGlobalId=34000000)


class TestDefendEveryAttack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from native_runner.training.v4.factory import production_semantic_bundle
        cls.bundle = production_semantic_bundle()

    def obs(self, raw):
        return sb.build_observation(raw, 0, self.bundle, sb.RULESET_ID, pending_tracker=sb.PendingActionTracker(),
                                    event_tracker=sb.EventTracker(), opponent_tracker=sb.OpponentDeckTracker(1))

    def fired(self, da, ticks, **kw):
        return [(t, a) for t in ticks if (a := da.check(self.obs(frame(t, **kw)))) is not None]

    def test_reacts_before_the_tower_loses_hp(self):
        # A Knight at the tower, tower HP not dropping yet: the normal assist waits, this one answers after 0.5 s.
        self.assertFalse(self.fired(DefenseAssist(owner=0), range(100, 130, 5), attacker=KNIGHT, right_hp=2500))
        got = self.fired(EveryAttackDefense(owner=0), range(100, 130, 5), attacker=KNIGHT, right_hp=2500)
        self.assertTrue(got)
        self.assertEqual(got[0][0], 110)                  # first seen at 100 + REACT_TICKS
        self.assertEqual(got[0][1].tower, "right")
        self.assertIn("every-attack defense", got[0][1].describe())

    def test_slow_damage_counts(self):
        # 6 HP a tick (120 HP/s) never reaches the normal assist's 150 HP/s, but 300+ HP in 3 s is an attack.
        slow = lambda t: 2500 - max(0, t - 100) * 6       # noqa: E731
        normal = [a for t in range(100, 200, 5)
                  if (a := DefenseAssist(owner=0).check(self.obs(frame(t, attacker=KNIGHT, right_hp=slow(t)))))]
        self.assertFalse(normal)
        da = EveryAttackDefense(owner=0)
        self.assertTrue([t for t in range(100, 200, 5)
                         if da.check(self.obs(frame(t, attacker=KNIGHT, right_hp=slow(t))))])

    def test_building_only_troops_are_not_defenders(self):
        self.assertIn(26000036, building_only_cards())    # Battle Ram, from the game data
        self.assertNotIn(26000000, building_only_cards())  # Knight
        got = self.fired(EveryAttackDefense(owner=0), range(100, 130, 5), attacker=KNIGHT, right_hp=2500,
                         extra=[MY_RAM])
        self.assertTrue(got, "a Battle Ram next to the Knight does not defend")
        da = EveryAttackDefense(owner=0)
        self.assertFalse(self.fired(da, range(100, 130, 5), attacker=KNIGHT, right_hp=2500, extra=[MY_KNIGHT]))
        self.assertIn("already defending with troops that can fight", da.skipped)

    def test_small_poke_still_left_to_the_tower(self):
        skel = dict(GIANT, hp=81, maxHp=81, cardId=26000010, dataGlobalId=34000010)
        da = EveryAttackDefense(owner=0)
        self.assertFalse(self.fired(da, range(100, 130, 5), attacker=skel, right_hp=2500))
        self.assertIn("small poke, the tower handles it", da.skipped)

    def test_cooldown_lets_the_forced_card_land(self):
        got = self.fired(EveryAttackDefense(owner=0), range(100, 150, 5), attacker=KNIGHT, right_hp=2500)
        self.assertEqual([t for t, _ in got], [110])         # next one allowed only from tick 150 (2 s later)

    def test_bridge_switch_is_separate_and_off_by_default(self):
        self.assertEqual(sb.parse_args([]).defend_every_attack, "off")
        self.assertEqual(sb.parse_args(["--defend-every-attack", "on"]).defend_every_attack, "on")
        src = (Path(sb.__file__).parent / "kylmaro_app.py").read_text(encoding="utf-8")
        self.assertIn('"defend_all": False', src)
        self.assertIn('cmd += ["--defend-every-attack", "on"]', src)
        html = (Path(sb.__file__).parent / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-sw="defend_all"', html)


if __name__ == "__main__":
    unittest.main()
