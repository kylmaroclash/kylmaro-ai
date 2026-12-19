"""Defense assist: steps in only when a tower is being hit with no answer, keeps the model choosing."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kylmaro_bridge as sb
from defense_assist import ZONE, DefenseAssist
from test_kylmaro_bridge import _sample_raw

MODEL = Path(__file__).resolve().parent.parent / "models" / "v15-general-migrated-16635.pt"
GIANT = {"nativeObjectId": 300, "owner": 1, "kind": "troop", "cardId": 26000003, "dataGlobalId": 34000003,
         "x": 14500, "y": 8500, "hp": 3000, "maxHp": 3000, "shield": 0}


def frame(tick, attacker=GIANT, extra=(), right_hp=None, foe_right_hp=2500):
    raw = _sample_raw(tick=tick, elixir=7.0, extra_objects=[dict(attacker)] + [dict(e) for e in extra] if attacker else
                      [dict(e) for e in extra])
    for o in raw["objects"]:
        if o["nativeObjectId"] == 3:                      # our right princess tower takes 20 HP a tick from tick 100
            o["hp"] = right_hp if right_hp is not None else max(0, 2500 - max(0, tick - 100) * 20)
        if o["nativeObjectId"] == 6:
            o["hp"] = foe_right_hp
    return raw


class TestDefenseAssist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from native_runner.training.v4.factory import production_semantic_bundle
        cls.bundle = production_semantic_bundle()

    def obs(self, raw):
        return sb.build_observation(raw, 0, self.bundle, sb.RULESET_ID, pending_tracker=sb.PendingActionTracker(),
                                    event_tracker=sb.EventTracker(), opponent_tracker=sb.OpponentDeckTracker(1))

    def run_until(self, da, ticks, **kw):
        fired = []
        for t in ticks:
            a = da.check(self.obs(frame(t, **kw)))
            if a is not None:
                fired.append((t, a))
        return fired

    def test_steps_in_after_a_second_of_unanswered_hits(self):
        da = DefenseAssist(owner=0)
        fired = self.run_until(da, range(100, 165, 5))
        self.assertTrue(fired, "a Giant hitting the right tower for 2 s with no answer")
        t, a = fired[0]
        self.assertGreaterEqual(t, 140)                   # damage counted from tick 120, then 1 s of grace
        self.assertEqual(a.tower, "right")
        self.assertEqual(len(fired), 1)                   # cooldown: one forced card, then it lets it land

    def test_offered_tiles_are_near_the_attackers_on_our_side(self):
        da = DefenseAssist(owner=0)
        a = self.run_until(da, range(100, 165, 5))[0][1]
        any_tile = False
        for slot, entry in a.observation.action_mask.placement_masks.items():
            if not a.observation.action_mask.hand_slots[int(slot)]:
                continue
            for r, row in enumerate(entry["row_major"]):
                for c, ok in enumerate(row):
                    if ok:
                        any_tile = True
                        self.assertLess(r, 16)
                        self.assertLessEqual(abs(c * 1000 + 500 - GIANT["x"]), ZONE)
                        self.assertLessEqual(abs(r * 1000 + 500 - GIANT["y"]), ZONE)
        self.assertTrue(any_tile)

    def test_small_poke_is_left_to_the_tower(self):
        skel = dict(GIANT, hp=81, maxHp=81, cardId=26000010, dataGlobalId=34000010)
        da = DefenseAssist(owner=0)
        self.assertFalse(self.run_until(da, range(100, 165, 5), attacker=skel))
        self.assertIn("small poke, the tower handles it", da.skipped)

    def test_a_swarm_of_small_units_is_an_attack(self):
        # Graveyard: several Skeletons, under 260 HP together, still chip the tower every second.
        swarm = [dict(GIANT, nativeObjectId=500 + k, hp=81, maxHp=81, cardId=26000010, dataGlobalId=34000010,
                      x=14000 + 400 * k) for k in range(3)]
        da = DefenseAssist(owner=0)
        self.assertTrue(self.run_until(da, range(100, 165, 5), attacker=swarm[0], extra=swarm[1:]))

    def test_spell_damage_alone_is_ignored(self):
        da = DefenseAssist(owner=0)
        self.assertFalse(self.run_until(da, range(100, 165, 5), attacker=None))

    def test_counter_push_on_a_weaker_tower_is_allowed(self):
        push = [{"nativeObjectId": 400, "owner": 0, "kind": "troop", "cardId": 26000003, "dataGlobalId": 34000003,
                 "x": 14500, "y": 22000, "hp": 3000, "maxHp": 3000, "shield": 0}]
        da = DefenseAssist(owner=0)
        self.assertFalse(self.run_until(da, range(100, 165, 5), extra=push, foe_right_hp=900))
        self.assertTrue(any("enemy tower" in k for k in da.skipped), da.skipped)

    def test_troops_already_fighting_count_as_a_defense(self):
        guard = [{"nativeObjectId": 401, "owner": 0, "kind": "troop", "cardId": 26000003, "dataGlobalId": 34000003,
                  "x": 14000, "y": 9000, "hp": 3000, "maxHp": 3000, "shield": 0}]
        da = DefenseAssist(owner=0)
        self.assertFalse(self.run_until(da, range(100, 165, 5), extra=guard))
        self.assertIn("already defending with troops", da.skipped)

    @unittest.skipUnless(MODEL.exists(), "v15 model not in models/")
    def test_v15_answers_inside_the_zone(self):
        """The real model, forced on the narrowed observation, plays a card near the Giant."""
        from native_runner.contracts import ActionKind
        from native_runner.training.v4.policy_session import PolicySessionV4, load_policy_v4
        from test_v4_parity import _tensorizer
        loaded = load_policy_v4(str(MODEL), device="cpu")
        da = DefenseAssist(owner=0)
        first = self.obs(frame(100))
        session = PolicySessionV4(loaded.model, _tensorizer(first), device="cpu", sample=False)
        session.start_episode(first, initial_elixir={0: 7.0, 1: 7.0})
        forced = None
        for t in range(105, 165, 5):
            o = self.obs(frame(t))
            a = da.check(o)
            d = session.decide(a.observation if a else o, force_act=a is not None)
            if a is not None:
                forced = d
                break
        self.assertIsNotNone(forced)
        plays = [x for x in forced.decoded.actions if x.kind == ActionKind.PLAY_CARD]
        self.assertTrue(plays, "forced: the model must play")
        col, row = plays[0].target_grid
        self.assertLessEqual(abs(col * 1000 + 500 - GIANT["x"]), ZONE)
        self.assertLessEqual(abs(row * 1000 + 500 - GIANT["y"]), ZONE)
        self.assertLess(row, 16)


if __name__ == "__main__":
    unittest.main()
