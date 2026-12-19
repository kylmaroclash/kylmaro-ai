"""V4 observation parity with FirstLight BattleEnvV1 (elixir multiplier, revealed cards, tower active).

Builds ObservationV1 through kylmaro_bridge.build_observation and checks the values the V4 tensorizer
actually feeds the model, not just the contract fields.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import kylmaro_bridge as sb
from test_kylmaro_bridge import _sample_raw

DECK0 = (26000001, 26000000, 28000000, 28000008, 26000014, 26000021, 27000000, 26000002)


def _observe(raw, bundle, revealed=None):
    return sb.build_observation(raw, 0, bundle, sb.RULESET_ID,
                                pending_tracker=sb.PendingActionTracker(), event_tracker=sb.EventTracker(),
                                opponent_tracker=sb.OpponentDeckTracker(1), revealed_tracker=revealed)


def _tensorizer(obs):
    from native_runner.contracts import EpisodeConfigV1
    from native_runner.training.v4.factory import build_episode_tensorizer_v4

    ep = EpisodeConfigV1(ruleset_id=sb.RULESET_ID, deck0=DECK0, deck1=tuple(range(26000000, 26000008)), seed=0,
                         decision_hz=4.0, event_driven_decisions=False,
                         tags={"deck0_form_availability": (0,) * 8, "deck1_form_availability": (0,) * 8})
    tz = build_episode_tensorizer_v4(ep, actor_owner=0)
    tz.start_episode(obs, initial_elixir={0: 7.0, 1: 0.0})
    return tz


def _scalar_row(tz, obs):
    return tz._scalars(obs, group_overflow=0, child_overflow=0, event_count=0, event_overflow=0,
                       candidate_count=0)[0]


class TestV4Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from native_runner.training.v4.factory import production_semantic_bundle
        cls.bundle = production_semantic_bundle()

    def test_elixir_multiplier_reaches_the_scalar(self) -> None:
        for elapsed_s, expected in ((60, 1.0), (150, 2.0), (250, 3.0)):
            obs = _observe(_sample_raw(tick=elapsed_s * 20), self.bundle)
            self.assertEqual(obs.time.elixir_multiplier, expected)
            tz = _tensorizer(obs)
            self.assertAlmostEqual(float(_scalar_row(tz, obs)[1]), expected / 3.0, places=5)

    def test_revealed_cards_are_played_cards_only(self) -> None:
        revealed = sb.RevealedCardTracker(self.bundle.card_specs)
        obs = _observe(_sample_raw(tick=200), self.bundle, revealed)
        players = {p.owner: p for p in obs.players}
        # 26000001 is on the board for owner 0, 26000014 for owner 1 (sample frame objects)
        self.assertEqual(players[0].revealed_cards, (26000001,))
        self.assertEqual(players[1].revealed_cards, (26000014,))
        # cards only held in hand / deck are NOT revealed
        self.assertNotIn(26000000, players[0].revealed_cards)
        tz = _tensorizer(obs)
        self.assertEqual(tz._card_runtime_features(obs, owner=0, card_id=26000001)[2], 1.0)
        self.assertEqual(tz._card_runtime_features(obs, owner=0, card_id=26000000)[2], 0.0)

    def test_revealed_set_persists_after_the_unit_dies(self) -> None:
        revealed = sb.RevealedCardTracker(self.bundle.card_specs)
        _observe(_sample_raw(tick=200), self.bundle, revealed)
        later = _sample_raw(tick=300)
        later["objects"] = [o for o in later["objects"] if o["nativeObjectId"] not in (100, 101)]
        obs = _observe(later, self.bundle, revealed)
        self.assertEqual({p.owner: p.revealed_cards for p in obs.players}, {0: (26000001,), 1: (26000014,)})

    def test_destroyed_tower_is_inactive(self) -> None:
        raw = _sample_raw(tick=200)
        for o in raw["objects"]:
            if o["nativeObjectId"] == 5:
                o["hp"] = 0
        obs = _observe(raw, self.bundle)
        by_id = {t.entity_id: t for t in obs.towers}
        self.assertFalse(by_id[5].active)
        self.assertTrue(by_id[6].active)

    def test_enemy_towers_with_foreign_data_global_id(self) -> None:
        # Exact enemy objects from the live [TOWERS] diagnostic (run 18h35m56s, match_03), minus the
        # "kind" the reader does not send on Null's.
        live = [
            {"cardId": -1, "objectIndex": -1, "dataGlobalId": 1471932914, "x": 9000, "y": 29000,
             "hp": 7728, "maxHp": 7728, "owner": 1, "nativeObjectId": 5000003},
            {"cardId": -1, "objectIndex": -1, "dataGlobalId": 3191249505, "x": 3500, "y": 25500,
             "hp": 4302, "maxHp": 4302, "owner": 1, "nativeObjectId": 5000004},
            {"cardId": -1, "objectIndex": -1, "dataGlobalId": 3191249505, "x": 14500, "y": 25500,
             "hp": 4302, "maxHp": 4302, "owner": 1, "nativeObjectId": 5000005},
        ]
        raw = _sample_raw(tick=200)
        raw["objects"] = [o for o in raw["objects"] if o["owner"] == 0 or o["nativeObjectId"] >= 100] + live
        sb._fill_missing_kinds(raw)
        obs = _observe(raw, self.bundle)
        foe = sorted(t.tower_kind for t in obs.towers if t.owner == 1)
        self.assertEqual(foe, ["king", "princess_left", "princess_right"])

    def test_cardless_units_are_still_not_towers(self) -> None:
        hog = {"cardId": -1, "objectIndex": -1, "dataGlobalId": 1234567890, "x": 9000, "y": 15000,
               "hp": 520, "maxHp": 520, "owner": 1, "nativeObjectId": 777}
        weak_on_anchor = {"cardId": -1, "objectIndex": -1, "dataGlobalId": 1234567890, "x": 3500, "y": 25500,
                          "hp": 520, "maxHp": 520, "owner": 1, "nativeObjectId": 778}
        raw = {"objects": [dict(hog), dict(weak_on_anchor)]}
        sb._fill_missing_kinds(raw)
        self.assertEqual([o["kind"] for o in raw["objects"]], ["troop", "troop"])
        self.assertTrue(sb._is_real_tower({"dataGlobalId": 35000001, "x": 1, "y": 1}))

    def test_tick_lock_constant(self) -> None:
        self.assertEqual(sb.DECISION_TICKS, 5)


if __name__ == "__main__":
    unittest.main()
