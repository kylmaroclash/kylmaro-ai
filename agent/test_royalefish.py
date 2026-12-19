"""RoyaleFish 12.67M adapter: loading, encoder shapes, legal choices, side mirroring."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import royalefish_adapter as RF

MODEL = Path(__file__).resolve().parent.parent / "models" / "H-minion-giant-28-lightning-v3634.pt"
DECK = [27000000, 26000049, 26000023, 26000000, 26000107, 28000015, 28000007, 26000010]


def tower(owner, kind, x, y, hp=4424.0):
    return NS(owner=owner, tower_kind=kind, position=(x, y), hitpoints=hp, max_hitpoints=hp, shield=0.0)


def obs(owner, tick=400, elixir=8.0, own_rows=None, entities=()):
    towers = [tower(0, "king", 9000, 2500, 7032.0), tower(0, "princess_left", 3500, 6500), tower(0, "princess_right", 14500, 6500),
              tower(1, "king", 9000, 29500, 7032.0), tower(1, "princess_left", 3500, 25500), tower(1, "princess_right", 14500, 25500)]
    own = own_rows if own_rows is not None else (range(0, 15) if owner == 0 else range(17, 32))
    rows = tuple(tuple(r in own for _ in range(18)) for r in range(32))
    players = [NS(owner=o, hand=tuple(DECK[:4]), next_card=DECK[4], elixir_exact=elixir, elixir_visible=elixir,
                  ability_runtime_states=(), evolution_runtime_states=()) for o in (0, 1)]
    mask = NS(hand_slots=(True, True, True, False), placement_masks={str(k): {"row_major": rows} for k in range(4)},
              ability_sources=())
    return NS(tick=tick, towers=towers, entities=list(entities), players=players, action_mask=mask,
              time=NS(elixir_multiplier=1.0))


@unittest.skipUnless(MODEL.exists(), "RoyaleFish model not in models/")
class TestRoyaleFish(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = RF.load_royalefish(MODEL, device="cpu")

    def test_has_what_the_bridge_reads(self):
        # run_single_match writes checkpoint_sha256 into identity/result; a missing one crashed the first friendly.
        self.assertEqual(len(self.loaded.checkpoint_sha256), 64)
        self.assertIs(self.loaded.model, self.loaded.net)
        self.assertTrue(self.loaded.is_royalefish)

    def test_real_bridge_observation_both_sides(self):
        # A real probe frame through the bridge's own build_observation, then the adapter, as in a live match.
        import kylmaro_bridge as sb
        from test_kylmaro_bridge import _sample_raw
        from native_runner.training.v4.factory import production_semantic_bundle
        bundle = production_semantic_bundle()
        for owner in (0, 1):
            raw = _sample_raw()
            obs = sb.build_observation(raw, owner, bundle, sb.RULESET_ID, pending_tracker=sb.PendingActionTracker(),
                                       event_tracker=sb.EventTracker(), opponent_tracker=sb.OpponentDeckTracker(1 - owner))
            s = RF.RoyaleFishSession(self.loaded, owner=owner)
            s.start_episode(obs)
            s.raw = raw
            E, n, G, H, M, ready, A = s.encode(obs, raw)
            self.assertGreaterEqual(n, 2)
            d = s.decide(obs, force_act=True)
            self.assertIsNotNone(d.viz)
            for a in d.decoded.actions:
                if a.hand_slot is not None:
                    self.assertTrue(sb._tile_is_legal(obs, a.hand_slot, *a.target_grid), a.target_grid)
            s.end_episode()

    def test_troops_stay_on_own_half_even_if_a_tower_is_down(self):
        # Training never let troops land on the enemy side; the bridge's mask allows it once a tower falls.
        s = RF.RoyaleFishSession(self.loaded, owner=0)
        o = obs(0, own_rows=range(0, 32))                    # everything legal, as after a tower kill
        knight = s._cell_mask(o, 0, "Knight")
        self.assertTrue(knight[:15 * 18].all())
        self.assertFalse(knight[15 * 18:].any())
        self.assertTrue(s._cell_mask(o, 0, "Lightning").all())   # spells: whole board, as trained
        self.assertTrue(s._cell_mask(o, 0, "Miner").all())

    def test_samples_like_training(self):
        # Same board many times: a sampled policy spreads its tiles; argmax gave one tile per card.
        s = RF.RoyaleFishSession(self.loaded, owner=0)
        self.assertTrue(s.sample)
        import torch
        torch.manual_seed(0)
        o = obs(0, elixir=10.0)
        tiles = set()
        for i in range(200):
            s.last_tick = -10 ** 9
            for a in s.decide(o, force_act=True).decoded.actions:
                if a.hand_slot is not None:
                    tiles.add((a.hand_slot, tuple(a.target_grid)))
        self.assertGreater(len(tiles), 3)

    def test_detects_the_checkpoint(self):
        self.assertTrue(RF.is_royalefish_checkpoint(MODEL))
        other = MODEL.parent / "v15-general-migrated-16635.pt"
        if other.exists():
            self.assertFalse(RF.is_royalefish_checkpoint(other))

    def test_encoder_shapes_match_the_network(self):
        s = RF.RoyaleFishSession(self.loaded, owner=0)
        enemy = NS(entity_id=77, owner=1, card_id=26000021, entity_kind="troop", position=(4000.0, 20000.0),
                   hitpoints=1600.0, max_hitpoints=1696.0, shield=0.0, native_data_global_id=None, attack_state=None,
                   effect_states=(), ability_states=(), evolution_state=None, deployment_runtime=None)
        E, n, G, H, M, ready, A = s.encode(obs(0, entities=[enemy]), None)
        self.assertEqual(E.shape[1], 20)
        self.assertEqual(n, 7)                     # 6 towers + 1 troop
        self.assertEqual(G.shape, (25,))
        self.assertEqual(H.shape, (8, 3))
        self.assertEqual(M.shape[1], 7)
        self.assertEqual(A, [True, True, True, False])
        self.assertEqual(int(E[0][11]), 1)         # towers sorted first

    def _plays(self, owner, n=12):
        s = RF.RoyaleFishSession(self.loaded, owner=owner)
        o = obs(owner, elixir=10.0)
        s.start_episode(o)
        out = []
        for i in range(n):
            o.tick = 400 + 10 * i
            d = s.decide(o, force_act=True)
            out += [a for a in d.decoded.actions if a.hand_slot is not None]
        return out

    def test_side0_plays_legal_cards_on_its_own_half(self):
        acts = self._plays(0)
        self.assertTrue(acts, "forced at 10 elixir: it must play")
        for a in acts:
            self.assertIn(a.hand_slot, (0, 1, 2))          # slot 3 not playable
            col, row = a.target_grid
            self.assertTrue(0 <= col < 18 and 0 <= row < 15, a.target_grid)

    def test_side1_is_mirrored_back_to_native_rows(self):
        acts = self._plays(1)
        self.assertTrue(acts)
        for a in acts:
            col, row = a.target_grid
            self.assertTrue(0 <= col < 18 and 17 <= row < 32, a.target_grid)

    def test_waits_with_no_elixir(self):
        s = RF.RoyaleFishSession(self.loaded, owner=0)
        o = obs(0, elixir=0.0)
        o.action_mask.hand_slots = (False, False, False, False)
        d = s.decide(o)
        self.assertEqual([str(a.kind) for a in d.decoded.actions], ["ActionKind.WAIT"])

    def test_decides_every_ten_ticks(self):
        s = RF.RoyaleFishSession(self.loaded, owner=0)
        o = obs(0)
        first = s.decide(o)
        o.tick += 5
        second = s.decide(o)
        self.assertIsNotNone(first.viz)
        self.assertIsNone(second.viz)              # 5 ticks later: too soon, no model call


if __name__ == "__main__":
    unittest.main()
