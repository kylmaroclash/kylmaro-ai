"""Plan C (Entity V2) on the Null's reader: safe load, inputs match the model's schema, real decisions."""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import kylmaro_bridge as sb
from test_defense_assist import GIANT, frame

PLANC = HERE.parent / "models" / "PlanC-EntityV2-106780410.pt"
SCHEMA = HERE.parent.parent / "third_party_downloads" / "planc-entity-v2-106780410" / "iface" / "observation_schema.json"


@unittest.skipUnless(PLANC.exists(), "Plan C model not in models/")
class TestPlanC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from native_runner.training.v4.factory import production_semantic_bundle
        from planc_adapter import load_planc
        cls.bundle = production_semantic_bundle()
        cls.loaded = load_planc(PLANC)

    def obs(self, raw):
        return sb.build_observation(raw, 0, self.bundle, sb.RULESET_ID, pending_tracker=sb.PendingActionTracker(),
                                    event_tracker=sb.EventTracker(), opponent_tracker=sb.OpponentDeckTracker(1))

    def session(self):
        from planc_adapter import PlanCSession
        s = PlanCSession(self.loaded, owner=0)
        s.start_episode(self.obs(frame(90, attacker=None)))
        return s

    def test_detects_plan_c_only(self):
        from planc_adapter import is_planc_checkpoint
        self.assertTrue(is_planc_checkpoint(PLANC))
        for other in ("v15-general-migrated-16635.pt",):
            p = HERE.parent / "models" / other
            if p.exists():
                self.assertFalse(is_planc_checkpoint(p), other)
        self.assertEqual(self.loaded.checkpoint_sha256[:16], "a0d98905dcdb51c5")   # the released file
        self.assertEqual(self.loaded.step, 106780410)

    def test_inputs_match_the_published_schema(self):
        s = self.session()
        seen = {}
        real = s.net.net.forward_policy

        def spy(o, state):
            seen.update({k: (tuple(v.shape[1:]), str(v.dtype).replace("torch.", "")) for k, v in o.items()})
            return real(o, state)
        s.net.net.forward_policy = spy
        s.decide(self.obs(frame(120)))
        if SCHEMA.exists():
            schema = json.loads(SCHEMA.read_text())
            for k, (shape, dtype) in schema.items():
                self.assertIn(k, seen, k)
                self.assertEqual(seen[k][0], tuple(shape), k)
        self.assertEqual(seen["ent_id"][0], (128, 1))
        self.assertEqual(seen["ent_combat"][0], (128, 30))

    def test_plays_real_moves_and_keeps_memory(self):
        s = self.session()
        torch.manual_seed(0)
        h0, plays, times = None, [], []
        for t in range(95, 400, 5):
            t0 = time.monotonic()
            d = s.decide(self.obs(frame(t)))
            times.append(time.monotonic() - t0)
            if h0 is None:
                h0 = s.h.clone()
            for a in d.decoded.actions:
                if a.kind.name == "PLAY_CARD":
                    plays.append((t, a.hand_slot, a.target_grid))
        self.assertFalse(torch.equal(h0, s.h), "LSTM state must carry between decisions")
        self.assertTrue(plays, "Plan C never played a card in 15 s with 7 elixir and a Giant at the tower")
        for t, slot, (gx, gy) in plays:
            self.assertIn(slot, range(4))
            self.assertTrue(0 <= gx < 18 and 0 <= gy < 32)
        self.assertLess(float(np.median(times)), 0.25, "must decide inside the 0.25 s step")
        print(f"\n  Plan C: {len(plays)} plays in {len(times)} decisions, median {np.median(times)*1000:.0f} ms; "
              f"first plays {plays[:4]}")

    def test_timing_from_the_model_then_best_card_and_tile(self):
        s = self.session()
        torch.manual_seed(1)
        # wait 97 %, cards 2 % / 0.6 % / 0.3 % / 0.1 %
        pol = torch.log(torch.tensor([[0.97, 0.006, 0.02, 0.001, 0.003, 1e-9, 1e-9]]))
        picks = [s._pick_card(pol) for _ in range(20000)]
        played = [x for x in picks if x]
        self.assertAlmostEqual(len(played) / len(picks), 0.03, delta=0.006)   # the model's own rate
        self.assertEqual(set(played), {2})                                      # always its best card
        forced = pol.clone()
        forced[0, 0] = -1e9                                                     # defense assist: wait masked
        self.assertEqual({s._pick_card(forced) for _ in range(200)}, {2})
        place = torch.full((576,), -1e9)
        place[100], place[101] = 3.0, 2.9
        self.assertEqual({s._pick_cell(place) for _ in range(200)}, {100})

    def test_older_model_choices_unchanged(self):
        from cr_rl_adapter import CrRlSession
        s = CrRlSession.__new__(CrRlSession)
        s.sample, s.temperature = False, 1.0
        pol = torch.log(torch.tensor([[0.97, 0.006, 0.02, 0.001, 0.003]]))
        self.assertEqual(s._pick_card(pol), 0)                                  # deterministic: argmax
        s.sample = True
        torch.manual_seed(0)
        self.assertGreater(len({s._pick_card(pol) for _ in range(3000)}), 2)    # sampled: every option

    def test_side_1_uses_the_games_legal_tiles(self):
        from types import SimpleNamespace
        from planc_adapter import PlanCSession
        s = PlanCSession(self.loaded, owner=1)
        rows = [[False] * 18 for _ in range(32)]
        rows[31][8] = True                                   # behind the King on side 1, in the game's rows
        obs = SimpleNamespace(action_mask=SimpleNamespace(placement_masks={"0": {"row_major": rows}}))
        author = self.loaded.place_flat[self.loaded.card_cls[2], 1, 0]
        got = s._legal_cells(obs, 0, author)
        self.assertEqual(list(np.flatnonzero(got)), [0 * 18 + 8])            # view row 0 = world row 31
        self.assertTrue(author[1 * 18 + 8], "author's table allows view row 1 = world row 30 (Null's King Tower)")
        self.assertIs(s._legal_cells(SimpleNamespace(action_mask=None), 0, author), author)   # no game mask: fallback

    def test_every_play_from_side_1_is_legal_in_the_game(self):
        from planc_adapter import PlanCSession
        import copy

        def side1(t):                                        # the same board seen from side 1 (top)
            r = copy.deepcopy(frame(t))
            for o in r["objects"]:
                o["owner"], o["y"] = 1 - o["owner"], 32000 - o["y"]
            for pl in r["players"]:
                pl["owner"] = 1 - pl["owner"]
            return r
        mk = lambda t: sb.build_observation(side1(t), 1, self.bundle, sb.RULESET_ID,       # noqa: E731
                                            pending_tracker=sb.PendingActionTracker(), event_tracker=sb.EventTracker(),
                                            opponent_tracker=sb.OpponentDeckTracker(0))
        plays = 0
        for seed in range(30):
            torch.manual_seed(seed)
            s = PlanCSession(self.loaded, owner=1)
            s.start_episode(mk(90))
            for t in range(95, 200, 5):
                o = mk(t)
                for a in s.decide(o).decoded.actions:
                    if a.kind.name == "PLAY_CARD":
                        plays += 1
                        gx, gy = a.target_grid
                        self.assertTrue(sb._tile_is_legal(o, a.hand_slot, gx, gy), (a.hand_slot, gx, gy))
        self.assertGreater(plays, 0)

    def test_bridge_uses_plan_c_session(self):
        src = (HERE / "kylmaro_bridge.py").read_text(encoding="utf-8")
        self.assertLess(src.index("is_planc_checkpoint(args.checkpoint)"), src.index("is_royalefish_checkpoint(args.checkpoint)"))
        self.assertIn("PlanCSession(loaded, owner=owner)", src)


if __name__ == "__main__":
    unittest.main()
