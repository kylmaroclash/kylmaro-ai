"""CR-Kata-v2 wiring: detection, hash checks, hand places, opponent plays and one full mirrored exchange."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import kata_adapter as K  # noqa: E402
import kylmaro_core as L  # noqa: E402
import name_maps  # noqa: E402

MODEL = HERE.parent / "models" / "CR-Kata-v2-gate-sharp.npz"
IDS = {n: i for i, n in name_maps._tables()["card_name"].items()}
DECK = [IDS[n] for n in ("HogRider", "Musketeer", "IceGolemite", "IceSpirits", "Skeletons", "Cannon", "Fireball", "Log")]
GID = {n: i for i, n in name_maps._tables()["gid_name"].items()}


def towers():
    out = []
    for o in (0, 1):
        for kind, x, y in (("king", 9000, 3000), ("princess_left", 3500, 6500), ("princess_right", 14500, 6500)):
            out.append(NS(owner=o, tower_kind=kind, position=(x, y if o == 0 else 32000 - y), hitpoints=3000, max_hitpoints=3000,
                          status=(), tower_troop_id=159000000, entity_id=900 + len(out)))
    return out


def frame(tick, hand, elixir=10.0, entities=(), bridge=True):
    """hand: 4 card ids or None. bridge: hand_slots lists held cards only, as kylmaro_bridge does."""
    held = {str(c): i for i, c in enumerate(hand) if c}
    ok = [True] * len(held) + [False] * (4 - len(held)) if bridge else [c is not None for c in hand]
    meta = {"hand_slot_by_card": held, "hand_runtime_by_slot": {str(i): {"form_code": 0} for i in held.values()}}
    if bridge:
        meta["hand_costs"] = (1,) * len(held)
    me = NS(owner=0, deck=tuple(DECK), hand=tuple(c for c in hand if c), next_card=DECK[4], elixir_exact=elixir, metadata=meta)
    rows = [[y < 15 for _ in range(18)] for y in range(32)]
    mask = NS(hand_slots=tuple(ok), ability_sources=(), placement_masks={str(i): {"row_major": rows} for i in held.values()})
    return NS(tick=tick, players=[me, NS(owner=1)], towers=towers(), entities=list(entities), action_mask=mask)


def unit(oid, owner, card, name, x, y):
    return NS(entity_id=oid, owner=owner, card_id=IDS[card], native_data_global_id=GID[name], entity_kind="troop", position=(x, y),
              projectile_state=None, movement_target=None, hitpoints=100, max_hitpoints=100, shield=None, shield_state=None,
              deployment_runtime=None)


class KataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL.is_file():
            raise unittest.SkipTest("model file not installed")
        cls.loaded = K.load_kata(MODEL)

    def session(self):
        s = K.KataSession(self.loaded, owner=0, seed=7)
        s.start_episode(frame(20, DECK[:4]))
        self.addCleanup(s.end_episode)
        return s

    def test_detected_and_listed(self):
        self.assertEqual(L.detect_checkpoint_bridge(MODEL), L.BRIDGE_KATA)
        self.assertEqual(L.bridge_meta(L.BRIDGE_KATA)[:2], ("CR-Kata", "KataSession"))

    def test_other_npz_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.npz"
            p.write_bytes(b"not the model")
            with self.assertRaises(ValueError):
                K.load_kata(p)

    def test_hand_place_with_a_gap(self):
        s = self.session()
        for bridge in (True, False):
            s.decide(frame(110, DECK[:4], elixir=0.0))       # no card can be played in the first seconds
            obs = frame(120, [DECK[0], None, DECK[2], DECK[3]], bridge=bridge)
            self.assertEqual(s._hand(obs.players[0]), [DECK[0], None, DECK[2], DECK[3]])
            slots = s.decide(obs).viz["slots"]
            self.assertFalse(slots[1]["playable"])
            self.assertTrue(slots[3]["playable"])

    def test_spawned_units_are_not_plays(self):
        self.assertTrue(K._places(name_maps, "Skeletons", "Skeleton"))
        self.assertTrue(K._places(name_maps, "Knight", "Knight_EV1"))
        self.assertFalse(K._places(name_maps, "GoblinDrill", "Goblin"))

    def test_opponent_play_is_mirrored_once(self):
        s = self.session()
        knight = unit(5, 1, "Knight", "Knight", 9000, 20000)
        for t in range(40, 100, 5):
            s.decide(frame(t, DECK[:4], entities=[knight]))
        self.assertEqual([c for _, c in s.play_log], [IDS["Knight"]])
        self.assertIn(5, s.links)
        self.assertLess(s.max_gap, 1500)

    def test_evolved_and_hero_units_are_seen(self):
        """They carry the id of their form and, in the test engine, the kind "unknown" or "hero"."""
        for card_id, name, card in ((13000045, "AxeMan_EV1", "AxeMan"), (203000076, "BerserkerHero", "Berserker"),
                                    (203000042, "ElectroWizardHero", "ElectroWizard"), (13000106, "Furnace_EV1", "FirespiritHut")):
            s = self.session()
            e = unit(5, 1, card, name, 9000, 20000)
            e.card_id, e.entity_kind = card_id, "unknown"
            for t in range(40, 100, 5):
                s.decide(frame(t, DECK[:4], entities=[e]))
            self.assertEqual([c for _, c in s.play_log], [IDS[card]], name)
            self.assertIn(5, s.links, name)

    def test_shots_are_not_plays(self):
        s = self.session()
        shot = unit(5, 1, "MinionGiant", "MinionGiant", 9000, 20000)
        shot.entity_kind, shot.hitpoints, shot.max_hitpoints = "projectile", None, None
        s.decide(frame(40, DECK[:4], entities=[shot]))
        self.assertEqual(s.play_log, [])

    def test_mirror_restart_in_overtime(self):
        s = self.session()
        knight = unit(5, 1, "Knight", "Knight", 9000, 20000)
        s.decide(frame(40, DECK[:4], entities=[knight]))
        obs = frame(4000, DECK[:4], entities=[knight])
        s._restart_mirror(obs, 4000)
        self.assertFalse(s.lib.kata_ended(s.battle.ptr))
        d = s.decide(obs)
        self.assertEqual(s.lib.kata_tick(s.battle.ptr), 4000)
        self.assertIn(5, s.links)
        self.assertTrue(any(x["playable"] for x in d.viz["slots"]))

    def test_unseen_unit_is_added_then_removed(self):
        s = self.session()
        mine = unit(6, 0, "HogRider", "HogRider", 4000, 10000)
        s.decide(frame(40, DECK[:4], entities=[mine]))
        self.assertEqual(s.stats.get("added"), 1)
        for t in range(45, 160, 5):
            s.decide(frame(t, DECK[:4]))
        self.assertGreaterEqual(s.stats.get("removed", 0), 1)

    def test_plays_are_legal(self):
        s, n = self.session(), 0
        for t in range(40, 900, 5):
            for a in s.decide(frame(t, DECK[:4]), force_act=t % 50 == 0).decoded.actions:
                if a.hand_slot is not None:
                    n += 1
                    self.assertLess(a.target_grid[1], 15)
        self.assertGreater(n, 0)


class KataOnBridgeFramesTest(unittest.TestCase):
    """Frames built by the real bridge from raw Null's reader data, from both sides of the arena."""

    def play(self, owner):
        import copy
        import statistics
        import kylmaro_bridge as sb
        from native_runner.training.v4.factory import production_semantic_bundle
        from test_defense_assist import frame as raw_frame
        if not MODEL.is_file():
            self.skipTest("model file not installed")
        bundle, loaded = production_semantic_bundle(), K.load_kata(MODEL)

        def obs(t, **kw):
            r = raw_frame(t, **kw)
            if owner == 1:                                   # the same board seen from the top side
                r = copy.deepcopy(r)
                for o in r["objects"]:
                    o["owner"], o["y"] = 1 - o["owner"], 32000 - o["y"]
                for pl in r["players"]:
                    pl["owner"] = 1 - pl["owner"]
            return sb.build_observation(r, owner, bundle, sb.RULESET_ID, pending_tracker=sb.PendingActionTracker(),
                                        event_tracker=sb.EventTracker(), opponent_tracker=sb.OpponentDeckTracker(1 - owner))
        s = K.KataSession(loaded, owner=owner, seed=3)
        s.start_episode(obs(90, attacker=None))
        self.addCleanup(s.end_episode)
        plays, ms = [], []
        for t in range(95, 500, 5):
            o = obs(t)
            d = s.decide(o, force_act=t % 100 == 0)
            ms.append(d.inference_ms)
            for a in d.decoded.actions:
                if a.hand_slot is not None:
                    col, row = a.target_grid
                    self.assertTrue(sb._tile_is_legal(o, a.hand_slot, col, row), (t, a.hand_slot, col, row))
                    plays.append((t, a.hand_slot, (col, row)))
        self.assertTrue(plays)
        self.assertFalse([k for k in s.stats if k.startswith("unknown_unit")], s.stats)
        self.assertGreater(s.stats.get("linked", 0), 0, "the Giant on the board must be in the mirror")
        self.assertLess(statistics.median(ms), 250, "must decide inside the 0.25 s step")
        print(f"  side {owner}: {len(plays)} plays, median {statistics.median(ms):.0f} ms, first {plays[:4]}, {s.stats}")

    def test_side_0(self):
        self.play(0)

    def test_side_1(self):
        self.play(1)


if __name__ == "__main__":
    unittest.main()
