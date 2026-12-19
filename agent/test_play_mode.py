"""The Mode switch on CR-Kata, RoyaleFish and GolemSmash: Deterministic has no dice and does not sit on full elixir."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from play_mode import SteadyTimer  # noqa: E402


def decisions(p, n=400):
    t = SteadyTimer()
    return next((i for i in range(1, n + 1) if t.fire(p)), None)


class TimerTest(unittest.TestCase):
    def test_when_it_plays(self):
        self.assertEqual([decisions(p) for p in (1.0, 0.5, 0.2, 0.1, 0.04, 0.0)], [1, 1, 4, 11, None, None])

    def test_force_and_restart(self):
        t = SteadyTimer()
        self.assertTrue(t.fire(0.0, force=True))
        for _ in range(3):
            self.assertFalse(t.fire(0.2))
        self.assertTrue(t.fire(0.2))
        self.assertFalse(t.fire(0.2))                # starts again after a play


class GolemSmashTest(unittest.TestCase):
    def session(self, sample, temperature=0.25):
        import golemsmash_adapter as G
        s = G.GolemSmashSession.__new__(G.GolemSmashSession)
        s.sample, s.temperature, s.spell_tile_mode = sample, temperature, "sample"
        s.timer, s.rng = SteadyTimer(), np.random.default_rng()
        rng = np.random.default_rng(1)
        m = np.zeros(G.FIRST_ABILITY + 2, bool)
        m[1:1 + 2 * G.TILES] = True                  # cards 1 and 2 can be played, no ability
        tlp = rng.normal(size=(G.HAND, G.TILES))
        return G, s, tlp, m

    def test_deterministic(self):
        G, s, tlp, m = self.session(False)
        flp = np.log(np.array([0.8, 0.05, 0.1, 0.03, 0.01, 0.005, 0.005]))   # its top card is the second one
        got = [s._sample(flp, tlp, m) for _ in range(12)]
        best = 1 + G.TILES + int(tlp[1].argmax())
        self.assertEqual(got, [0, 0, 0, best] * 3)
        self.assertEqual(s._sample(flp, tlp, m, None, True), best)           # full elixir: at once
        self.assertEqual(s._sample(flp, tlp, np.zeros_like(m), None, True), 0)

    def test_dice_stay_in_hybrid(self):
        G, s, tlp, m = self.session(True)
        flp = np.log(np.array([0.5, 0.2, 0.2, 0.05, 0.03, 0.01, 0.01]))
        self.assertGreater(len({s._sample(flp, tlp, m) for _ in range(300)}), 3)


class SessionTest(unittest.TestCase):
    def runs(self, make, frames, n=2, force=()):
        out = []
        for i in range(n):
            s = make(i)
            s.start_episode(frames[0])
            out.append([tuple((a.kind.name, a.hand_slot, a.target_grid) for a in s.decide(f, force_act=k in force).decoded.actions)
                        for k, f in enumerate(frames[1:])])
            s.end_episode()
        return out

    def test_kata(self):
        import kata_adapter as K
        import test_kata as TK
        if not TK.MODEL.is_file():
            self.skipTest("model file not installed")
        loaded = K.load_kata(TK.MODEL)
        frames = [TK.frame(20, TK.DECK[:4])] + [TK.frame(t, TK.DECK[:4]) for t in range(100, 400, 5)]
        a, b = self.runs(lambda i: K.KataSession(loaded, owner=0, seed=i, mode="Deterministic"), frames)
        self.assertEqual(a, b)
        self.assertTrue(any("PLAY_CARD" in str(x) for x in a))
        forced = self.runs(lambda i: K.KataSession(loaded, owner=0, seed=i, mode="Deterministic"), frames, 1, {2})[0]
        self.assertEqual(forced[2][0][0], "PLAY_CARD")
        self.runs(lambda i: K.KataSession(loaded, owner=0, seed=i, mode="Stochastic"), frames, 1)
        with self.assertRaises(ValueError):
            K.KataSession(loaded, owner=0, mode="typo")

    def test_royalefish(self):
        import royalefish_adapter as RF
        import test_royalefish as TR
        if not TR.MODEL.exists():
            self.skipTest("model file not installed")
        loaded = RF.load_royalefish(TR.MODEL, device="cpu")
        frames = [TR.obs(0, 80)] + [TR.obs(0, t) for t in range(100, 1300, 10)]
        every = range(len(frames))                   # an empty board gives it no reason to play: ask for a play each time
        a, b = self.runs(lambda i: RF.RoyaleFishSession(loaded, owner=0, mode="Deterministic"), frames, 2, every)
        self.assertEqual(a, b)
        self.assertEqual({x[0][0] for x in a}, {"PLAY_CARD"})
        for mode in ("Hybrid", "Stochastic"):
            x, y = self.runs(lambda i: RF.RoyaleFishSession(loaded, owner=0, mode=mode), frames, 2, every)
            self.assertNotEqual(x, y)


if __name__ == "__main__":
    unittest.main()
