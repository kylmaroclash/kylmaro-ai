"""Emote engine: counts per mode, allowed emotes, safety veto, event reactions. No game needed."""
import random
import statistics
import unittest

import emotes as E

FULL = {"king": 4824.0, "left": 3052.0, "right": 3052.0}


def simulate(mode, seed, busy=0.35, overtime=False):
    """A 3:00 match (+2:00 overtime) at 4 decisions/s; the model wants to play on `busy` of the steps."""
    rng = random.Random(seed)
    eng = E.EmoteEngine(mode, rng=random.Random(seed + 1000))
    my, foe = dict(FULL), dict(FULL)
    cm = cf = 0
    sent = []
    end = 300.0 if overtime else 180.0
    t = 0.0
    while t < end:
        if abs(t - 70) < 0.01:
            foe["left"] = 0.0; cm = 1
        if abs(t - 110) < 0.01:
            my["right"] = 0.0; cf = 1
        act = 0.9 if rng.random() < busy else 0.05
        s = E.StepState(t_s=t, crowns_me=cm, crowns_foe=cf, my_hp=dict(my), foe_hp=dict(foe),
                        act_prob=act, in_overtime=overtime and t >= 180)
        k = eng.step(s)
        if k:
            sent.append((t, k))
        t = round(t + 0.25, 2)
    return eng, sent


class CountTests(unittest.TestCase):
    def counts(self, mode):
        return [len(simulate(mode, seed)[1]) for seed in range(20)]

    def test_targets(self):
        for mode, (lo, hi) in {"nice_low": (2, 3), "nice_medium": (8, 12), "cheeky_low": (17, 24),
                               "cheeky_medium": (30, 40), "cheeky_max": (50, 66)}.items():
            c = self.counts(mode)
            self.assertTrue(lo <= statistics.median(c) <= hi, f"{mode}: median {statistics.median(c)} {c}")

    def test_min_gap(self):
        for mode, m in E.MODES.items():
            _, sent = simulate(mode, 3)
            gaps = [b[0] - a[0] for a, b in zip(sent, sent[1:])]
            self.assertTrue(all(g >= m.min_gap_s - 1e-6 for g in gaps), mode)


class AllowedTests(unittest.TestCase):
    def test_nice_low_is_kiss_only(self):
        for seed in range(15):
            self.assertTrue(all(k == "goblin_kiss" for _, k in simulate("nice_low", seed)[1]))

    def test_nice_medium_never_taunts(self):
        for seed in range(15):
            for _, k in simulate("nice_medium", seed)[1]:
                self.assertIn(k, E.FRIENDLY)

    def test_cheeky_uses_laughs_when_winning(self):
        laughs = sum(k in E.LAUGH for seed in range(10) for t, k in simulate("cheeky_max", seed)[1] if 70 < t < 110)
        self.assertGreater(laughs, 0)


class SafetyTests(unittest.TestCase):
    def base(self, **kw):
        d = dict(t_s=1.0, my_hp=dict(FULL), foe_hp=dict(FULL))
        d.update(kw)
        return E.StepState(**d)

    def test_never_when_play_likely_or_pending_or_defending(self):
        for kw in ({"act_prob": 0.5}, {"pending_plays": 1}, {"since_play_s": 0.3}, {"threats_near": 3}):
            eng = E.EmoteEngine("cheeky_max", rng=random.Random(1))
            self.assertIsNone(eng.step(self.base(**kw)), kw)

    def test_queued_reaction_waits_for_safe_moment(self):
        eng = E.EmoteEngine("cheeky_max", rng=random.Random(2))
        eng.step(self.base(act_prob=0.9))                 # match_start queued, unsafe
        self.assertIsNotNone(eng.step(self.base(t_s=1.5)))  # sent once safe

    def test_stale_reaction_dropped(self):
        eng = E.EmoteEngine("nice_low", rng=random.Random(2))
        eng.step(self.base(act_prob=0.9))
        self.assertIsNone(eng.step(self.base(t_s=9.0)))   # 8 s later: too late to say good luck

    def test_tower_taken_reaction(self):
        eng = E.EmoteEngine("cheeky_low", rng=random.Random(5))
        eng.step(self.base(t_s=20.0))
        eng.sent = [(20.0, "pig")]
        foe = dict(FULL); foe["left"] = 0.0
        k = eng.step(self.base(t_s=40.0, crowns_me=1, foe_hp=foe))
        self.assertIn(k, E.CHEEKY_RULES["took_tower"][1])


if __name__ == "__main__":
    unittest.main()
