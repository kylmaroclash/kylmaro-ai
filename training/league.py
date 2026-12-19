"""Opponents (the Plan C author's league, cr_ai/train/league.py, adapted).

  - who plays the other seat: the current policy (self-play) with probability opponents["self"] (0.8), else a
    frozen snapshot chosen by PFSP, weight (1 - win rate vs it)^2 (decayed counts, 50% prior). The original
    Plan C is a permanent snapshot; a new snapshot every snapshot_every_steps, at most max_snapshots kept.
  - which deck the other seat plays: a source (author / user / losses, by source_mix), then a deck by its weight;
    deck PFSP (lambda = deck_pfsp, author 0.5): half by that base chance, half tilted to decks the model loses to.
  - our seat: always the user's Furnace deck; seat (bottom/top) drawn 50/50 every match.
The learner owns League (stats) and writes league.json each update; actors read it and draw episodes.
"""
import json
import os

import numpy as np

from frames import FURNACE, FURNACE_FORMS


def load_pool(path, equal=False):
    """-> decks, base chance per deck. equal=True: every deck the same base chance (user's choice 2026-12-17);
    otherwise the pool file's source_mix x deck weight."""
    d = json.load(open(path, encoding="utf-8"))
    decks = d["decks"]
    if equal:
        return decks, np.full(len(decks), 1.0 / len(decks))
    mix = d["source_mix"]
    base = np.zeros(len(decks))
    for src, share in mix.items():
        idx = [i for i, x in enumerate(decks) if x["src"] == src]
        w = np.array([decks[i]["weight"] for i in idx], float)
        base[idx] = share * w / w.sum()
    return decks, base / base.sum()


class League:
    def __init__(self, cfg, run_dir, pool_path, orig_path, state=None):
        self.cfg, self.run = cfg, run_dir
        self.decks, self.base = load_pool(pool_path, equal=bool(cfg.get("equal_decks", False)))
        n = len(self.decks)
        st = state or {}
        # permanent opponents: the original, plus the models listed in the config ("anchors": id -> file)
        self.snaps = st.get("snaps") or ([dict(id="orig", path=orig_path, step=0, kind="orig")]
                                         + [dict(id=k, path=v, step=0, kind="anchor") for k, v in (cfg.get("anchors") or {}).items()])
        self.hist = st.get("hist") or {s["id"]: [0.0, 0.0] for s in self.snaps}   # id -> [decayed wins (draw = 0.5), decayed games]
        self.deck_w = np.asarray(st.get("deck_w") or np.zeros(n))
        self.deck_n = np.asarray(st.get("deck_n") or np.zeros(n))
        self.last_snap_step = int(st.get("last_snap_step", 0))

    def state(self):
        return dict(snaps=self.snaps, hist=self.hist, deck_w=self.deck_w.tolist(), deck_n=self.deck_n.tolist(),
                    last_snap_step=self.last_snap_step)

    def winrate(self, sid):
        w, g = self.hist.get(sid, [0.0, 0.0])
        return (w + 1.0) / (g + 2.0)

    def hist_weights(self):
        ws = np.array([(1.0 - self.winrate(s["id"])) ** 2 + 1e-3 for s in self.snaps])
        return ws / ws.sum()

    def deck_probs(self):
        lam = float(self.cfg["deck_pfsp"])
        mean = (self.deck_w.sum() + 1.0) / (self.deck_n.sum() + 2.0)
        k = 5.0                                                        # shrink each deck's rate toward the mean
        wr = (self.deck_w + k * mean) / (self.deck_n + k)
        tilt = self.base * ((1.0 - wr) ** 2 + 0.05)
        p = (1 - lam) * self.base + lam * tilt / tilt.sum()
        return p / p.sum()

    def update(self, episodes):
        d = float(self.cfg["stat_decay"])
        for e in episodes:
            r = e.get("result")
            if r is None:
                continue
            score = 0.5 * (r + 1.0)                                    # win 1, draw 0.5, loss 0
            if e["opp"] != "cur":
                hw = self.hist.setdefault(e["opp"], [0.0, 0.0])
                hw[0] = hw[0] * d + score
                hw[1] = hw[1] * d + 1.0
            i = e["deck"]
            self.deck_w[i] = self.deck_w[i] * d + score
            self.deck_n[i] = self.deck_n[i] * d + 1.0

    def maybe_snapshot(self, step, path):
        """Add the model file just saved as a snapshot when snapshot_every_steps have passed."""
        if step - self.last_snap_step < int(self.cfg["snapshot_every_steps"]):
            return False
        sid = "u%d" % step
        self.snaps.append(dict(id=sid, path=path, step=int(step), kind="main"))
        self.hist[sid] = [0.0, 0.0]
        self.last_snap_step = step
        mains = [s for s in self.snaps if s["kind"] == "main"]
        while len(mains) > int(self.cfg["max_snapshots"]) - 1:
            old = mains.pop(0)
            self.snaps = [s for s in self.snaps if s["id"] != old["id"]]
        return True

    def publish(self):
        d = dict(opponents=self.cfg["opponents"], hist=[dict(id=s["id"], path=s["path"], w=float(w))
                                                         for s, w in zip(self.snaps, self.hist_weights())],
                 deck_probs=self.deck_probs().tolist())
        p = os.path.join(self.run, "league.json")
        json.dump(d, open(p + ".tmp", "w"))
        os.replace(p + ".tmp", p)

    def summary(self):
        return {s["id"]: round(self.winrate(s["id"]), 3) for s in self.snaps}


class DeckRotation:
    """Every deck the same number of games (user, 2026-12-17): one global sequence of rounds, each round a fresh
    shuffle of all decks; actor k takes positions k, k+A, k+2A, ... so all actors together walk the rounds in order
    and no deck is played again before every deck has had its turn (up to the actors' small drift)."""

    def __init__(self, n_decks, n_actors, aid, seed):
        self.n, self.A, self.aid, self.seed = int(n_decks), int(n_actors), int(aid), int(seed)
        self.j = 0
        self._perm = {}

    def next(self):
        g = self.aid + self.j * self.A
        self.j += 1
        r, i = divmod(g, self.n)
        if r not in self._perm:
            self._perm = {r: np.random.default_rng(self.seed * 100003 + r).permutation(self.n)}
        return int(self._perm[r][i])


def draw_episode(rng, league_pub, decks, rotation=None):
    """-> spec for one training match (read by actors from league.json)."""
    agent = int(rng.integers(2))
    opp = "cur"
    if rng.random() >= float(league_pub["opponents"]["self"]) and league_pub["hist"]:
        ws = np.array([h["w"] for h in league_pub["hist"]])
        opp = league_pub["hist"][int(rng.choice(len(ws), p=ws / ws.sum()))]["id"]
    if rotation is not None:
        di = rotation.next()
    else:
        p = np.asarray(league_pub["deck_probs"])
        di = int(rng.choice(len(p), p=p / p.sum()))
    dk = decks[di]
    side = [None, None]
    side[agent] = (list(FURNACE), dict(FURNACE_FORMS), "King_PrincessTowers")
    side[1 - agent] = (list(dk["cards"]), dict(dk["forms"]), dk["tower"])
    return dict(agent=agent, opp=opp, deck=di, decks=[side[0][0], side[1][0]], forms=[side[0][1], side[1][1]],
                towers=[side[0][2], side[1][2]])
