"""Actor process: plays training battles and writes segments of T decisions for the learner.

  python -I actor_main.py <run dir> <actor id>
Reads <run>/config.json, <shm>/league.json and the newest <shm>/weights/current.pt (between segments).
Writes <shm>/segments/a<id>_<n>.npz + .episodes.json (temp name, then renamed); waits while it has
actor.max_pending unread segments. Stops when <shm>/STOP exists (shm = /dev/shm/planc_<run name>).

A segment holds, for every recorded decision (our seat, and the other seat when it is the current policy too):
the model's input, the move (card option 0 wait / 1-4 hand / 5+ ability, tile), its log-probability under the
policy that made it, the value, the frozen reference's log-probabilities (KL anchor), the game's legal tiles of
played cards, the reward (win +1 / loss -1 / draw 0 on the match's last decision; -0.0005 per decision at full
elixir), done / cut flags, the loss weight (our seat 1, the other seat ppo.self_opp_weight), and the LSTM state at
the start of every training sequence: a sequence starts at the segment start, at a match start, and every seq_len
decisions of a match. The decision after the segment's last one gives the bootstrap values (and is the next
segment's first).
"""
import json
import os
import sys
import time
from types import SimpleNamespace

RUN, AID = sys.argv[1], int(sys.argv[2])
CFG = json.load(open(os.path.join(RUN, "config.json")))
for _p in ("work", "trainer", "crforge_python", "agent"):
    sys.path.insert(0, CFG["paths"][_p])
SHM = CFG["paths"]["shm"]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import planc_model as PM  # noqa: E402
from frames import SimPlanCSession, ability_costs, skip_unused_raster, unit_aliases  # noqa: E402
from league import DeckRotation, draw_episode, load_pool  # noqa: E402
from rollout import Battle, Group, Runner, outcome  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[actor {AID}]", *a, flush=True)


def stopped():
    return os.path.exists(os.path.join(SHM, "STOP"))


class Weights:
    def __init__(self, net):
        self.net, self.version, self.mtime = net, -1, 0.0
        self.path = os.path.join(SHM, "weights", "current.pt")

    def refresh(self):
        try:
            mt = os.path.getmtime(self.path)
        except OSError:
            return False
        if mt == self.mtime:
            return False
        for _ in range(10):
            try:
                d = torch.load(self.path, map_location="cpu", weights_only=True)
                break
            except Exception:                                  # noqa: BLE001  (file being replaced)
                time.sleep(0.2)
        else:
            return False
        self.net.load_state_dict(d["model"], strict=True)
        self.version, self.mtime = int(d["version"]), mt
        return True


class Segment:
    def __init__(self, T, S):
        self.T, self.S = T, S
        z = lambda dt: np.zeros((T, S), dt)  # noqa: E731
        self.valid, self.done, self.trunc = z(bool), z(bool), z(bool)
        self.rew, self.value, self.logp, self.lw = z(np.float32), z(np.float32), z(np.float32), z(np.float32)
        self.sel = z(np.int16)
        self.cell = np.full((T, S), -1, np.int16)
        self.obs = None
        self.card_lp = self.ref_card_lp = None
        self.h0, self.c0, self.legal, self.refp = {}, {}, {}, {}
        self.episodes = []

    def store(self, t, recs, lw_of, ep_step, L):
        if self.obs is None and recs:
            r0 = next(iter(recs.values()))
            self.obs = {k: np.zeros((self.T, self.S) + v.shape, v.dtype) for k, v in r0["obs"].items()}
            n = r0["card_lp"].shape[0]
            self.card_lp = np.zeros((self.T, self.S, n), np.float32)
            self.ref_card_lp = np.zeros((self.T, self.S, n), np.float32)
        for sid, r in recs.items():
            self.valid[t, sid] = True
            for k, v in r["obs"].items():
                self.obs[k][t, sid] = v
            self.sel[t, sid], self.cell[t, sid] = r["sel"], r["cell"]
            self.logp[t, sid], self.value[t, sid] = r["logp"], r["value"]
            self.rew[t, sid] += r["rew"]
            self.lw[t, sid] = lw_of(sid)
            self.card_lp[t, sid] = r["card_lp"]
            if r["ref_card_lp"] is not None:
                self.ref_card_lp[t, sid] = r["ref_card_lp"]
            if r["legal"] is not None:
                self.legal[(t, sid)] = np.packbits(r["legal"])
                if r["ref_place_lp"] is not None:
                    self.refp[(t, sid)] = r["ref_place_lp"]
            if t == 0 or ep_step[sid] % L == 0 or not self.valid[t - 1, sid] or self.done[t - 1, sid]:
                self.h0[(t, sid)] = r["h"].astype(np.float32)
                self.c0[(t, sid)] = r["c"].astype(np.float32)
            ep_step[sid] += 1

    def write(self, seg_dir, aid, n, version, last_v, last_ok):
        out = dict(valid=self.valid, done=self.done, trunc=self.trunc, rew=self.rew, value=self.value, logp=self.logp,
                   sel=self.sel, cell=self.cell, lw=self.lw, last_value=last_v, last_valid=last_ok,
                   version=np.int64(version))
        for name, dct, width, dt in (("h0", self.h0, None, np.float32), ("c0", self.c0, None, np.float32),
                                     ("legal", self.legal, 72, np.uint8), ("refp", self.refp, 576, np.float16)):
            keys = sorted(dct)
            out[name + "_idx"] = np.array(keys, np.int64).reshape(-1, 2)
            if keys:
                out[name] = np.stack([dct[k] for k in keys]).astype(dt)
            else:
                out[name] = np.zeros((0, width or 1), dt)
        if self.obs is not None:
            out["card_lp"], out["ref_card_lp"] = self.card_lp, self.ref_card_lp
            n_ent = int(max(1, (self.obs["ent_num"][..., 0] > 0).sum(-1).max()))
            for k, v in self.obs.items():
                out["obs_" + k] = v[:, :, :n_ent] if k in ("ent_id", "ent_num", "ent_ext") else v
        base = f"a{aid}_{n:06d}"
        with open(os.path.join(seg_dir, base + ".episodes.json"), "w") as f:
            json.dump(self.episodes, f, default=str)
        tmp = os.path.join(seg_dir, "." + base + ".npz")
        np.savez(tmp, **out)
        os.replace(tmp, os.path.join(seg_dir, base + ".npz"))


def main():
    torch.manual_seed(1000 + AID)
    torch.set_num_threads(1)
    skip_unused_raster()
    rng = np.random.default_rng(int(CFG["seed"]) * 1000 + AID)
    dev = torch.device(CFG["actor_device"])
    A, P = CFG["actor"], CFG["ppo"]
    orig = CFG["paths"]["orig_model"]
    loaded, cur = PM.load(orig, dev)
    H = cur.H
    ref = PM.load(CFG["paths"].get("ref_model") or orig, dev)[1] if float(P["kl_ref"]) > 0 else None
    w = Weights(cur)
    while not w.refresh():
        if stopped():
            return
        log("waiting for weights")
        time.sleep(2)
    tables = CFG["paths"]["tables"]
    costs = ability_costs(tables)
    decks, _ = load_pool(CFG["paths"]["deck_pool"])
    SimPlanCSession.aliases = unit_aliases(tables, SimPlanCSession(loaded, owner=0).uvoc)
    E = int(A["battles"])
    S = 2 * E
    battles = [Battle(CFG["paths"]["crforge_install"], tables, int(CFG["level"]), loaded, costs) for _ in range(E)]
    groups = {"cur": Group("cur", cur, S, H, dev, "sample")}
    runner = Runner(battles, dev, groups, ref=Group("ref", ref, S, H, dev, "sample") if ref is not None else None)
    state = SimpleNamespace(league=json.load(open(os.path.join(SHM, "league.json"))))
    lw = np.zeros(S, np.float32)

    def ensure_hist(hid):
        if hid not in groups:
            path = next(h["path"] for h in state.league["hist"] if h["id"] == hid)
            groups[hid] = Group(hid, PM.load(path, dev)[1], S, H, dev, "sample")
            log("loaded snapshot", hid)

    rotation = (DeckRotation(len(decks), int(A["n_actors"]), AID, int(CFG["seed"]))
                if CFG["league"].get("deck_rotation") else None)

    # One old version at a time per worker: every version needs its own pass through the card, and one-match passes cost
    # as much as full ones. The version is drawn with the league's own chances (PFSP) and serves hold_matches matches,
    # then a new draw; over the run and all workers the mix of opponents stays the same.
    held = SimpleNamespace(id=None, n=0)

    def start(b):
        spec = draw_episode(rng, state.league, decks, rotation)
        if spec["opp"] != "cur":
            if CFG["actor"].get("one_snapshot", False):
                if held.id is None or held.n >= int(CFG["actor"].get("hold_matches", 12)):
                    held.id, held.n = spec["opp"], 0
                held.n += 1
                spec["opp"] = held.id
                used = {bt.spec.opp for k, bt in enumerate(battles) if k != b and bt.active} | {"cur", held.id}
                for gid in [g for g in groups if g not in used]:
                    del groups[gid]                            # free the card's memory
            ensure_hist(spec["opp"])
        battles[b].start(int(rng.integers(0, 2 ** 31 - 1)), SimpleNamespace(**spec))
        runner.reset_stream_states(b)
        a = spec["agent"]
        for q in (0, 1):
            sid = 2 * b + q
            runner.ctrl[sid] = "cur" if (q == a or spec["opp"] == "cur") else spec["opp"]
            runner.record[sid] = runner.ctrl[sid] == "cur"
            lw[sid] = 1.0 if q == a else float(P["self_opp_weight"])
        battles[b].t0 = time.time()
        battles[b].version0 = w.version

    for b in range(E):
        start(b)
    seg_dir = os.path.join(SHM, "segments")
    os.makedirs(seg_dir, exist_ok=True)
    T, L = int(A["segment_steps"]), int(P["seq_len"])
    ep_step = np.zeros(S, np.int64)
    seg, t, n_seg = Segment(T, S), 0, 0
    version = w.version
    t_rate, n_dec = time.time(), 0
    polite, busy = os.environ.get("PLANC_POLITE") == "1", os.path.join(SHM, "LEARNING")
    while not stopped():
        while polite and os.path.exists(busy) and not stopped():      # shares the learner's card: learning goes first
            time.sleep(0.05)
        recs, ended = runner.step()
        n_dec += len(recs)
        if t == T:
            last_v, last_ok = np.zeros(S, np.float32), np.zeros(S, bool)
            for sid, r in recs.items():
                last_v[sid], last_ok[sid] = r["value"], True
            seg.write(seg_dir, AID, n_seg, version, last_v, last_ok)
            n_seg += 1
            if n_seg % 5 == 0:
                el = time.time() - t_rate
                log(f"segment {n_seg}: {n_dec / el:.0f} recorded decisions/s, weights v{w.version}")
                t_rate, n_dec = time.time(), 0
            while len([f for f in os.listdir(seg_dir) if f.startswith(f"a{AID}_") and f.endswith(".npz")]) >= int(A["max_pending"]):
                if stopped():
                    return
                time.sleep(0.25)
            w.refresh()
            try:
                state.league = json.load(open(os.path.join(SHM, "league.json")))
            except Exception:                          # noqa: BLE001  (being replaced)
                pass
            seg, t = Segment(T, S), 0
            version = w.version
        seg.store(t, recs, lambda sid: lw[sid], ep_step, L)
        for b, info in ended:
            bt = battles[b]
            a = bt.spec.agent
            for q in (0, 1):
                sid = 2 * b + q
                if seg.valid[t, sid]:
                    seg.done[t, sid] = True
                    res = outcome(info, q, bt.s)
                    if res is None:
                        seg.trunc[t, sid] = True
                    else:
                        seg.rew[t, sid] += res
                ep_step[sid] = 0
            seg.episodes.append(dict(opp=bt.spec.opp, deck=bt.spec.deck, agent=a, result=outcome(info, a, bt.s),
                                     winner=info.get("winner"), crowns=[info.get("crowns_0"), info.get("crowns_1")],
                                     ticks=info.get("tick"), fault=info.get("fault_kind"), decisions=bt.n_steps,
                                     plays=bt.stats["plays"][a], abilities=bt.stats["abilities"][a],
                                     evolved=bt.stats["evolved"][a], refused=sum(bt.stats["refused"]),
                                     overflow=bt.stats["overflow"][a], version=bt.version0, wall=round(time.time() - bt.t0, 1)))
            start(b)
        t += 1
    log("stopped")


if __name__ == "__main__":
    main()
