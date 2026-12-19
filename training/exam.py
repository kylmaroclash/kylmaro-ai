"""Exam: a candidate Plan C (playing the user's Furnace deck) against a fixed examiner (default: the original
Plan C) over a frozen list of opponent decks and battle seeds. Every list entry is played twice, the candidate
at the bottom then at the top (paired, side-swapped: the author's method, cr_ai/tools/gauntlet.py), so two
models examined on the same list can be compared game by game (compare_exams.py).

  python -I exam.py <config.json> <candidate.pt> <out.json> [--examiner X.pt] [--set data/exam_set_v1.json]
                    [--rule live|sample] [--mirror] [--workers 8] [--battles 16] [--limit N]

--rule live    both sides move as the live app does (play-or-wait drawn, then best card and best tile)  [default]
--rule sample  both sides draw card and tile from the model (what PPO trains)
--mirror       the examiner plays the Furnace deck too (head-to-head mirror) instead of the exam decks
Runs in WSL on GPU card 2 (ROCR_VISIBLE_DEVICES=1 set by run_exam.sh).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("candidate")
ap.add_argument("out")
ap.add_argument("--examiner", default=None)
ap.add_argument("--set", default=None)
ap.add_argument("--rule", default="live", choices=["live", "sample"])
ap.add_argument("--mirror", action="store_true")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--battles", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--seed", type=int, default=77, help="move-draw randomness only (battle seeds come from the list)")
args = ap.parse_args()
CFG = json.load(open(args.config))
HERE = os.path.dirname(os.path.abspath(__file__))
CFG["paths"].setdefault("trainer", HERE)
CFG["paths"].setdefault("work", CFG["paths"]["work_src"])
CFG["paths"].setdefault("agent", os.path.join(CFG["paths"]["light_probe"], "agent"))
CFG["paths"].setdefault("deck_pool", os.path.join(HERE, CFG["paths"]["deck_pool_rel"]))
for _p in ("work", "trainer", "crforge_python", "agent"):
    sys.path.insert(0, CFG["paths"][_p])


def make_set(path, n_entries=500, seed=12345):
    """The frozen exam list: n_entries opponent decks drawn from the pool by its base chances, each with a seed."""
    import numpy as np
    from league import load_pool
    decks, base = load_pool(CFG["paths"]["deck_pool"])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(decks), size=n_entries, p=base)
    seeds = rng.integers(1, 2 ** 31 - 1, size=n_entries)
    d = dict(note="Frozen Plan C exam list: never edit (results stay comparable). Each entry is played twice, sides swapped.",
             pool_sha=_sha(CFG["paths"]["deck_pool"]), entries=[dict(deck=int(i), seed=int(s)) for i, s in zip(idx, seeds)])
    json.dump(d, open(path, "w"), indent=1)
    return d


def _sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _checkpoints(tv):
    """The candidate's value near 30 s, 90 s, 150 s (ticks 600 / 1800 / 3000) and at its last decision."""
    out = []
    for t in (600, 1800, 3000):
        near = [x for x in tv if x[0] <= t]
        if near and t - near[-1][0] < 50:
            out.append((t, near[-1][1]))
    if tv:
        out.append(("last", tv[-1][1]))
    return out


def _auc(scores, wins):
    """Chance that a won game has a higher value than a lost one (0.5 = no idea, 1 = perfect)."""
    import numpy as np
    s, w = np.asarray(scores), np.asarray(wins)
    pos, neg = s[w], s[~w]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def worker(wid, games, q):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np
    import torch
    from types import SimpleNamespace
    import planc_model as PM
    from frames import FURNACE, FURNACE_FORMS, SimPlanCSession, ability_costs, skip_unused_raster, unit_aliases
    from league import load_pool
    from rollout import Battle, Group, Runner, outcome
    skip_unused_raster()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed * 1000 + wid)
    dev = torch.device("cuda")
    loaded, cand = PM.load(args.candidate, dev)
    exam = PM.load(args.examiner or CFG["paths"]["orig_model"], dev)[1]
    tables = CFG["paths"]["tables"]
    costs = ability_costs(tables)
    SimPlanCSession.aliases = unit_aliases(tables, SimPlanCSession(loaded, owner=0).uvoc)
    decks, _ = load_pool(CFG["paths"]["deck_pool"])
    E = min(args.battles, len(games))
    battles = [Battle(CFG["paths"]["crforge_install"], tables, int(CFG["level"]), loaded, costs) for _ in range(E)]
    H = cand.H
    runner = Runner(battles, dev, {"cand": Group("cand", cand, 2 * E, H, dev, args.rule),
                                   "exam": Group("exam", exam, 2 * E, H, dev, args.rule)})
    todo = list(games)
    cur = [None] * E
    vals = [None] * E

    def start(b):
        if not todo:
            battles[b].active = False
            return False
        g = todo.pop(0)
        cs = g["cand_seat"]
        if args.mirror:
            opp = (list(FURNACE), dict(FURNACE_FORMS), "King_PrincessTowers")
        else:
            dk = decks[g["deck"]]
            opp = (list(dk["cards"]), dict(dk["forms"]), dk["tower"])
        side = [None, None]
        side[cs] = (list(FURNACE), dict(FURNACE_FORMS), "King_PrincessTowers")
        side[1 - cs] = opp
        spec = SimpleNamespace(decks=[side[0][0], side[1][0]], forms=[side[0][1], side[1][1]], towers=[side[0][2], side[1][2]])
        battles[b].start(g["seed"], spec)
        runner.reset_stream_states(b)
        runner.ctrl[2 * b + cs] = "cand"
        runner.ctrl[2 * b + 1 - cs] = "exam"
        runner.record[2 * b + cs] = True                   # only to read the candidate's value (win prediction)
        runner.record[2 * b + 1 - cs] = False
        cur[b] = g
        vals[b] = []
        return True

    for b in range(E):
        start(b)
    while any(bt.active for bt in battles):
        recs, ended = runner.step()
        for sid, rec in recs.items():
            vals[sid // 2].append((battles[sid // 2].n_steps * 5, rec["value"]))
        for b, info in ended:
            bt, g = battles[b], cur[b]
            cs = g["cand_seat"]
            q.put(dict(g, result=outcome(info, cs, bt.s), winner=info.get("winner"),
                       crowns=[info.get("crowns_0"), info.get("crowns_1")], ticks=info.get("tick"), fault=info.get("fault_kind"),
                       cand_plays=bt.stats["plays"][cs], cand_abilities=bt.stats["abilities"][cs],
                       cand_evolved=bt.stats["evolved"][cs], refused=sum(bt.stats["refused"]), refused_log=bt.refused_log,
                       values={str(t): round(v, 4) for t, v in _checkpoints(vals[b])},
                       info={k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in info.items()}))
            start(b)
    q.put(None)


def main():
    set_path = args.set or os.path.join(HERE, "data", "exam_set_v1.json")
    if not os.path.exists(set_path):
        make_set(set_path)
    es = json.load(open(set_path))
    if es.get("pool_sha") != _sha(CFG["paths"]["deck_pool"]):
        sys.exit("the deck pool changed since the exam list was made: results would not be comparable")
    entries = es["entries"][: args.limit or None]
    games = []
    for k, e in enumerate(entries):
        for cs in (0, 1):
            games.append(dict(entry=k, deck=e["deck"], seed=e["seed"], cand_seat=cs))
    W = max(1, min(args.workers, len(games)))
    parts = [games[i::W] for i in range(W)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(i, parts[i], q)) for i in range(W)]
    t0 = time.time()
    for p in ps:
        p.start()
    results, done_w = [], 0
    while done_w < W:
        r = q.get()
        if r is None:
            done_w += 1
            continue
        results.append(r)
        if len(results) % 100 == 0:
            print(f"{len(results)}/{len(games)} games, {time.time() - t0:.0f} s", flush=True)
    for p in ps:
        p.join()
    import numpy as np
    res = [r["result"] for r in results if r["result"] is not None]
    score = [0.5 * (x + 1) for x in res]
    n = len(score)
    wr = float(np.mean(score)) if n else float("nan")
    se = float(np.std(score) / np.sqrt(n)) if n else float("nan")
    from league import load_pool
    decks, _ = load_pool(CFG["paths"]["deck_pool"])
    by_src = {}
    for r in results:
        if r["result"] is None:
            continue
        src = "mirror" if args.mirror else decks[r["deck"]]["src"]
        by_src.setdefault(src, []).append(0.5 * (r["result"] + 1))
    summary = dict(seed=args.seed, candidate=args.candidate, examiner=args.examiner or CFG["paths"]["orig_model"], rule=args.rule,
                   mirror=args.mirror, set=set_path, games=len(results), scored=n, win_rate=round(wr, 4),
                   ci95=[round(wr - 1.96 * se, 4), round(wr + 1.96 * se, 4)],
                   wins=sum(1 for x in res if x > 0), losses=sum(1 for x in res if x < 0), draws=sum(1 for x in res if x == 0),
                   faults=sum(1 for r in results if r["fault"]), refused=sum(r["refused"] for r in results),
                   by_source={k: [round(float(np.mean(v)), 4), len(v)] for k, v in by_src.items()},
                   seat_win_rate={cs: round(float(np.mean([0.5 * (r["result"] + 1) for r in results if r["cand_seat"] == cs and r["result"] is not None])), 4) for cs in (0, 1)},
                   cand_plays=round(float(np.mean([r["cand_plays"] for r in results])), 1),
                   cand_abilities=sum(r["cand_abilities"] for r in results),
                   cand_evolved=round(float(np.mean([r["cand_evolved"] for r in results])), 2),
                   value_auc={t: _auc([r["values"][t] for r in results if t in r["values"] and r["result"] not in (None, 0.0)],
                                      [r["result"] > 0 for r in results if t in r["values"] and r["result"] not in (None, 0.0)])
                              for t in ("600", "1800", "3000", "last")},
                   match_s=round(float(np.mean([r["ticks"] for r in results if r["ticks"]])) / 20, 1) if results else None,
                   short_matches=sum(1 for r in results if r["ticks"] and r["ticks"] < 1800),
                   minutes=round((time.time() - t0) / 60, 1))
    json.dump(dict(summary=summary, games=sorted(results, key=lambda r: (r["entry"], r["cand_seat"]))), open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
