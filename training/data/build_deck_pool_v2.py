"""deck_pool_v2.json = the 2026-12-16 pool (same decks, same order) + decks that beat our Plan C on Null's since then.
The old pool stays as it is: the frozen exam list is tied to it. New decks carry the real evo / hero forms the live
reader recorded (result.json: opponent_deck); tower Princess (the reader does not report it). Each different deck once.

  python -I build_deck_pool_v2.py <repo root> <tables dir> <out pool json> <out exam list json>
"""
import collections
import glob
import hashlib
import json
import os
import sys

import numpy as np

ROOT, TABLES, OUT, EXAM = sys.argv[1:5]
OLD = os.path.join(ROOT, "train_planc/data/deck_pool_planc.json")
if os.path.exists(OUT) or os.path.exists(EXAM):
    sys.exit("output exists, not overwriting")
old = json.load(open(OLD, encoding="utf-8"))
byid = {}
for t in ("spells_characters", "spells_buildings", "spells_other"):
    d = json.load(open(os.path.join(TABLES, t + ".json"), encoding="utf-8"))
    for n, r in d["rows"].items():
        byid[d["id"] * 1000000 + r["index"]] = n
key = lambda d: (tuple(sorted(d["cards"])), tuple(sorted(d["forms"].items())))  # noqa: E731
have = {key(d) for d in old["decks"]}
cut = os.path.getmtime(OLD)
new, n_loss, known = collections.OrderedDict(), 0, 0
for f in sorted(glob.glob(os.path.join(ROOT, "Light_probev1/agent/runs/*/match_*/result.json")), key=os.path.getmtime):
    if os.path.getmtime(f) <= cut:
        continue
    r = json.load(open(f, encoding="utf-8"))
    od = r.get("opponent_deck") or {}
    if r.get("won") is not False or not r.get("terminated") or len(set(od.get("cards") or [])) != 8:
        continue
    n_loss += 1
    assert all(i in byid for i in od["cards"]), od
    cards = [byid[i] for i in od["cards"]]
    forms = {c: {1: "evo", 2: "hero"}[x] for c, x in zip(cards, od["forms"]) if x}
    d = dict(src="live_loss", cards=cards, forms=forms, tower="King_PrincessTowers", weight=1.0)
    if key(d) in have:
        known += 1
    elif key(d) in new:
        new[key(d)]["weight"] += 1.0
    else:
        new[key(d)] = d
decks = old["decks"] + list(new.values())
json.dump(dict(note="2026-12-16 pool + decks that beat our Plan C live on Null's (src live_loss, real forms).",
               source_mix=old["source_mix"], decks=decks), open(OUT, "w", encoding="utf-8"), indent=1)
sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
rng = np.random.default_rng(20261218)
first = len(old["decks"])
# 12 different starts per new deck, each played from both sides
entries = [dict(deck=first + i, seed=int(rng.integers(1, 2**31 - 1))) for _ in range(12) for i in range(len(new))]
json.dump(dict(note="Frozen exam on the decks that beat our Plan C live (2026-12-17/18). Never edit. Each entry is played twice, sides swapped.",
               pool_sha=sha, entries=entries), open(EXAM, "w"), indent=1)
print(f"losses {n_loss}: {known} with decks already in the pool, {len(new)} new decks; pool {first} -> {len(decks)}; exam {len(entries) * 2} games")
for d in new.values():
    print(int(d["weight"]), [c + ("*" + d["forms"][c] if c in d["forms"] else "") for c in d["cards"]])
