"""Builds the opponent deck pool for Plan C training in crforge (deck_pool_planc.json).

Sources (the user's choice, 2026-12-16):
  author  the Plan C author's 505-deck pool (cr_ai/configs/deck_pool_mix.yaml), forms as given, Princess towers,
          weight = the author's usage weight;
  user    the user's 318-deck list (train_evolj/decks/opponent-towers.csv) exactly: cards, evo/hero, tower;
  losses  decks that beat v15 on Null's (agent/runs/*/match_*/result.json, opponent cards seen), weight = losses;
          the logs have no forms or towers: each card gets the form it most often has in the user's list
          (at most 2 evolutions and 1 hero, the most common first), Princess towers.
Every deck is checked in crforge itself (a reset with its cards, slot flags and tower) by check_deck_pool.py.

Usage (bridge .venv Python): python -I build_deck_pool.py <repo root> <tables dir> <out json>
"""
import collections
import csv
import glob
import json
import os
import sys

ROOT, TABLES, OUT = sys.argv[1:4]
AUTHOR = os.path.join(ROOT, "third_party_downloads/planc-entity-v2-106780410/source/"
                      "Attention-is-all-you-in-ClashRoyale-need-entity-v2-106780410/cr_ai/configs/deck_pool_mix.yaml")
USER_CSV = os.path.join(ROOT, "train_evolj/decks/opponent-towers.csv")
USER_JSON = [os.path.join(ROOT, "train_evolj/decks/opponent-pool-custom-towers.json"),
             os.path.join(ROOT, "train_evolj/decks/opponent-pool-custom.json")]
RUNS = os.path.join(ROOT, "Light_probev1/agent/runs/*/match_*/result.json")
TOWER = {"princess": "King_PrincessTowers", "cannoneer": "King_CannonTowers", "dagger_duchess": "King_KnifeTowers",
         "royal_chef": "King_ChefTowers"}


def read_yaml_decks(path):
    """The author's pool file, read without a YAML library (its layout is fixed: decks / cards / forms / weight)."""
    decks, cur, section = [], None, None
    for line in open(path, encoding="utf-8"):
        s = line.rstrip("\n")
        if s.startswith("- cards:"):
            cur = {"cards": [], "forms": {}, "weight": 1.0}
            decks.append(cur)
            section = "cards"
        elif cur is None:
            continue
        elif s.startswith("  forms:"):
            section = "forms"
            if s.strip().endswith("{}"):
                section = None
        elif s.startswith("  weight:"):
            cur["weight"] = float(s.split(":", 1)[1])
            section = None
        elif s.startswith("  ") and not s.startswith("    ") and not s.startswith("  - "):
            section = None
        elif section == "cards" and s.startswith("  - "):
            cur["cards"].append(s[4:].strip())
        elif section == "forms" and s.startswith("    "):
            k, v = s.strip().split(":")
            cur["forms"][k.strip()] = v.strip()
    return decks


def main():
    byid = {}
    for t in ("spells_characters", "spells_buildings", "spells_other"):
        d = json.load(open(os.path.join(TABLES, t + ".json"), encoding="utf-8"))
        for n, r in d["rows"].items():
            byid[d["id"] * 1000000 + r["index"]] = n
    names = set(byid.values())
    slug2id = {}
    for f in USER_JSON:
        for d in json.load(open(f, encoding="utf-8"))["decks"]:
            for k, i in zip(d["card_keys"], d["card_ids"]):
                slug2id[k.replace("-ev1", "").replace("-hero", "")] = i

    def by_display(n):
        s = n.lower().replace(".", "").replace(" ", "-")
        i = slug2id.get(s) or next((v for k, v in slug2id.items() if k.replace("-", "") == s.replace("-", "")), None)
        if i is None or i not in byid:
            raise KeyError(n)
        return byid[i]

    pool = []
    # author
    for d in read_yaml_decks(AUTHOR):
        assert len(d["cards"]) == 8 and all(c in names for c in d["cards"]), d
        pool.append(dict(src="author", cards=d["cards"], forms={k: v for k, v in d["forms"].items()},
                         tower="King_PrincessTowers", weight=d["weight"]))
    # user list
    form_count = collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(USER_CSV, encoding="utf-8-sig")):
        cards, forms = [], {}
        for i in range(1, 9):
            disp = r[f"card {i}"]
            base = disp.replace(" (Evo)", "").replace(" (Hero)", "")
            nm = by_display(base)
            cards.append(nm)
            fm = "evo" if disp.endswith("(Evo)") else "hero" if disp.endswith("(Hero)") else None
            if fm:
                forms[nm] = fm
            form_count[nm][fm or "base"] += 1
        pool.append(dict(src="user", cards=cards, forms=forms, tower=TOWER[r["tower"]], weight=1.0, user_row=int(r["#"])))
    # decks v15 lost to on Null's
    losses = collections.Counter()
    for f in glob.glob(RUNS):
        r = json.load(open(f, encoding="utf-8"))
        if r.get("won") is False and r.get("terminated"):
            oc = sorted(set(r.get("opponent_cards_observed") or []))
            if len(oc) == 8 and all(i in byid for i in oc):
                losses[tuple(sorted(byid[i] for i in oc))] += 1
    for cards, n in losses.items():
        ranked = sorted(cards, key=lambda c: -max(form_count[c]["evo"], form_count[c]["hero"]))
        forms, n_evo, n_hero = {}, 0, 0
        for c in ranked:
            fc = form_count[c]
            if fc["evo"] > fc["base"] and fc["evo"] >= fc["hero"] and n_evo < 2:
                forms[c] = "evo"
                n_evo += 1
            elif fc["hero"] > fc["base"] and n_hero < 1:
                forms[c] = "hero"
                n_hero += 1
        pool.append(dict(src="losses", cards=list(cards), forms=forms, tower="King_PrincessTowers", weight=float(n)))
    out = dict(
        note="Plan C opponent decks: author 505 + user's 318 list + decks v15 lost to on Null's. Pick a source by "
             "source_mix, then a deck by weight inside it (deck-PFSP tilts toward decks the model loses to).",
        source_mix={"author": 0.4, "user": 0.4, "losses": 0.2},
        decks=pool)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    c = collections.Counter(d["src"] for d in pool)
    diff = len({(tuple(sorted(d["cards"])), tuple(sorted(d["forms"].items())), d["tower"]) for d in pool})
    print(f"{len(pool)} decks {dict(c)}; {diff} different (cards+forms+tower); loss matches used {sum(losses.values())}")


if __name__ == "__main__":
    main()
