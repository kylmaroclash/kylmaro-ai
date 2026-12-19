"""Checks every deck of deck_pool_planc.json in crforge: each deck (its cards, evo/hero slots, tower) plays a full
level-16 battle against the user's Furnace deck with random legal plays on both sides. Reports decks crforge
refuses, battles that end in a fault or with something it does not model, cards never played, evolutions and
hero abilities seen, and unit names Plan C's unit list does not know (they would read as "unknown" to it).

Usage: python -I check_deck_pool.py <crforge python dir> <env install> <tables> <deck_pool_planc.json> <unit_vocab.json> <out json>
"""
import collections
import json
import sys

pydir, install, tables, pool_path, vocab_path, out_path = sys.argv[1:7]
sys.path.insert(0, pydir)
import numpy as np  # noqa: E402
from crforge_env import LadderConfig, SideSetup, VectorBattle  # noqa: E402

FURNACE = ["FirespiritHut", "ElectroWizard", "GiantSkeleton", "Assassin", "RageBarbarian", "BattleRam", "Heal", "Arrows"]
FURNACE_FORMS = {"FirespiritHut": "evo", "BattleRam": "evo", "ElectroWizard": "hero"}
CHUNK = 48


def main():
    pool = json.load(open(pool_path, encoding="utf-8"))["decks"]
    uv = json.load(open(vocab_path, encoding="utf-8"))
    uvoc = set(uv if isinstance(uv, list) else (uv.get("names") or uv.get("vocab") or uv))
    rng = np.random.default_rng(1)
    cfg = LadderConfig(arena="Arena_L", level=16, tower_level=16)
    report = []
    unknown_names = collections.Counter()
    with VectorBattle(CHUNK, 2, install=install, tables=tables, config=cfg) as v:
        s = v.schema
        E, H, FL = s.entity, s.header, s.flags
        voc = v.vocabulary

        def flags(cards, forms):
            return [(s.slot_evolution if forms.get(c) == "evo" else s.slot_hero if forms.get(c) == "hero" else 0)
                    for c in cards]

        for start in range(0, len(pool), CHUNK):
            part = pool[start:start + CHUNK]
            n = len(part)
            decks1 = [d["cards"] for d in part] + [part[0]["cards"]] * (CHUNK - n)
            slots1 = [flags(d["cards"], d["forms"]) for d in part] + [flags(part[0]["cards"], part[0]["forms"])] * (CHUNK - n)
            setup1 = [SideSetup(towers=d["tower"]) for d in part] + [SideSetup(towers=part[0]["tower"])] * (CHUNK - n)
            try:
                v.reset(list(range(start, start + CHUNK)), FURNACE, decks1, slots0=flags(FURNACE, FURNACE_FORMS),
                        slots1=slots1, setup0=SideSetup(towers="King_PrincessTowers"), setup1=setup1)
            except ValueError as e:
                # find the refused deck(s) one by one
                for j, d in enumerate(part):
                    try:
                        v.reset(list(range(CHUNK)), FURNACE, [d["cards"]] * CHUNK, slots0=flags(FURNACE, FURNACE_FORMS),
                                slots1=[flags(d["cards"], d["forms"])] * CHUNK, setup0=SideSetup(towers="King_PrincessTowers"),
                                setup1=SideSetup(towers=d["tower"]))
                    except ValueError as e2:
                        report.append(dict(i=start + j, src=d["src"], refused=str(e2)[:300]))
                print("chunk", start, "refused:", str(e)[:200], flush=True)
                continue
            played = [collections.Counter() for _ in range(CHUNK)]
            evolved = [0] * CHUNK
            abilities = [0] * CHUNK
            done = [False] * CHUNK
            info = [None] * CHUNK
            steps = 0
            while not all(done[:n]) and steps < 2000:
                obs, masks = v.observations, v.masks
                for i in range(CHUNK):
                    for q in (0, 1):
                        if done[i]:
                            v.actions[i, q] = s.wait
                            continue
                        m = masks[i, q]
                        open_ = np.flatnonzero(m)
                        open_ = open_[open_ > 0]
                        a = s.wait
                        if len(open_) and rng.random() < 0.12:
                            a = int(rng.choice(open_))
                        v.actions[i, q] = a
                        if q == 1 and a != s.wait:
                            o = obs[i, q]
                            if a >= s.first_ability:
                                abilities[i] += 1
                            else:
                                slot = (a - 1) // 576
                                card = voc[int(o[H["hand_card"][slot]])]
                                played[i][card] += 1
                                if int(o[H["hand_form"][slot]]) == 1:
                                    evolved[i] += 1
                        if q == 1 and steps % 20 == 0:
                            for r in s.entities(obs[i, q]):
                                if int(r[E["kind"]]) in (1, 3, 4):
                                    nm = voc[int(r[E["row"]])] if 0 <= int(r[E["row"]]) < len(voc) else "?"
                                    if nm not in uvoc and nm.split("_")[0] not in uvoc:
                                        unknown_names[nm] += 1
                v.step()
                steps += 1
                for i in range(n):
                    if not done[i] and v.dones[i]:
                        done[i] = True
                        info[i] = v.info(i)
            for j, d in enumerate(part):
                inf = info[j] or {}
                never = [c for c in d["cards"] if played[j][c] == 0]
                report.append(dict(i=start + j, src=d["src"], tower=d["tower"], finished=done[j], winner=inf.get("winner"),
                                   fault=inf.get("fault"), not_modelled=inf.get("not_modelled"), never_played=never,
                                   evolved_plays=evolved[j], abilities=abilities[j],
                                   evo_cards=sum(1 for f in d["forms"].values() if f == "evo"),
                                   hero_cards=sum(1 for f in d["forms"].values() if f == "hero")))
            print(f"chunk {start}: {sum(done[:n])}/{n} finished", flush=True)
    bad = [r for r in report if r.get("refused") or r.get("fault") or r.get("not_modelled") or not r.get("finished")]
    summary = dict(decks=len(pool), problems=len(bad), refused=sum(1 for r in report if r.get("refused")),
                   faults=sum(1 for r in report if r.get("fault")), not_modelled=sum(1 for r in report if r.get("not_modelled")),
                   unfinished=sum(1 for r in report if not r.get("refused") and not r.get("finished")),
                   evo_decks_without_evolved_play=sum(1 for r in report if r.get("evo_cards") and not r.get("evolved_plays")),
                   hero_decks_without_ability=sum(1 for r in report if r.get("hero_cards") and not r.get("abilities")),
                   unknown_unit_names=dict(unknown_names.most_common(40)))
    json.dump(dict(summary=summary, problems=bad, report=report), open(out_path, "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
