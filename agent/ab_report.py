"""Clean A/B test of the defense assist and pre-select (the bridge alternates both, see kylmaro_bridge.py).

Defense assist: on in odd matches.  Pre-select: on, on, off, off...  Together every mix gets a quarter of
the matches, so each one is compared with the other held half on, half off.  Only matches from the fixed
bridge (bridge_rev) with the same model and the same deck count; by default the model + deck with the most
matches.

    python ab_report.py                 # most played model + deck
    python ab_report.py --all-decks     # same model, any deck (weaker test)
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
MIN_REV = "2026-12-15b"


def load() -> list[dict]:
    out = []
    for res in sorted(RUNS.glob("*/match_*/result.json")):
        try:
            r = json.loads(res.read_text())
        except Exception:
            continue
        if str(r.get("bridge_rev", "")) < MIN_REV or r.get("won") is None:
            continue
        d = res.with_name("defense.json")
        r["_def"] = json.loads(d.read_text()) if d.exists() else {}
        r["_key"] = (r.get("checkpoint"), tuple(r.get("deck") or ()), tuple(r.get("deck_forms") or ()))
        out.append(r)
    return out


def line(name: str, g: list[dict]) -> tuple[int, float]:
    if not g:
        print(f"  {name}: no matches yet")
        return 0, 0.0
    n, w = len(g), sum(1 for r in g if r["won"])
    p = w / n
    lost = sum(r["_def"].get("tower_hp_lost", 0) for r in g) / n
    fail = sum(r.get("failed_plays", 0) for r in g) / max(1, sum(r.get("plays", 0) for r in g))
    print(f"  {name}: {n:3d} matches, win rate {100 * p:3.0f}% (+/-{100 * 1.96 * math.sqrt(p * (1 - p) / n):.0f}), "
          f"tower HP lost {lost:.0f}/match, failed plays {100 * fail:.1f}%")
    return n, p


def compare(title: str, field: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    n1, p1 = line("ON ", [r for r in rows if r.get(field)])
    n0, p0 = line("OFF", [r for r in rows if not r.get(field)])
    if n1 and n0:
        se = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0) or 1e-9
        diff = p1 - p0
        verdict = ("helps" if diff > 0 else "hurts") if abs(diff) > 1.96 * se else "no clear difference yet"
        print(f"  difference {100 * diff:+.0f} points: {verdict}"
              + ("" if min(n1, n0) >= 50 else f" (only {min(n1, n0)} matches on the smaller side, aim for 50)"))


rows = load()
if not rows:
    print("No matches from the fixed bridge yet. Play some with the same model and deck.")
    sys.exit()
if "--all-decks" in sys.argv:
    top = Counter(r["checkpoint"] for r in rows).most_common(1)[0][0]
    rows = [r for r in rows if r["checkpoint"] == top]
    print(f"Model {top}, any deck: {len(rows)} matches")
else:
    key, _ = Counter(r["_key"] for r in rows).most_common(1)[0]
    others = len(rows) - sum(1 for r in rows if r["_key"] == key)
    rows = [r for r in rows if r["_key"] == key]
    print(f"Model {key[0]}, deck {list(key[1])}: {len(rows)} matches"
          + (f" ({others} other matches with another model or deck left out)" if others else ""))
compare("Defense assist", "defend_assist", rows)
forced = [r.get("defend_forced", 0) for r in rows if r.get("defend_assist")]
if forced:
    print(f"  stepped in {sum(forced) / len(forced):.1f} times per ON match")
compare("Pre-select", "preselect", rows)
