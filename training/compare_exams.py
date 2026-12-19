"""Compare two exams run on the same frozen list (same games: deck, seed, side): is B better than A?

  python -I compare_exams.py <exam A.json> <exam B.json>
Prints both win rates, the game-by-game difference B - A with a bootstrap 95% interval over list entries
(each entry = the side-swapped pair), and the verdict against the bar (B at least +5 points, interval above 0).
"""
import json
import sys

import numpy as np

a, b = (json.load(open(p)) for p in sys.argv[1:3])
for k in ("set", "rule", "mirror"):
    if a["summary"][k] != b["summary"][k]:
        sys.exit(f"not comparable: {k} differs ({a['summary'][k]} vs {b['summary'][k]})")
key = lambda r: (r["entry"], r["cand_seat"])  # noqa: E731
ga = {key(r): r for r in a["games"]}
gb = {key(r): r for r in b["games"]}
common = sorted(k for k in ga if k in gb and ga[k]["result"] is not None and gb[k]["result"] is not None)
sc = lambda r: 0.5 * (r["result"] + 1)  # noqa: E731
entries = sorted({k[0] for k in common})
per = np.array([np.mean([sc(gb[k]) - sc(ga[k]) for k in common if k[0] == e]) for e in entries])
rng = np.random.default_rng(0)
boot = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(5000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
wa = np.mean([sc(ga[k]) for k in common])
wb = np.mean([sc(gb[k]) for k in common])
print(f"games compared: {len(common)} ({len(entries)} side-swapped pairs)")
print(f"A {a['summary']['candidate']}: {wa:.3f}")
print(f"B {b['summary']['candidate']}: {wb:.3f}")
print(f"B - A = {wb - wa:+.3f}  (95% interval {lo:+.3f} .. {hi:+.3f})")
print("verdict:", "B BETTER (passes the +5 point bar)" if (wb - wa >= 0.05 and lo > 0) else
      "B worse" if hi < 0 else "no clear difference")
