"""Keeps a training run honest: every few hours the newest checkpoint sits the frozen exam (the same 1000 games the
original, u120, u280 sat, then 1000 more with the second draw when it matters) and the exam on the decks that beat us
live. Better than the best so far: it becomes the best. Clearly worse (2000 games, whole 95% interval below 0): the
trainer goes back to the best model and halves its step size (control.json).

  python -I gate.py <run folder> <state.json> <config.json> <best model> <its exam s77> <its exam s78>
state.json carries the best model over restarts of the run. Runs on the workers' card (GPU 2).
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

RUN, STATE, CONF, M0, E77, E78 = sys.argv[1:7]
CFG = json.load(open(CONF))
G = CFG["gate"]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = G["out"]
os.makedirs(OUT, exist_ok=True)


def say(*a):
    line = time.strftime("%m-%d %H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(OUT, "gate.log"), "a") as f:
        f.write(line + "\n")


def exam(model, tag, seed, live=False):
    out = os.path.join(OUT, f"{tag}.json")
    if not os.path.exists(out):
        cmd = ["bash", G["run_exam"], G["live_config"] if live else G["exam_config"], model, out + ".part", "--seed", str(seed),
               "--workers", str(G["workers"]), "--battles", str(G["battles"])]
        cmd += G.get("exam_extra", [])
        if live:
            cmd += ["--set", G["live_set"]]
        with open(os.path.join(OUT, f"{tag}.log"), "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc or not os.path.exists(out + ".part"):
            raise RuntimeError(f"exam {tag} failed (code {rc}), see {tag}.log")
        os.replace(out + ".part", out)
    return out


def games(p, off=0):
    return {(g["entry"] + off, g["cand_seat"]): 0.5 * (g["result"] + 1) for g in json.load(open(p))["games"] if g["result"] is not None}


def rate(*ps):
    v = [x for p in ps for x in games(p).values()]
    return float(np.mean(v))


def compare(a, b):
    """B - A over the same games (files pairwise): mean, 95% interval (bootstrap over side-swapped pairs)."""
    ga, gb = {}, {}
    for i, (pa, pb) in enumerate(zip(a, b)):
        ga.update(games(pa, 10000 * i))
        gb.update(games(pb, 10000 * i))
    per = {}
    for k in ga:
        if k in gb:
            per.setdefault(k[0], []).append(gb[k] - ga[k])
    x = np.array([np.mean(v) for v in per.values()])
    r = np.random.default_rng(0)
    bt = [x[r.integers(0, len(x), len(x))].mean() for _ in range(4000)]
    return float(x.mean()), float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))


def save(st):
    json.dump(st, open(STATE + ".tmp", "w"), indent=1)
    os.replace(STATE + ".tmp", STATE)


def main():
    if os.path.exists(STATE):
        st = json.load(open(STATE))
    else:
        st = dict(best=M0, s77=E77, s78=E78, start=M0, start_s77=E77, start_s78=E78, history=[], started=time.time(), last_exam=time.time(), rollbacks=0)
        save(st)
        say(f"start model {os.path.basename(M0)}: {rate(E77, E78):.3f} over 2000 exam games")
    while not os.path.exists(os.path.join(RUN, "STOPPED.txt")):
        if time.time() - st["last_exam"] < 3600 * float(G["hours"]):
            time.sleep(20)
            continue
        ms = sorted(glob.glob(os.path.join(RUN, "models", "planc_crforge_u*[0-9].pt")))
        if not ms or ms[-1] == st.get("last_model"):
            time.sleep(60)
            continue
        m, tag = ms[-1], os.path.basename(RUN) + "_" + os.path.basename(ms[-1])[:-3].replace("planc_crforge_", "")
        try:
            t0 = time.time()
            a = exam(m, tag + "_s77", 77)
            d, lo, hi = compare([st["s77"]], [a])
            b = None
            if d > 0.0 or d < -0.02:                                  # could be a new best, or a real drop: 1000 more games
                b = exam(m, tag + "_s78", 78)
                d, lo, hi = compare([st["s77"], st["s78"]], [a, b])
            lv = rate(exam(m, tag + "_live", 77, live=True))
            ds, los, his = compare([st["start_s77"], st["start_s78"]][: 1 + (b is not None)], [a, b][: 1 + (b is not None)])
            verdict = "kept"
            if b is not None and d > 0.0:
                verdict = "NEW BEST"
                st.update(best=m, s77=a, s78=b)
            elif b is not None and hi < 0.0:
                verdict = "WORSE: rolled back"
                st["rollbacks"] += 1
                json.dump(dict(id=int(time.time()), model=st["best"], lr_scale=0.5, why=f"{os.path.basename(m)} {d:+.3f} ({lo:+.3f}..{hi:+.3f}) vs best"),
                          open(os.path.join(RUN, "control.json.tmp"), "w"))
                os.replace(os.path.join(RUN, "control.json.tmp"), os.path.join(RUN, "control.json"))
            st["history"].append(dict(model=m, games=1000 * (1 + (b is not None)), win_rate=rate(*[x for x in (a, b) if x]), live_decks=lv,
                                      vs_best=[d, lo, hi], vs_start=[ds, los, his], verdict=verdict, hours=(time.time() - st["started"]) / 3600))
            say(f"{os.path.basename(m)}: {st['history'][-1]['win_rate']:.3f} over {st['history'][-1]['games']} | vs best {d:+.3f} ({lo:+.3f}..{hi:+.3f}) "
                f"| vs start {ds:+.3f} ({los:+.3f}..{his:+.3f}) | live-loss decks {lv:.3f} | {verdict} | exam took {(time.time() - t0) / 60:.0f} min")
        except Exception as e:                                        # noqa: BLE001  (an exam problem must not stop training)
            say("exam problem, training goes on:", repr(e)[:400])
        st["last_exam"], st["last_model"] = time.time(), m
        save(st)
    say("run stopped, gate ends")


if __name__ == "__main__":
    main()
