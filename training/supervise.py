"""Runs a long training from start to report without anybody at the computer (inside WSL).

  python -I supervise.py <config.json> <name> <hours> <start model> <start step> <start update> <its exam s77> <its exam s78>
- starts train.py and gate.py; if the run ends early it starts again for the hours left: from the newest checkpoint after a
  technical stop (a process died, stalled), from the best examined model after a quality stop rule. At most 30 starts.
- at the end: exams of the last model and of the averaged weights, then the finalists and the start model play 2000 fresh
  games each (new draws nobody was chosen on) and <out>/REPORT.txt says which model is best.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time

CONF, NAME, HOURS, M0, STEP0, UPD0, E77, E78 = sys.argv[1:9]
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(CONF))
RUNS, OUT = CFG["paths"]["runs"], CFG["gate"]["out"]
os.makedirs(OUT, exist_ok=True)
STATE = os.path.join(OUT, "state.json")
PY = sys.executable
BASE_STEP = 106780410


def say(*a):
    line = time.strftime("%m-%d %H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(OUT, "supervisor.log"), "a") as f:
        f.write(line + "\n")


def meta(path):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=True)
    return int(d["step"]) - BASE_STEP, int(d["update"])


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def train():
    t0, model, step, upd = time.time(), M0, int(STEP0), int(UPD0)
    for k in range(1, 31):
        left = float(HOURS) - (time.time() - t0) / 3600
        if left < 0.25:
            break
        name = NAME if k == 1 else f"{NAME}_r{k}"
        run = os.path.join(RUNS, name)
        env = dict(os.environ, LR_HOURS_DONE=str(float(HOURS) - left), GATE_SCALE=str(0.5 ** int(state().get("rollbacks", 0))))
        say(f"start {k}: {name} from {os.path.basename(model)} for {left:.2f} h")
        lf = open(os.path.join(OUT, f"train_{name}.log"), "a")
        tp = subprocess.Popen(["bash", os.path.join(HERE, "run_train.sh"), CONF, name, "--init-model", model, "--start-step", str(step),
                               "--start-update", str(upd), "--max-hours", f"{left:.4f}"], stdout=lf, stderr=subprocess.STDOUT, env=env)
        while tp.poll() is None and not os.path.exists(os.path.join(run, "code", "trainer", "gate.py")):
            time.sleep(2)
        gp = None
        if tp.poll() is None:
            gp = subprocess.Popen([PY, "-I", os.path.join(run, "code", "trainer", "gate.py"), run, STATE, CONF, M0, E77, E78],
                                  stdout=open(os.path.join(OUT, f"gate_{name}.log"), "a"), stderr=subprocess.STDOUT)
        tp.wait()
        stop = os.path.join(run, "STOPPED.txt")
        if not os.path.exists(stop) and os.path.isdir(run):
            open(stop, "w").write("the trainer died\n")
        why = open(stop).read().strip() if os.path.exists(stop) else "never started"
        say(f"{name} ended: {why[:300]}")
        if gp is not None:
            try:
                gp.wait(timeout=5400)                             # an exam in progress may finish
            except subprocess.TimeoutExpired:
                gp.terminate()
        if "normal end" in why:
            return run
        ms = sorted(glob.glob(os.path.join(run, "models", "planc_crforge_u*.pt")))
        quality = any(w in why for w in ("stop rule", "critic got worse", "more random", "losing to", "non-finite"))
        if quality or not ms:
            model = state().get("best", model) if quality else model
        else:
            model = ms[-1]
        if model != M0:
            step, upd = meta(model)
        else:
            step, upd = int(STEP0), int(UPD0)
        time.sleep(30)
    return run


def main():
    run = train()
    say("training over, final exams")
    sys.argv = ["gate.py", run, STATE, CONF, M0, E77, E78]
    sys.path.insert(0, HERE)
    import gate as G
    st = state()
    cands = {st.get("best", M0): (st.get("s77", E77), st.get("s78", E78))}
    last = sorted(glob.glob(os.path.join(RUNS, NAME + "*", "models", "*.pt")), key=os.path.getmtime)[-1:]
    ema = sorted(glob.glob(os.path.join(RUNS, NAME + "*", "ema", "*.pt")), key=os.path.getmtime)[-1:]
    jobs = [(m, tag) for m, tag in zip(last + ema, ["last", "average"]) if m not in cands]

    def both(m, tag, s1, s2):                                     # two exams at once, one per card
        res = {}

        def go(s, gpu):
            try:
                res[s] = exam_on(m, f"final_{tag}_s{s}", s, gpu)
            except Exception as e:                                # noqa: BLE001
                say("exam problem", tag, s, repr(e)[:300])
        th = [threading.Thread(target=go, args=(s1, 1)), threading.Thread(target=go, args=(s2, 0))]
        [t.start() for t in th]
        [t.join() for t in th]
        return (res[s1], res[s2]) if len(res) == 2 else None

    def exam_on(m, tag, s, gpu, live=False):
        out = os.path.join(OUT, tag + ".json")
        cmd = ["bash", CFG["gate"]["run_exam"], CFG["gate"]["live_config"] if live else CFG["gate"]["exam_config"], m, out, "--seed", str(s),
               "--workers", str(CFG["gate"]["workers"]), "--battles", str(CFG["gate"]["battles"])]
        cmd += CFG["gate"].get("exam_extra", [])
        if live:
            cmd += ["--set", CFG["gate"]["live_set"]]
        with open(os.path.join(OUT, tag + ".log"), "w") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, EXAM_GPU=str(gpu)), check=True)
        return out

    for m, tag in jobs:
        r = both(m, tag, 77, 78)
        if r:
            cands[m] = r
            say(f"{tag} {os.path.basename(m)}: {G.rate(*r):.3f}")
    # finalists: the two best on the known draws, against fresh draws
    order = sorted((m for m in cands if m != M0), key=lambda m: -G.rate(*cands[m]))[:2]
    fresh = {}
    for k, m in enumerate([M0] + order):
        r = both(m, f"fresh{k}", 79, 80)
        if r:
            fresh[m] = r
    lines = [f"start model {M0}"]
    live = {}
    for k, m in enumerate([M0] + order):
        try:
            live[m] = [exam_on(m, f"fresh{k}_live_s{s}", s, 1, live=True) for s in (79, 80)]
        except Exception as e:                                    # noqa: BLE001
            say("live-deck exam problem", repr(e)[:300])
    for m in fresh:
        d = G.compare(fresh[M0], fresh[m]) if M0 in fresh else (0, 0, 0)
        lines.append(f"{m}\n   fresh 2000 games: {G.rate(*fresh[m]):.3f} | vs start {d[0]:+.3f} (95% {d[1]:+.3f} .. {d[2]:+.3f})"
                     + (f" | decks that beat us live: {G.rate(*live[m]):.3f}" if m in live else "") + f" | earlier exams {G.rate(*cands.get(m, (E77, E78))):.3f}")
    if fresh:
        lines.append("BEST on fresh games: " + max(fresh, key=lambda m: G.rate(*fresh[m])))
    open(os.path.join(OUT, "REPORT.txt"), "w").write("\n".join(lines) + "\n")
    say("DONE\n" + "\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:                                    # noqa: BLE001
        say("SUPERVISOR FAILED", repr(e)[:500])
        raise
    finally:
        open(os.path.join(OUT, "SUPERVISOR_ENDED"), "w").close()
