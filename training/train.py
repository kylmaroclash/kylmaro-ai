"""Plan C training in crforge: learner (this process, GPU card 1) + actor processes (GPU card 2).

  ROCR_VISIBLE_DEVICES=0 python -I train.py <config.json> <run name> [--max-updates N] [--max-hours H]

  - the run folder <runs>/<name> must not exist (never overwrites a run); the code the run uses is copied into
    <run>/code first, so editing the repository during a run changes nothing in it;
  - the original Plan C file is only read; models are written as new numbered files <run>/models/*.pt (the live
    app can load them like the original);
  - segments, weights and league.json pass through /dev/shm/planc_<name>;
  - stop rules (config "stop") end the run on a sign of trouble: non-finite numbers, the policy moving too fast
    (approx_kl / clipfrac), the critic failing (explained variance), entropy blowing up, losing to the original,
    refused moves, faults. Every stop writes its reason to <run>/STOPPED.txt.
"""
import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("name")
ap.add_argument("--max-updates", type=int, default=0)
ap.add_argument("--max-hours", type=float, default=0.0)
ap.add_argument("--actors", type=int, default=-1)
ap.add_argument("--init-model", default=None, help="continue from this saved model (KL anchor and league 'orig' stay the original)")
ap.add_argument("--start-step", type=int, default=0, help="steps already trained (critic warm-up and lr schedule continue)")
ap.add_argument("--start-update", type=int, default=0)
args = ap.parse_args()
BASE = json.load(open(args.config))
RUN = os.path.join(BASE["paths"]["runs"], args.name)
if os.path.exists(RUN):
    sys.exit(f"run folder exists, refusing to overwrite: {RUN}")
SHM = f"/dev/shm/planc_{args.name}"
if os.path.exists(SHM):
    shutil.rmtree(SHM)


def snapshot_code(dst):
    """Copy everything the run imports into <run>/code."""
    ign = shutil.ignore_patterns("__pycache__", "runs", "*.log", "*.bak*", "*.pt", "webview", "ui")
    src_lp = BASE["paths"]["light_probe"]
    for sub in ("agent", "cr_ai", "native_runner"):
        shutil.copytree(os.path.join(src_lp, sub), os.path.join(dst, "Light_probev1", sub), ignore=ign)
    shutil.copytree(BASE["paths"]["trainer_src"], os.path.join(dst, "trainer"),
                    ignore=shutil.ignore_patterns("__pycache__", "runs", "runs_*", ".git", "*.pt", "*.npz"))
    os.makedirs(os.path.join(dst, "work"), exist_ok=True)
    shutil.copy(os.path.join(BASE["paths"]["work_src"], "planc_rocm_fix.py"), os.path.join(dst, "work"))


os.makedirs(os.path.join(RUN, "models"))
os.makedirs(os.path.join(RUN, "logs"))
snapshot_code(os.path.join(RUN, "code"))
CFG = json.loads(json.dumps(BASE))
CFG["paths"].update(agent=os.path.join(RUN, "code/Light_probev1/agent"), trainer=os.path.join(RUN, "code/trainer"),
                    work=os.path.join(RUN, "code/work"), shm=SHM,
                    deck_pool=os.path.join(RUN, "code/trainer", BASE["paths"]["deck_pool_rel"]))
CFG["run"] = dict(name=args.name, started=time.strftime("%Y-%m-%d %H:%M:%S"), max_updates=args.max_updates,
                  max_hours=args.max_hours, init_model=args.init_model, start_step=args.start_step, start_update=args.start_update)
if args.actors >= 0:
    CFG["actor"]["n_actors"] = args.actors
json.dump(CFG, open(os.path.join(RUN, "config.json"), "w"), indent=1)
for _p in ("work", "trainer", "crforge_python", "agent"):
    sys.path.insert(0, CFG["paths"][_p])
os.makedirs(os.path.join(SHM, "segments"))
os.makedirs(os.path.join(SHM, "weights"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import planc_model as PM  # noqa: E402
from learner import Learner, load_segments  # noqa: E402
from league import League  # noqa: E402

LOG = open(os.path.join(RUN, "train_log.jsonl"), "a")


def say(*a):
    line = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(RUN, "logs", "learner.log"), "a") as f:
        f.write(line + "\n")


def write_weights(net, version):
    p = os.path.join(SHM, "weights", "current.pt")
    torch.save(dict(model={k: v.detach().cpu() for k, v in net.state_dict().items()}, version=int(version)), p + ".tmp")
    os.replace(p + ".tmp", p)


def main():
    torch.manual_seed(int(CFG["seed"]))
    dev = torch.device("cuda")
    orig = CFG["paths"]["orig_model"]
    raw = PM.raw_checkpoint(orig)
    base_cfg, base_step = raw["cfg"], int(raw.get("step", 0))
    import hashlib
    base_sha = hashlib.sha256(open(orig, "rb").read()).hexdigest()
    loaded, net = PM.load(args.init_model or orig, dev)
    learner = Learner(CFG, net, dev)
    learner.step, learner.update = int(args.start_step), int(args.start_update)
    if args.init_model:
        say(f"continuing from {args.init_model} (step {learner.step}, update {learner.update})")
    league = League(CFG["league"], SHM, CFG["paths"]["deck_pool"], orig)
    league.last_snap_step = learner.step
    league.publish()
    version, min_version = 0, 0
    write_weights(net, version)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}      # running average of the weights (saved next to checkpoints)
    ema_d = float(CFG["ppo"].get("ema_decay", 0.98))
    ctl_path, ctl_seen, gate_scale = os.path.join(RUN, "control.json"), 0, float(os.environ.get("GATE_SCALE", "1"))
    lr_end = float(CFG["ppo"].get("lr_end_scale", 1.0))                     # lr falls in a line to lr * this at max_hours
    say(f"run {args.name}: original {os.path.basename(orig)} sha {base_sha[:12]} step {base_step}; "
        f"{CFG['actor']['n_actors']} actors x {CFG['actor']['battles']} battles")
    env = dict(os.environ, HSA_ENABLE_DXG_DETECTION="1", ROCR_VISIBLE_DEVICES=str(CFG["actor_gpu"]), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    actors = []
    for k in range(int(CFG["actor"]["n_actors"])):
        lf = open(os.path.join(RUN, "logs", f"actor_{k}.log"), "a")
        gpus = CFG.get("actor_gpus") or [CFG["actor_gpu"]]                # card of each worker, in turn
        env = dict(env, ROCR_VISIBLE_DEVICES=str(gpus[k % len(gpus)]),
                   PLANC_POLITE="1" if str(gpus[k % len(gpus)]) == os.environ.get("ROCR_VISIBLE_DEVICES", "0") else "0")
        actors.append(subprocess.Popen([sys.executable, "-I", os.path.join(CFG["paths"]["trainer"], "actor_main.py"), RUN, str(k)],
                                       env=env, stdout=lf, stderr=subprocess.STDOUT, cwd="/tmp"))
    seg_dir = os.path.join(SHM, "segments")
    st = CFG["stop"]
    t_start = time.time()
    lr_h0, lr_total = float(os.environ.get("LR_HOURS_DONE", "0")), float(CFG["ppo"].get("lr_hours_total", 0.0) or args.max_hours or 1e9)
    hist = dict(kl=0, clip=0)
    post = []                                                      # update logs after warm-up
    tot = dict(refused=0, plays=0, skipped=0)
    ev_ref = ent_ref = None
    recent = []                                                    # recent episodes for win rates
    orig_games = []                                                # the last N games against the frozen original
    stop_reason = None
    try:
        while stop_reason is None:
            if any(a.poll() is not None for a in actors):
                stop_reason = "an actor process exited: " + str([a.returncode for a in actors])
                break
            # the exam gate (gate.py) may order a return to the best model so far
            if os.path.exists(ctl_path):
                try:
                    ctl = json.load(open(ctl_path))
                except ValueError:
                    ctl = {}
                if int(ctl.get("id", 0)) > ctl_seen:
                    ctl_seen = int(ctl["id"])
                    sd = PM.raw_checkpoint(ctl["model"])["model"]
                    net.load_state_dict({k: v.to(dev) for k, v in sd.items()}, strict=True)
                    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    learner.reset_optimizer()
                    gate_scale *= float(ctl["lr_scale"])
                    version += 1
                    min_version = version                              # matches played by the dropped weights are not learned from
                    write_weights(net, version)
                    say(f"GATE: back to {os.path.basename(ctl['model'])}, lr scale now {gate_scale} ({ctl.get('why')})")
            frac = min(1.0, (lr_h0 + (time.time() - t_start) / 3600) / lr_total)
            learner.lr_scale = gate_scale * (1.0 - (1.0 - lr_end) * frac)
            # gather one batch
            t_wait = time.time()
            files, steps = [], 0
            t_last_new = time.time()
            while steps < int(CFG["ppo"]["batch_steps"]):
                if time.time() - t_last_new > float(st.get("stall_minutes", 15)) * 60:
                    break
                have = sorted(glob.glob(os.path.join(seg_dir, "a*.npz")), key=os.path.getmtime)
                new = [f for f in have if f not in files]
                if not new:
                    if any(a.poll() is not None for a in actors):
                        break
                    time.sleep(0.2)
                    continue
                t_last_new = time.time()
                for f in new:
                    with np.load(f) as z:
                        if int(z["version"]) < min_version:
                            z.close()
                            for g in (f, f[:-4] + ".episodes.json"):
                                if os.path.exists(g):
                                    os.remove(g)
                            continue
                        steps += int(z["valid"].sum())
                    files.append(f)
                    if steps >= int(CFG["ppo"]["batch_steps"]):
                        break
            if steps < int(CFG["ppo"]["batch_steps"]):
                if time.time() - t_last_new > float(st.get("stall_minutes", 15)) * 60:
                    stop_reason = f"no data from the actors for {st.get('stall_minutes', 15)} minutes (stalled)"
                    break
                continue
            t_wait = time.time() - t_wait
            first_batch = (learner.update == int(args.start_update))
            D = load_segments(files)
            episodes = []
            for f in files:
                ej = f[:-4] + ".episodes.json"
                if os.path.exists(ej):
                    episodes += json.load(open(ej))
                    os.remove(ej)
                if learner.update - int(args.start_update) == int(CFG.get("keep_batch_at", -1)) or (first_batch and CFG.get("keep_first_batch")):
                    os.makedirs(os.path.join(RUN, "debug"), exist_ok=True)
                    shutil.copy(f, os.path.join(RUN, "debug", os.path.basename(f)))
                os.remove(f)
            league.update(episodes)
            with open(os.path.join(RUN, "episodes.jsonl"), "a") as ef:         # every match of the run, for audits
                for e in episodes:
                    ef.write(json.dumps(dict(e, update=learner.update)) + "\n")
            if first_batch and CFG.get("check_first_batch", True):
                from learner import check_logp
                chk = check_logp(learner, D)
                say("first-batch check (learner recomputes what the actors recorded):", json.dumps(chk))
                json.dump(chk, open(os.path.join(RUN, "first_batch_check.json"), "w"), indent=1)
                os.makedirs(os.path.join(RUN, "debug"), exist_ok=True)
                np.savez(os.path.join(RUN, "debug", "first_batch_meta.npz"), n=len(files))
                if (chk["logp_max"] > float(CFG["stop"].get("first_batch_logp_tol", 0.01))
                        or chk["logp_mean"] > float(CFG["stop"].get("first_batch_logp_mean_tol", 1e-4))
                        or chk["value_max"] > float(CFG["stop"].get("first_batch_value_tol", 0.01))):
                    stop_reason = "first-batch check failed: " + json.dumps(chk)
                    break
            t0 = time.time()
            busy = os.path.join(SHM, "LEARNING")                        # workers on this card pause while it exists
            open(busy, "w").close()
            try:
                logs = learner.train_on(D)
            finally:
                os.remove(busy)
            t_train = time.time() - t0
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    if v.is_floating_point():
                        ema[k].lerp_(v, 1.0 - ema_d)
            version += 1
            write_weights(net, version)
            # episode statistics
            recent = (recent + episodes)[-int(st["winrate_window"]):]
            orig_games = (orig_games + [e for e in episodes if e["opp"] == "orig" and e["result"] is not None])[-int(st.get("orig_window", 300)):]
            res = lambda eps, f: [e["result"] for e in eps if e["result"] is not None and f(e)]  # noqa: E731
            def wr(xs):
                return round(float(np.mean([0.5 * (x + 1) for x in xs])), 3) if xs else None
            n_ep = len(episodes)
            logs.update(update=learner.update, step=learner.step, version=version, wall=round(time.time() - t_start),
                        t_wait=round(t_wait, 1), t_train=round(t_train, 1), episodes=n_ep,
                        lag=float(version - 1 - np.mean(D["versions"])),
                        wr_self=wr(res(episodes, lambda e: e["opp"] == "cur")),
                        wr_hist=wr(res(episodes, lambda e: e["opp"] != "cur")),
                        wr_orig_recent=wr([e["result"] for e in orig_games]),
                        n_orig_recent=len(orig_games),
                        faults=sum(1 for e in episodes if e["fault"]), refused=sum(e["refused"] for e in episodes),
                        plays_per_match=round(float(np.mean([e["plays"] for e in episodes])), 1) if n_ep else None,
                        ability_uses=sum(e["abilities"] for e in episodes),
                        evolved_per_match=round(float(np.mean([e["evolved"] for e in episodes])), 2) if n_ep else None,
                        match_s=round(float(np.mean([e["ticks"] for e in episodes])) / 20, 1) if n_ep else None,
                        league=league.summary())
            LOG.write(json.dumps(logs) + "\n")
            LOG.flush()
            say(f"u{learner.update} step {learner.step} v{version} | wait {t_wait:.0f}s train {t_train:.0f}s | "
                f"{'WARMUP ' if logs['warmup'] else ''}vf {logs.get('vf', 0):.4f} ev {logs['explained_var']:.3f} "
                f"kl {logs.get('approx_kl', 0):.5f} clip {logs.get('clipfrac', 0):.3f} ent {logs.get('ent_card', 0):.3f}/{logs.get('ent_place', 0):.3f} "
                f"klref {logs.get('kl_ref_card', 0):.5f} ab_p {logs.get('ab_p', 0):.4f} | eps {n_ep} wr self {logs['wr_self']} hist {logs['wr_hist']} "
                f"orig {logs['wr_orig_recent']} ({logs['n_orig_recent']}) | plays {logs['plays_per_match']} evo {logs['evolved_per_match']} "
                f"ab {logs['ability_uses']} faults {logs['faults']} refused {logs['refused']} lag {logs['lag']:.2f}")
            # models
            if learner.update % int(CFG["save_every_updates"]) == 0:
                path = os.path.join(RUN, "models", f"planc_crforge_u{learner.update:05d}.pt")
                sha = PM.save_model(path, net.state_dict(), base_cfg, base_step + learner.step, learner.update, base_sha,
                                    note=f"run {args.name}, update {learner.update}, crforge steps {learner.step}")
                say(f"saved {os.path.basename(path)} sha {sha[:12]}")
                os.makedirs(os.path.join(RUN, "ema"), exist_ok=True)
                PM.save_model(os.path.join(RUN, "ema", f"ema_u{learner.update:05d}.pt"), ema, base_cfg, base_step + learner.step, learner.update,
                              base_sha, note=f"run {args.name}, average of the weights up to update {learner.update}")
                league.maybe_snapshot(learner.step, path)
            league.publish()
            # stop rules
            vals = [v for k, v in logs.items() if isinstance(v, float)]
            tot["skipped"] += int(logs.get("nonfinite_grad", 0))
            if not all(np.isfinite(vals)) or tot["skipped"] > int(st.get("max_skipped_steps", 0)):
                stop_reason = "non-finite loss, gradient or statistic"
            if logs["faults"] > st["max_faults_per_update"]:
                stop_reason = f"crforge faults: {logs['faults']}"
            tot["refused"] += logs["refused"]
            tot["plays"] += sum(e["plays"] for e in episodes)
            if tot["refused"] >= 20 and tot["refused"] > st["max_refused_frac"] * tot["plays"]:
                stop_reason = f"moves the game refused: {tot['refused']} of {tot['plays']} plays this run"
            if not logs["warmup"]:
                post.append(logs)
                if len(post) == 5:
                    ev_ref = float(np.mean([d["explained_var"] for d in post]))
                    ent_ref = float(np.mean([d["ent_card"] for d in post]))
                    say(f"reference (mean of the first 5 updates after warm-up): explained variance {ev_ref:.3f}, card entropy {ent_ref:.4f}")
                hist["kl"] = hist["kl"] + 1 if logs["approx_kl"] > st["approx_kl"] else 0
                hist["clip"] = hist["clip"] + 1 if logs["clipfrac"] > st["clipfrac"] else 0
                for k in ("kl", "clip"):
                    if hist[k] >= 3:
                        stop_reason = f"stop rule '{k}' 3 updates in a row: {logs}"
                if ev_ref is not None and len(post) >= 15:            # trends: mean of the last 10 updates
                    ev10 = float(np.mean([d["explained_var"] for d in post[-10:]]))
                    ent10 = float(np.mean([d["ent_card"] for d in post[-10:]]))
                    if ev10 < ev_ref - st["ev_drop"]:
                        stop_reason = f"critic got worse: explained variance mean {ev10:.3f} vs {ev_ref:.3f} at the start"
                    if ent10 > ent_ref * st["entropy_rise"]:
                        stop_reason = f"policy got more random: card entropy mean {ent10:.4f} vs {ent_ref:.4f} at the start"
                if logs["n_orig_recent"] >= st["orig_min_games"] and logs["wr_orig_recent"] < st["orig_min_winrate"]:
                    stop_reason = f"losing to the original: {logs['wr_orig_recent']} over {logs['n_orig_recent']} games"
            if args.max_updates and learner.update >= args.max_updates:
                stop_reason = f"max updates {args.max_updates} reached (normal end)"
            if args.max_hours and time.time() - t_start > 3600 * args.max_hours:
                stop_reason = f"max hours {args.max_hours} reached (normal end)"
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    except Exception as e:                                             # noqa: BLE001  (the supervisor starts again)
        import traceback
        traceback.print_exc()
        stop_reason = ("crash: " + repr(e))[:400]
    finally:
        open(os.path.join(SHM, "STOP"), "w").close()
        path = os.path.join(RUN, "models", f"planc_crforge_u{learner.update:05d}_final.pt")
        if learner.update > 0 and not os.path.exists(path):
            PM.save_model(path, net.state_dict(), base_cfg, base_step + learner.step, learner.update, base_sha,
                          note=f"run {args.name}, final, update {learner.update}")
        with open(os.path.join(RUN, "STOPPED.txt"), "w") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {stop_reason}\n")
        say("STOP:", stop_reason)
        for a in actors:
            try:
                a.wait(timeout=60)
            except subprocess.TimeoutExpired:
                a.send_signal(signal.SIGTERM)


if __name__ == "__main__":
    main()
