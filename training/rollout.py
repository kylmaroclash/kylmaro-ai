"""Battles for training and exams: crforge battles, the bridge's encoder, batched Plan C networks.

One crforge VectorBattle of size 1 per battle (crforge resets a vector all at once; one each lets every battle
start its next match, with a new opponent deck, the moment it ends). Each seat of each battle is a "stream":
  - a controller ("cur" = the policy being trained, "hist:<id>" = a frozen snapshot, "exam"/"cand" in exams);
  - its own SimPlanCSession (the live encoder state: opponent tracker, forms, plays, abilities);
  - its LSTM state for its controller's network (and for the frozen reference when the KL anchor is on).

Move rules:
  sample  card option and tile both drawn from the model's distribution (temperature 1): what PPO trains;
  live    the live app's rule (planc_adapter.PlanCSession): play-or-wait drawn with the model's own chance of
          playing, then its best-rated card/ability and its best legal tile.
Legal tiles are the game's own (crforge's mask, as the live app uses the reader's).
"""
import collections
from types import SimpleNamespace

import numpy as np
import torch

import planc_model as PM
from crforge_env import LadderConfig, SideSetup, VectorBattle  # noqa: E402
from frames import FURNACE, FURNACE_FORMS, Seat, SimPlanCSession, slot_flags  # noqa: E402

OVERFLOW_PENALTY = 0.0005          # author's reward: per step at full elixir (10)


class Battle:
    """One crforge battle and its two seats' encoders."""

    def __init__(self, install, tables, level, loaded, ab_cost):
        self.v = VectorBattle(1, 2, install=install, tables=tables,
                              config=LadderConfig(arena="Arena_L", level=level, tower_level=level))
        self.v.set_autoreset(False)
        self.s = self.v.schema
        self.loaded, self.ab_cost = loaded, ab_cost
        self.spec = None
        self.active = False

    def start(self, seed, spec):
        """spec: decks/forms/towers per seat, controllers per seat, plus whatever the caller wants back."""
        s = self.s
        self.v.reset([int(seed)], spec.decks[0], spec.decks[1],
                     slots0=slot_flags(s, spec.decks[0], spec.forms[0]), slots1=slot_flags(s, spec.decks[1], spec.forms[1]),
                     setup0=SideSetup(towers=spec.towers[0]), setup1=SideSetup(towers=spec.towers[1]))
        self.spec = spec
        self.seed = int(seed)
        self.sess = [SimPlanCSession(self.loaded, owner=q) for q in (0, 1)]
        self.seats = [Seat(self.v, q, self.ab_cost, self.sess[q].uvoc) for q in (0, 1)]
        for q in (0, 1):
            self.sess[q].start_episode(SimpleNamespace(tick=0))
        self.active = True
        self.n_steps = 0
        self.stats = dict(plays=[0, 0], abilities=[0, 0], evolved=[0, 0], refused=[0, 0], overflow=[0, 0])
        self.refused_log = []

    def close(self):
        self.v.close()


def sample_rows(lp):
    """Gumbel-max draw from log-probs [B, n] (GPU)."""
    u = torch.rand_like(lp).clamp_(1e-10, 1.0 - 1e-7)
    g = -torch.log(-torch.log(u))
    return (lp + g).argmax(1)


def live_rule_card(lp):
    """planc_adapter.PlanCSession._pick_card on a batch: play with the model's chance of playing, then its best."""
    p_act = 1.0 - lp[:, 0].exp()
    go = torch.rand_like(p_act) < p_act
    best = 1 + lp[:, 1:].argmax(1)
    return torch.where(go, best, torch.zeros_like(best))


class Group:
    """A network and the LSTM states of the streams it controls."""

    def __init__(self, name, net, n_streams, H, device, rule):
        self.name, self.net, self.rule = name, net, rule
        self.h = torch.zeros(n_streams, H, device=device)
        self.c = torch.zeros(n_streams, H, device=device)

    def reset(self, sid):
        self.h[sid] = 0
        self.c[sid] = 0


class Runner:
    """Steps many battles together. Streams are numbered battle*2 + seat."""

    def __init__(self, battles, device, groups, ref=None, H=768):
        self.battles = battles
        self.device = device
        self.groups = groups                 # name -> Group (controllers)
        self.ref = ref                       # Group for the frozen reference (KL), or None
        self.S = 2 * len(battles)
        self.ctrl = [None] * self.S          # controller name per stream
        self.record = np.zeros(self.S, bool)  # streams whose data the trainer keeps

    def reset_stream_states(self, b):
        for q in (0, 1):
            sid = 2 * b + q
            for g in self.groups.values():
                g.reset(sid)
            if self.ref is not None:
                self.ref.reset(sid)

    def step(self):
        """One decision for every active battle (every 5 ticks), then one crforge step each.
        Returns per-stream records (for recorded streams) and a list of (battle, info) for battles that ended."""
        s_rows, ctxs, frames = [], [], []
        for b, bt in enumerate(self.battles):
            if not bt.active:
                continue
            obs, masks = bt.v.observations, bt.v.masks
            for q in (0, 1):
                fr = bt.seats[q].frame(obs[0, q], masks[0, q])
                ctx = bt.sess[q].encode(fr)
                s_rows.append(2 * b + q)
                ctxs.append(ctx)
                frames.append((fr, masks[0, q]))
        if not s_rows:
            return {}, []
        sids = np.asarray(s_rows)
        obs_b = PM.stack_obs([c.obs_np for c in ctxs])
        real = obs_b["ent_num"][..., 0] > 0
        width = np.where(real.any(1), real.shape[1] - np.argmax(real[:, ::-1], 1), 0)                # real units per seat
        n_real = max(1, int(width.max()))
        n_keep = min(obs_b["ent_num"].shape[1], max(8, -(-n_real // 8) * 8))                    # what the encoder trims to
        o_all = PM.to_inputs_packed({k: v[:, :n_keep] if k in ("ent_id", "ent_num", "ent_ext") else v
                                     for k, v in obs_b.items()}, self.device)
        n = len(sids)
        sel = torch.zeros(n, dtype=torch.long, device=self.device)
        lp_sel = torch.zeros(n, device=self.device)
        value = torch.zeros(n, device=self.device)
        card_lp_all = torch.zeros(n, o_all["card_mask"].shape[1], device=self.device)
        h_in = torch.zeros(n, next(iter(self.groups.values())).h.shape[1], device=self.device)
        c_in = torch.zeros_like(h_in)
        outs = {}
        by_group = collections.defaultdict(list)
        for i, sid in enumerate(sids):
            by_group[self.ctrl[sid]].append(i)
        sel_t = {}
        for gname, idx in by_group.items():
            g = self.groups[gname]
            it = torch.as_tensor(idx, device=self.device)
            st = torch.as_tensor(sids[idx], device=self.device)
            o = o_all if len(idx) == n else {k: v[it] for k, v in o_all.items()}
            h_in[it], c_in[it] = g.h[st], g.c[st]
            out, lp, v, h2, c2 = PM.act_forward_grouped(g.net, o, g.h[st], g.c[st], width[idx])
            g.h[st], g.c[st] = h2, c2
            sc = sample_rows(lp) if g.rule == "sample" else live_rule_card(lp)
            sel[it] = sc
            lp_sel[it] = lp.gather(1, sc[:, None])[:, 0]
            value[it] = v
            card_lp_all[it] = lp
            outs[gname] = (out, it, o)
            sel_t[gname] = sc
        rec_idx = [i for i, sid in enumerate(sids) if self.record[sid]]
        ref_card_lp = None
        ref_out = None
        if self.ref is not None and rec_idx:
            it = torch.as_tensor(rec_idx, device=self.device)
            st = torch.as_tensor(sids[rec_idx], device=self.device)
            o = o_all if len(rec_idx) == n else {k: v[it] for k, v in o_all.items()}
            ref_out, rlp, _, h2, c2 = PM.act_forward_grouped(self.ref.net, o, self.ref.h[st], self.ref.c[st], width[rec_idx])
            self.ref.h[st], self.ref.c[st] = h2, c2
            ref_card_lp = torch.zeros_like(card_lp_all)
            ref_card_lp[it] = rlp
        # tiles for hand plays
        sel_np = sel.cpu().numpy()
        cell = np.full(n, -1, np.int64)
        cell_lp = np.zeros(n, np.float32)
        place_legal = {}
        ref_place_lp = {}
        for gname, (out, it, o) in outs.items():
            idx = it.cpu().numpy()
            play = [j for j, i in enumerate(idx) if 1 <= sel_np[i] <= 4]
            if not play:
                continue
            rows_i = idx[play]
            legal = np.stack([bt_legal(self.battles, sids[i], ctxs[i], int(sel_np[i])) for i in rows_i])
            legal_t = torch.as_tensor(legal, device=self.device)
            sel_rows = sel[torch.as_tensor(rows_i, device=self.device)]
            plp = PM.place_logprobs(self.groups[gname].net, out, torch.as_tensor(play, device=self.device), sel_rows, legal_t)
            g = self.groups[gname]
            cs = sample_rows(plp) if g.rule == "sample" else plp.argmax(1)
            cl = plp.gather(1, cs[:, None])[:, 0]
            cs_np, cl_np = cs.cpu().numpy(), cl.cpu().numpy()
            for j, i in enumerate(rows_i):
                cell[i] = cs_np[j]
                cell_lp[i] = cl_np[j]
                place_legal[i] = legal[j]
            if ref_out is not None:
                rec_pos = {i: k for k, i in enumerate(rec_idx)}
                rr = [rec_pos[i] for i in rows_i if i in rec_pos]
                if rr:
                    rows_rec = [i for i in rows_i if i in rec_pos]
                    lg = torch.as_tensor(np.stack([place_legal[i] for i in rows_rec]), device=self.device)
                    rplp = PM.place_logprobs(self.ref.net, ref_out, torch.as_tensor(rr, device=self.device),
                                             sel[torch.as_tensor(rows_rec, device=self.device)], lg)
                    rp = rplp.cpu().numpy()
                    for k, i in enumerate(rows_rec):
                        ref_place_lp[i] = np.maximum(rp[k], -30.0).astype(np.float16)   # illegal tiles: -30, not -inf
        lp_np = lp_sel.cpu().numpy() + cell_lp
        val_np = value.cpu().numpy()
        # moves -> crforge
        recs = {}
        ended = []
        h_np, c_np = (h_in.cpu().numpy(), c_in.cpu().numpy()) if rec_idx else (None, None)
        card_np = card_lp_all.cpu().numpy() if rec_idx else None
        ref_np = ref_card_lp.cpu().numpy() if ref_card_lp is not None else None
        for i, sid in enumerate(sids):
            b, q = divmod(int(sid), 2)
            bt = self.battles[b]
            ctx = ctxs[i]
            fr, m = frames[i]
            acts = bt.sess[q].commit(ctx, int(sel_np[i]), int(cell[i]))
            a = bt.seats[q].action(acts[0])
            if a != bt.s.wait and not m[a]:
                bt.stats["refused"][q] += 1
                if len(bt.refused_log) < 20:
                    sl = int(sel_np[i])
                    bt.refused_log.append(dict(seat=q, sel=sl, cell=int(cell[i]), tick=bt.n_steps * 5,
                                               card=ctx.hand_names[sl - 1] if 1 <= sl <= 4 and sl - 1 < len(ctx.hand_names) else f"ability{sl - 5}",
                                               elixir=round(float(fr._elixir), 2), action=int(a), act=str(acts[0])[:160],
                                               n_legal_actions=int(np.asarray(m).sum())))
                a = bt.s.wait
            if 1 <= sel_np[i] <= 4 and a != bt.s.wait:
                bt.stats["plays"][q] += 1
                hf = fr.players[0].metadata["hand_runtime_by_slot"][str(int(sel_np[i]) - 1)]["form_code"]
                if hf == 1:
                    bt.stats["evolved"][q] += 1
            elif sel_np[i] >= 5 and a != bt.s.wait:
                bt.stats["abilities"][q] += 1
            full = fr._elixir >= 10.0 - 1e-6
            if full:
                bt.stats["overflow"][q] += 1
            bt.v.actions[0, q] = a
            if self.record[sid]:
                recs[int(sid)] = dict(obs={k: v[i] for k, v in obs_b.items()}, sel=int(sel_np[i]), cell=int(cell[i]),
                                      logp=float(lp_np[i]), value=float(val_np[i]), h=h_np[i], c=c_np[i],
                                      card_lp=card_np[i], ref_card_lp=None if ref_np is None else ref_np[i],
                                      legal=place_legal.get(i), ref_place_lp=ref_place_lp.get(i),
                                      rew=-OVERFLOW_PENALTY if full else 0.0)
        for b, bt in enumerate(self.battles):
            if not bt.active:
                continue
            bt.v.step()
            bt.n_steps += 1
            if bt.v.dones[0]:
                info = bt.v.info(0)
                f = bt.v.fault(0)
                info["fault_kind"] = None if f is None else str(getattr(f, "kind", f))
                bt.active = False
                ended.append((b, info))
        return recs, ended


def bt_legal(battles, sid, ctx, sel):
    b, q = divmod(int(sid), 2)
    return np.asarray(battles[b].sess[q].legal_cells(ctx, sel), bool).reshape(PM.N_CELL)


def outcome(info, seat, schema):
    """+1 win, -1 loss, 0 draw, None for an episode cut by a fault (crforge: winner = side, draw code, or -1)."""
    if info.get("fault_kind"):
        return None
    w = info.get("winner")
    if w == seat:
        return 1.0
    if w == 1 - seat:
        return -1.0
    if w == schema.winner_draw:
        return 0.0
    return None


def furnace_side():
    return FURNACE, dict(FURNACE_FORMS), "King_PrincessTowers"
