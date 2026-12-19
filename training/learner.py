"""PPO learner for Plan C: the Plan C author's loss and schedule (cr_ai/train/ppo.py), on actor segments.

Loss (per recorded decision, weighted by its loss weight):
  clipped policy gradient on log pi(card option) + log pi(tile | card)   (clip ppo.clip)
  + vf_coef * 0.5 * (value - lambda-return)^2
  - ent_card * H(card head) - ent_place * H(tile head)
  + kl_ref * KL(pi || frozen original Plan C)          (author: KL to his BC model; Entity V2 has none published)
GAE: gamma 0.9995, value targets lambda 0.97, policy advantages lambda 0.95 (author's decoupled GAE, 2026-10-28).
Critic warm-up: the first critic_warmup_steps train the value head alone (policy unchanged).
Sequences: the LSTM is unrolled over chunks of at most seq_len decisions, starting from the state the actor had.
"""
import contextlib
import math
import time

import numpy as np
import torch

import planc_model as PM


def gae(rew, val, done, last_v, gamma, lam, trunc=None):
    """The author's GAE (cr_ai/train/ppo.py: gae). trunc: a cut match's last decision bootstraps from its own value."""
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    nxt_adv = np.zeros(rew.shape[1], np.float32)
    nxt_v = last_v
    for t in range(T - 1, -1, -1):
        nd = 1.0 - done[t].astype(np.float32)
        boot = nxt_v * nd if trunc is None else nxt_v * nd + val[t] * trunc[t]
        delta = rew[t] + gamma * boot - val[t]
        nxt_adv = delta + gamma * lam * nd * nxt_adv
        adv[t] = nxt_adv
        nxt_v = val[t]
    return adv, adv + val


def policy_targets(rew, val, done, last_v, gamma, lam_value, lam_policy, trunc=None):
    adv, ret = gae(rew, val, done, last_v, gamma, lam_value, trunc)
    if lam_policy is not None and float(lam_policy) != float(lam_value):
        adv = gae(rew, val, done, last_v, gamma, float(lam_policy), trunc)[0]
    return adv, ret


def load_segments(paths):
    """Concatenate actor segments along the stream axis. -> dict of arrays [T, S, ...] plus sparse tables."""
    segs = [dict(np.load(p)) for p in paths]
    T = segs[0]["valid"].shape[0]
    n_ent = max(s["obs_ent_num"].shape[2] for s in segs if "obs_ent_num" in s)
    out, off = {}, 0
    dense = ("valid", "done", "trunc", "rew", "value", "logp", "sel", "cell", "lw", "card_lp", "ref_card_lp")
    parts = {k: [] for k in dense}
    obs_parts = {}
    sparse = {k: [] for k in ("h0", "c0", "legal", "refp")}
    sparse_idx = {k: [] for k in sparse}
    last_v, last_ok, versions = [], [], []
    for s in segs:
        S = s["valid"].shape[1]
        if "obs_ent_num" not in s:                     # no recorded decision at all in this segment
            off += 0
            continue
        for k in dense:
            parts[k].append(s[k])
        for k, v in s.items():
            if k.startswith("obs_"):
                if k in ("obs_ent_id", "obs_ent_num", "obs_ent_ext") and v.shape[2] < n_ent:
                    pad = [(0, 0)] * v.ndim
                    pad[2] = (0, n_ent - v.shape[2])
                    v = np.pad(v, pad)
                obs_parts.setdefault(k[4:], []).append(v)
        for k in sparse:
            idx = s[k + "_idx"].copy()
            idx[:, 1] += off
            sparse_idx[k].append(idx)
            sparse[k].append(s[k])
        last_v.append(s["last_value"])
        last_ok.append(s["last_valid"])
        versions.append(int(s["version"]))
        off += S
    for k in dense:
        out[k] = np.concatenate(parts[k], 1)
    out["obs"] = {k: np.concatenate(v, 1) for k, v in obs_parts.items()}
    for k in sparse:
        out[k + "_idx"] = np.concatenate(sparse_idx[k], 0)
        out[k] = np.concatenate(sparse[k], 0)
    out["last_value"] = np.concatenate(last_v)
    out["last_valid"] = np.concatenate(last_ok)
    out["versions"] = versions
    out["T"] = T
    return out


def make_chunks(D, L):
    """Training sequences: start at every recorded LSTM state (h0_idx), run until the next start of the same
    stream, the match's end (done, included) or the end of its recorded run; at most L. -> (stream, t0, len) [n, 3]."""
    valid, done = D["valid"], D["done"]
    T = valid.shape[0]
    starts = D["h0_idx"]
    order = np.lexsort((starts[:, 0], starts[:, 1]))          # by stream, then time
    st = starts[order]
    out = []
    for j, (t0, s) in enumerate(st):
        nxt = T
        if j + 1 < len(st) and st[j + 1][1] == s:
            nxt = st[j + 1][0]
        t = t0
        end = min(nxt, t0 + L, T)
        while t < end and valid[t, s]:
            if done[t, s]:
                t += 1
                break
            t += 1
        if t > t0:
            out.append((s, t0, t - t0, order[j]))
    return np.array(out, np.int64).reshape(-1, 4)


def ent_width(ent_num):
    """[..., N, F] -> index of the last real unit + 1 (the rows UnitNet needs; it trims a batch to its widest frame)."""
    v = ent_num[..., 0] > 0
    n = v.shape[-1]
    return np.where(v.any(-1), n - np.argmax(v[..., ::-1], -1), 0)


def frame_cost(width):
    """GPU memory and time of a frame grow with (units + a few fixed tokens)^2: PairBias / InteractionBias / attention."""
    w = np.maximum(8, -(-np.asarray(width) // 8) * 8) + 16
    return (w * w).astype(np.float64)


def packed_forward(net, obs, h0_all, c0_all, ch, width, amp, dev, play_of=None):
    """The learner's sequence forward without wasted work: only real decisions (no padding) go through the unit
    encoder, in groups of similar unit count (the encoder trims each group to its own widest frame); the LSTM then
    walks the sequences as planc_model.seq_forward does. Same maths as seq_forward on the real rows.
    ch [M, 4] (stream, t0, length, h0 row). play_of: bool [T, S], rows whose tile-head inputs are needed (None = all).
    -> (out, card logits [n, 5+K], Hs [n, H], o, rows (t, s) as numpy, position of every play row in f16/skip)"""
    ln = ch[:, 2]
    M, Lm = len(ch), int(ln.max())
    seq = np.repeat(np.arange(M), ln)
    pos = np.concatenate([np.arange(k) for k in ln])
    ft, fs = ch[seq, 1] + pos, ch[seq, 0]
    n = len(ft)
    w = width[ft, fs]
    order = np.argsort(w, kind="stable")
    ft, fs, seq, pos, w = ft[order], fs[order], seq[order], pos[order], w[order]        # rows sorted by unit count
    it, js = torch.as_tensor(ft, device=obs["scal"].device), torch.as_tensor(fs, device=obs["scal"].device)
    o = _inputs_from_tensors({k: v[it, js].to(dev, non_blocking=True) for k, v in obs.items()}, dev)
    # groups chosen so that padding + a fixed cost per pass is smallest (rows are already sorted: the groups are slices).
    # (2026-12-18: the first version refused small groups, so a few huge boards blew a big quiet group up: out of memory.)
    cuts = [0] + np.cumsum([len(g) for g in PM.width_groups(w, max_groups=16)]).tolist()
    xs, hands, abrs, f16s, skips = [], [], [], [], []
    play = np.ones(n, bool) if play_of is None else play_of[ft, fs]
    for a, b in zip(cuts[:-1], cuts[1:]):
        with PM.amp_ctx(amp):
            x, f16, skip, hand, abr = net.encode({k: v[a:b] for k, v in o.items()})
        xs.append(x.float())
        hands.append(hand)
        abrs.append(abr)
        pi = torch.as_tensor(np.flatnonzero(play[a:b]), device=dev)
        f16s.append(f16[pi])
        skips.append(skip[pi])
    x = torch.cat(xs, 0)
    seq_t, pos_t = torch.as_tensor(seq, device=dev), torch.as_tensor(pos, device=dev)
    grid = torch.zeros(M, Lm, x.shape[1], dtype=x.dtype, device=dev).index_put((seq_t, pos_t), x)
    h, c = h0_all[ch[:, 3]].to(dev), c0_all[ch[:, 3]].to(dev)
    hs = []
    for t in range(Lm):
        h, c = net.lstm(grid[:, t], (h, c))
        hs.append(h)
    Hs = torch.stack(hs, 1)[seq_t, pos_t]
    wide = max(f.shape[1] for f in f16s)
    pad = lambda z: torch.nn.functional.pad(z, (0, 0, 0, wide - z.shape[1]))  # noqa: E731  (empty tokens: masked out)
    out = dict(h=Hs, f16=torch.cat([pad(f) for f in f16s], 0), skip=torch.cat([pad(f) for f in skips], 0), hand=torch.cat(hands, 0))
    with PM.amp_ctx(amp):
        card = net.action_logits(dict(out, f16=None), torch.cat(abrs, 0), o)
    row_of_play = np.full(n, -1, np.int64)
    row_of_play[play] = np.arange(int(play.sum()))
    return out, card.float(), Hs, o, (ft, fs), row_of_play


class Learner:
    def __init__(self, cfg, net, device):
        self.cfg, self.pc = cfg, cfg["ppo"]
        self.net, self.dev = net, device
        for p in self.net.parameters():
            p.requires_grad_(True)
        self.net.eval()                                        # no dropout / batch statistics: same as acting
        pc = self.pc
        self.opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=pc["lr"], weight_decay=0.0, eps=1e-5)
        self.opt_v = torch.optim.AdamW(net.value_params(), lr=pc["critic_warmup_lr"], eps=1e-5)
        self.step, self.update = 0, 0
        self.lr_scale = 1.0                                     # train.py: the slow fall over the run, and halved after a rollback
        self.packed = bool(pc.get("packed", False))            # packed_forward: no padding, frames grouped by unit count

    def lr(self):
        pc = self.pc
        return pc["lr"] * self.lr_scale * max(pc["lr_floor"], 1.0 - self.step / pc["lr_decay_steps"])

    def reset_optimizer(self):
        self.opt = torch.optim.AdamW([p for p in self.net.parameters() if p.requires_grad], lr=self.pc["lr"], weight_decay=0.0, eps=1e-5)

    def warm(self):
        return self.step < int(self.pc["critic_warmup_steps"])

    def prepare(self, D):
        """Targets and lookup tables for one batch (shared by train_on and the gradient check)."""
        pc = self.pc
        L = int(pc["seq_len"])
        vmask = D["valid"]
        done = D["done"]
        trunc = D["trunc"].astype(np.float32)
        last_v = np.where(D["last_valid"], D["last_value"], 0.0).astype(np.float32)
        val = D["value"]
        adv, ret = policy_targets(D["rew"], val, done, last_v, pc["gamma"], pc["gae_lambda"], pc.get("policy_lambda"), trunc)
        adv = np.where(vmask, adv, 0.0).astype(np.float32)
        av = adv[vmask]
        adv_n = (adv - av.mean()) / (av.std() + 1e-8)
        chunks = make_chunks(D, L)
        T, S = vmask.shape
        # per-decision tables as tensors (on the GPU: the data of one update fits)
        obs = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in D["obs"].items()}
        tens = dict(sel=torch.from_numpy(D["sel"].astype(np.int64)), cell=torch.from_numpy(D["cell"].astype(np.int64)),
                    logp=torch.from_numpy(D["logp"]), lw=torch.from_numpy(D["lw"]), adv=torch.from_numpy(adv_n),
                    ret=torch.from_numpy(ret.astype(np.float32)), ref_c=torch.from_numpy(D["ref_card_lp"]))
        legal_map = {(int(t), int(s)): i for i, (t, s) in enumerate(D["legal_idx"])}
        refp_map = {(int(t), int(s)): i for i, (t, s) in enumerate(D["refp_idx"])}
        legal_all = np.unpackbits(D["legal"], axis=1)[:, :PM.N_CELL].astype(bool) if len(D["legal"]) else np.zeros((0, PM.N_CELL), bool)
        refp_all = D["refp"].astype(np.float32) if len(D["refp"]) else np.zeros((0, PM.N_CELL), np.float32)
        h0_all = torch.from_numpy(D["h0"])
        c0_all = torch.from_numpy(D["c0"])
        if self.packed:                                        # the whole batch fits on the card: no per-step copying
            obs = {k: v.to(self.dev) for k, v in obs.items()}
            tens = {k: v.to(self.dev) for k, v in tens.items()}
            h0_all, c0_all = h0_all.to(self.dev), c0_all.to(self.dev)
        return dict(L=L, vmask=vmask, val=val, ret=ret, av=av, chunks=chunks,
                    tables=(obs, tens, legal_map, legal_all, refp_map, refp_all, h0_all, c0_all))

    def micro_grads(self, D, chunk_ids, warm=False):
        """Loss and gradients of one micro-batch, exactly as training computes them (no optimizer step)."""
        P = self.prepare(D)
        self._tables_for(D)
        self.net.zero_grad(set_to_none=True)
        loss, parts, _ = self._micro(P["chunks"][chunk_ids], P["L"], *P["tables"], warm)
        loss.backward()
        return float(loss), parts, {n: p.grad.detach().double().cpu() for n, p in self.net.named_parameters() if p.grad is not None}

    def _tables_for(self, D):
        self.width = ent_width(D["obs"]["ent_num"])
        self.is_play = D["valid"] & (D["sel"] >= 1) & (D["sel"] <= 4)

    def train_on(self, D):
        pc, dev = self.pc, self.dev
        P = self.prepare(D)
        self._tables_for(D)
        L, vmask, val, ret, av, chunks = P["L"], P["vmask"], P["val"], P["ret"], P["av"], P["chunks"]
        obs, tens, legal_map, legal_all, refp_map, refp_all, h0_all, c0_all = P["tables"]
        warm = self.warm()
        logs, n_mb = {}, 0
        rng = np.random.RandomState(self.update)
        rows_per_micro = int(pc["micro_rows"])
        seqs_per_micro = max(1, rows_per_micro // L)
        # GPU memory grows with frames x units^2 (InteractionBias / PairBias): fewer sequences per micro-batch in big
        # fights. Measured 2026-12-16: 512 frames x 44 units = 2.5 GiB, 1024 x 44 = 7.7 GiB, 2048 x 44 = out of memory.
        budget = float(pc.get("micro_unit_budget", 512 * 64 * 64))
        n_units = (D["obs"]["ent_id"] != 0).sum(-1) if D["obs"]["ent_id"].ndim == 3 else (D["obs"]["ent_id"][..., 0] != 0).sum(-1)
        ch_units = np.array([max(1, int(n_units[c[1]:c[1] + c[2], c[0]].max())) for c in chunks])

        cost = np.array([frame_cost(self.width[c[1]:c[1] + c[2], c[0]]).sum() for c in chunks]) if self.packed else None
        pbudget, max_seqs = float(pc.get("packed_budget", 4.0e6)), int(pc.get("packed_max_seqs", 32))

        def micro_groups(ids):
            # (reads pbudget / seqs_per_micro at call time: they shrink after an out-of-memory retry)
            if self.packed:                                    # similar sequences together, filled up to the memory budget
                groups, cur, tot = [], [], 0.0
                for cid in sorted(ids, key=lambda i: -cost[i]):
                    if cur and (tot + cost[cid] > pbudget or len(cur) >= max_seqs):
                        groups.append(cur)
                        cur, tot = [], 0.0
                    cur.append(cid)
                    tot += cost[cid]
                if cur:
                    groups.append(cur)
                return groups
            groups, cur, cur_u = [], [], 0
            for cid in ids:
                u = max(cur_u, ch_units[cid])
                if cur and (len(cur) + 1 > seqs_per_micro or (len(cur) + 1) * L * u * u > budget):
                    groups.append(cur)
                    cur, u = [], ch_units[cid]
                cur.append(cid)
                cur_u = u
            if cur:
                groups.append(cur)
            return groups
        t_fwd = 0.0
        for _ep in range(int(pc["epochs"])):
            perm = rng.permutation(len(chunks))
            for mb in np.array_split(perm, int(pc["minibatches"])):
                opt = self.opt_v if warm else self.opt
                for g_ in opt.param_groups:
                    g_["lr"] = pc["critic_warmup_lr"] if warm else self.lr()
                own = [p for g_ in opt.param_groups for p in g_["params"]]
                w_mb = float(sum(D["lw"][c[1]:c[1] + c[2], c[0]].sum() for c in chunks[mb]))
                t1 = time.time()
                for attempt in range(5):
                    self.net.zero_grad(set_to_none=True)               # a failed attempt leaves nothing behind
                    mlog, oom = {}, False
                    try:
                        for mic in micro_groups(mb):
                            loss, parts, wsum = self._micro(chunks[mic], L, obs, tens, legal_map, legal_all, refp_map, refp_all,
                                                            h0_all, c0_all, warm)
                            part = wsum / max(w_mb, 1e-6)
                            (loss * part).backward()
                            for k, v in parts.items():
                                mlog[k] = mlog.get(k, 0.0) + v * part
                    except torch.OutOfMemoryError:
                        if attempt == 4:
                            raise
                        oom = True
                    if not oom:
                        break
                    loss = parts = None                                # the same minibatch again in smaller pieces
                    torch.cuda.empty_cache()
                    pbudget *= 0.5
                    seqs_per_micro = max(1, seqs_per_micro // 2)
                    logs["oom_retries"] = logs.get("oom_retries", 0.0) + 1.0
                for k, v in mlog.items():
                    logs[k] = logs.get(k, 0.0) + v
                t_fwd += time.time() - t1
                gn = torch.nn.utils.clip_grad_norm_(own, pc["grad_clip"])
                if not torch.isfinite(gn):
                    logs["nonfinite_grad"] = logs.get("nonfinite_grad", 0.0) + 1.0
                    self.net.zero_grad(set_to_none=True)
                else:
                    opt.step()
                logs["grad_norm"] = logs.get("grad_norm", 0.0) + float(gn)
                n_mb += 1
        logs = {k: v / max(1, n_mb) if k not in ("nonfinite_grad", "oom_retries") else v for k, v in logs.items()}
        ev = 1 - np.var((ret - val)[vmask]) / (np.var(ret[vmask]) + 1e-8)
        logs.update(explained_var=float(ev), warmup=float(warm), n_chunks=float(len(chunks)), steps=float(vmask.sum()),
                    pad_frac=1.0 - float(chunks[:, 2].sum()) / max(1, len(chunks) * L), lr=self.lr(), t_learn=t_fwd,
                    peak_gib=(torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0),
                    max_units=float(ch_units.max()) if len(ch_units) else 0.0,
                    adv_raw_std=float(av.std()), ret_mean=float(ret[vmask].mean()))
        self.step += int(vmask.sum())
        self.update += 1
        return logs

    def _micro(self, ch, L, obs, tens, legal_map, legal_all, refp_map, refp_all, h0_all, c0_all, warm):
        dev, pc, net = self.dev, self.pc, self.net
        if self.packed:
            with torch.no_grad() if warm else contextlib.nullcontext():
                out, card, Hs, o, (flat_t, flat_s), prow = packed_forward(net, obs, h0_all, c0_all, ch, self.width, pc.get("amp"), dev, self.is_play)
            it, js = torch.as_tensor(flat_t, device=dev), torch.as_tensor(flat_s, device=dev)
            g = {k: v[it, js] for k, v in tens.items()}
            m = g["lw"].float()
            nv = m.sum().clamp(min=1e-6)
            if warm:
                v = net.value_from(Hs.detach(), o).float()
                vf = 0.5 * (((v - g["ret"]) ** 2) * m).sum() / nv
                return vf, dict(vf=vf.item()), float(m.sum())
            return self._loss(out, card, Hs, o, g, m, nv, flat_t, flat_s, legal_map, legal_all, refp_map, refp_all, prow)
        M = len(ch)
        s_idx = ch[:, 0]
        t0 = ch[:, 1]
        ln = ch[:, 2]
        ar = np.arange(L)
        tt = t0[:, None] + np.minimum(ar[None], ln[:, None] - 1)          # padding repeats the last real step
        ss = np.repeat(s_idx[:, None], L, 1)
        valid = (ar[None] < ln[:, None]).reshape(-1)
        flat_t, flat_s = tt.reshape(-1), ss.reshape(-1)
        o = {k: v[flat_t, flat_s].to(dev, non_blocking=True) for k, v in obs.items()}
        o = _inputs_from_tensors(o, dev)
        g = {k: v[flat_t, flat_s].to(dev) for k, v in tens.items()}
        m = torch.as_tensor(valid, device=dev).float() * g["lw"]
        nv = m.sum().clamp(min=1e-6)
        h0 = h0_all[ch[:, 3]].to(dev)
        c0 = c0_all[ch[:, 3]].to(dev)
        if warm:
            with torch.no_grad():
                out, card, Hs = PM.seq_forward(net, o, h0, c0, L, pc.get("amp"))
            v = net.value_from(Hs.detach(), o).float()
            vf = 0.5 * (((v - g["ret"]) ** 2) * m).sum() / nv
            return vf, dict(vf=vf.item()), float(m.sum())
        out, card, Hs = PM.seq_forward(net, o, h0, c0, L, pc.get("amp"))
        return self._loss(out, card, Hs, o, g, m, nv, flat_t, flat_s, legal_map, legal_all, refp_map, refp_all, None)

    def _loss(self, out, card, Hs, o, g, m, nv, flat_t, flat_s, legal_map, legal_all, refp_map, refp_all, prow):
        """PPO loss on the rows of one micro-batch. prow: row -> its place in out["f16"] / out["skip"] (packed_forward
        keeps those for card plays only); None = every row is there."""
        dev, pc, net = self.dev, self.pc, self.net
        value = net.value_from(Hs, o).float()
        sel, cell = g["sel"], g["cell"]
        N = sel.shape[0]
        arN = torch.arange(N, device=dev)
        pol = net.policy_logits(card.float())
        cm = o["card_mask"].bool()
        lp_c = torch.log_softmax(pol, 1)
        is_hand = ((sel >= 1) & (sel <= 4) & (m > 0)).cpu().numpy()
        hi = np.flatnonzero(is_hand)
        cell_lp = torch.zeros(N, device=dev)
        ent_p = kl_p = torch.zeros((), device=dev)
        if len(hi):
            keys = [(int(flat_t[i]), int(flat_s[i])) for i in hi]
            li = [legal_map[k] for k in keys]
            pm = torch.as_tensor(legal_all[li], device=dev)
            hi_t = torch.as_tensor(hi, device=dev)
            ck = cell[hi_t].clamp(min=0)
            pm[torch.arange(len(hi), device=dev), ck] = True               # the tile actually played is legal
            pr_t = hi_t if prow is None else torch.as_tensor(prow[hi], device=dev)
            sub = dict(h=out["h"][hi_t], hand=out["hand"][hi_t], f16=out["f16"][pr_t], skip=out["skip"][pr_t])
            with PM.amp_ctx(pc.get("amp")):
                place = net.place_logits(sub, sel[hi_t])
            place = place.float()
            lp_p = torch.log_softmax(place.masked_fill(~pm, -1e9), 1)
            cell_lp = cell_lp.index_put((hi_t,), lp_p[torch.arange(len(hi), device=dev), ck])
            p_p = lp_p.exp()
            mh = m[hi_t]
            z = torch.zeros_like(p_p)
            lp_ps = torch.where(pm, lp_p, z)                              # no -inf/-1e9 inside a product: NaN-free backward
            ent_p = -((p_p * lp_ps).sum(1) * mh).sum() / nv
            if float(pc["kl_ref"]) > 0:
                ri = [refp_map.get(k, -1) for k in keys]
                have = torch.as_tensor([r >= 0 for r in ri], device=dev)
                rp = torch.as_tensor(refp_all[[max(r, 0) for r in ri]], device=dev)
                rp = torch.where(pm, rp.nan_to_num(neginf=-30.0).clamp(min=-30.0), z)   # stored fp16: illegal = -inf
                klrow = (p_p * (lp_ps - rp)).sum(1)
                kl_p = (klrow * mh * have.float()).sum() / nv
        new_logp = lp_c[arN, sel] + cell_lp
        validm = m > 0
        lr_ = torch.where(validm, new_logp - g["logp"], torch.zeros_like(new_logp))
        ratio = torch.exp(lr_)
        adv = g["adv"]
        clip = float(pc["clip"])
        pg = -(torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv) * m).sum() / nv
        vf = 0.5 * (torch.where(validm, (value - g["ret"]) ** 2, torch.zeros_like(value)) * m).sum() / nv
        p_c = lp_c.exp()
        zc = torch.zeros_like(p_c)
        lp_cs = torch.where(cm, lp_c, zc)                                    # illegal options: -inf -> 0 before any product
        ref_cs = torch.where(cm, g["ref_c"].nan_to_num(neginf=-30.0).clamp(min=-30.0), zc)
        ent_c = -((p_c * lp_cs).sum(1) * m).sum() / nv
        kl_c = ((p_c * (lp_cs - ref_cs)).sum(1) * m).sum() / nv
        beta = float(pc["kl_ref"])
        loss = pg + pc["vf_coef"] * vf - pc["ent_card"] * ent_c - pc["ent_place"] * ent_p + beta * (kl_c + kl_p)
        with torch.no_grad():
            approx_kl = (((ratio - 1) - lr_) * m).sum() / nv
            clipfrac = ((((ratio - 1).abs() > clip).float()) * m).sum() / nv
            rdy = (cm[:, 5:].any(1) & validm).float()
            ab_p = (p_c[:, 5:].sum(1) * rdy).sum() / rdy.sum().clamp(min=1)
            p_wait = (p_c[:, 0] * m).sum() / nv
            ratio_dev = ((ratio - 1).abs() * m).sum() / nv
        parts = dict(pg=pg.item(), vf=vf.item(), ent_card=ent_c.item(), ent_place=float(ent_p), kl_ref_card=kl_c.item(),
                     kl_ref_place=float(kl_p), approx_kl=approx_kl.item(), clipfrac=clipfrac.item(), ab_p=ab_p.item(),
                     p_wait=p_wait.item(), ratio_dev=ratio_dev.item())
        return loss, parts, float(m.sum())


@torch.no_grad()
def _check_rows(D, net, pc, dev, out, lp, v, cm, ft, fs, valid, legal_map, legal_all, d_card, d_val, d_logp, prow):
    """check_logp for the rows of one forward pass; returns how many card plays it checked."""
    rec_lp = torch.as_tensor(D["card_lp"][ft, fs], device=dev)
    d_card.append(torch.where(cm, (lp - rec_lp).abs(), torch.zeros_like(lp)).max(1)[0].cpu().numpy())
    d_val.append((v - torch.as_tensor(D["value"][ft, fs], device=dev)).abs().cpu().numpy())
    sel = D["sel"][ft, fs].astype(np.int64)
    lsel = lp[torch.arange(len(ft), device=dev), torch.as_tensor(sel, device=dev)].cpu().numpy()
    cell_lp = np.zeros(len(ft), np.float32)
    rows_all = np.flatnonzero(valid)
    play = np.flatnonzero((sel >= 1) & (sel <= 4))
    if len(play) and legal_all is not None:
        pm = torch.as_tensor(legal_all[[legal_map[(int(ft[j]), int(fs[j]))] for j in play]], device=dev)
        rows = torch.as_tensor(rows_all[play], device=dev)
        pr = rows if prow is None else torch.as_tensor(prow[rows_all[play]], device=dev)
        sub = dict(h=out["h"][rows], hand=out["hand"][rows], f16=out["f16"][pr], skip=out["skip"][pr])
        with PM.amp_ctx(pc.get("amp")):
            pl_raw = net.place_logits(sub, torch.as_tensor(sel[play], device=dev))
        pl = torch.log_softmax(pl_raw.float().masked_fill(~pm, -1e9), 1)
        ck = torch.as_tensor(D["cell"][ft[play], fs[play]].astype(np.int64), device=dev)
        cell_lp[play] = pl[torch.arange(len(play), device=dev), ck].cpu().numpy()
    d_logp.append(np.abs(lsel + cell_lp - D["logp"][ft, fs]))
    return len(play) if legal_all is not None else 0


@torch.no_grad()
def check_logp(learner, D, max_chunks=400):
    """Recompute, with the learner's sequence forward, what the actors recorded: every card-option log-prob, the
    played tile's log-prob and the value. With unchanged weights they must agree (up to float rounding).
    -> dict of max / mean absolute differences over the recorded decisions checked."""
    pc, dev, net = learner.pc, learner.dev, learner.net
    L = int(pc["seq_len"])
    chunks = make_chunks(D, L)[:max_chunks]
    obs = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in D["obs"].items()}
    legal_map = {(int(t), int(s)): i for i, (t, s) in enumerate(D["legal_idx"])}
    legal_all = np.unpackbits(D["legal"], axis=1)[:, :PM.N_CELL].astype(bool) if len(D["legal"]) else None
    h0_all, c0_all = torch.from_numpy(D["h0"]), torch.from_numpy(D["c0"])
    d_card, d_val, d_logp, n_play = [], [], [], 0
    step = max(1, int(pc["micro_rows"]) // L)
    width = ent_width(D["obs"]["ent_num"])
    is_play = D["valid"] & (D["sel"] >= 1) & (D["sel"] <= 4)
    for i in range(0, len(chunks), step):
        ch = chunks[i:i + step]
        if learner.packed:                                     # exactly the forward training uses
            out, card, Hs, o, (ft, fs), prow = packed_forward(net, obs, h0_all, c0_all, ch, width, pc.get("amp"), dev, is_play)
            valid = np.ones(len(ft), bool)
            lp = torch.log_softmax(net.policy_logits(card), 1)
            v = net.value_from(Hs, o).float()
            cm = o["card_mask"].bool()
            n_play += _check_rows(D, net, pc, dev, out, lp, v, cm, ft, fs, valid, legal_map, legal_all, d_card, d_val, d_logp, prow)
            continue
        ar = np.arange(L)
        tt = ch[:, 1][:, None] + np.minimum(ar[None], ch[:, 2][:, None] - 1)
        ss = np.repeat(ch[:, 0][:, None], L, 1)
        valid = (ar[None] < ch[:, 2][:, None]).reshape(-1)
        ft, fs = tt.reshape(-1)[valid], ss.reshape(-1)[valid]
        o = _inputs_from_tensors({k: v[tt.reshape(-1), ss.reshape(-1)].to(dev) for k, v in obs.items()}, dev)
        out, card, Hs = PM.seq_forward(net, o, h0_all[ch[:, 3]].to(dev), c0_all[ch[:, 3]].to(dev), L, pc.get("amp"))
        lp = torch.log_softmax(net.policy_logits(card.float()), 1)[torch.as_tensor(valid, device=dev)]
        v = net.value_from(Hs, o).float()[torch.as_tensor(valid, device=dev)]
        cm = o["card_mask"].bool()[torch.as_tensor(valid, device=dev)]
        n_play += _check_rows(D, net, pc, dev, out, lp, v, cm, ft, fs, valid, legal_map, legal_all, d_card, d_val, d_logp, None)
    dc, dv, dl = (np.concatenate(x) if x else np.zeros(1) for x in (d_card, d_val, d_logp))
    return dict(decisions=int(len(dl)), plays=int(n_play), card_lp_max=float(dc.max()), card_lp_mean=float(dc.mean()),
                value_max=float(dv.max()), value_mean=float(dv.mean()), logp_max=float(dl.max()), logp_mean=float(dl.mean()),
                ratio_max=float(np.exp(dl.max()) - 1.0))


def _inputs_from_tensors(o, dev):
    """Same as planc_model.to_inputs, for tensors already gathered on the device."""
    o = dict(o)
    o["ent_id"] = o["ent_id"].unsqueeze(-1)
    B, N = o["ent_id"].shape[0], o["ent_id"].shape[1]
    o["ent_combat"] = torch.zeros(B, N, PM.N_CORE, dtype=torch.float16, device=dev)
    o["opp_cycle"] = torch.zeros(B, 8, 5, dtype=torch.float32, device=dev)
    return o
