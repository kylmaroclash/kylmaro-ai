"""Plan C network: load, save, batched inputs and the forward passes the actor, exam and learner share.

Inputs are built exactly as the live app builds them (planc_adapter._PlanCNet): the unit id column only,
ent_combat all zero (Null's gives no combat state) and opp_cycle all zero. The acting forward is the live one
(UnitNet.forward_policy: encoder -> LSTMCell -> card head; value_from on the new LSTM state). The learner's
sequence forward runs the same encoder and the same LSTMCell step by step, so with the same weights it gives
the actor's numbers (checked by checks/ratio_check.py).
"""
import copy
import hashlib
import os

import numpy as np
import torch

from planc_adapter import N_CORE, PLANC_KEYS, load_planc  # noqa: E402

N_CELL = 576


def load(path, device="cpu"):
    """-> (loaded, net). Strict tensor-only load (planc_adapter.load_planc). GPU: the ROCm 2**24 fix applied."""
    loaded = load_planc(path, device="cpu")
    net = loaded.model.to(device).eval()
    if str(device) != "cpu":
        import planc_rocm_fix
        planc_rocm_fix.apply(net)
    for p in net.parameters():
        p.requires_grad_(False)
    return loaded, net


def raw_checkpoint(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def save_model(path, state_dict, cfg, step, update, base_sha, note=""):
    """A model file the live app loads like the original (same layout: model + cfg; tensors and plain values
    only). Written to a temp name and renamed, never over an existing file."""
    if os.path.exists(path):
        raise FileExistsError(path)
    d = dict(model={k: v.detach().cpu().clone() for k, v in state_dict.items()}, cfg=copy.deepcopy(cfg),
             step=int(step), update=int(update), kind="ppo", base_sha256=str(base_sha), note=str(note))
    tmp = path + ".tmp"
    torch.save(d, tmp)
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def stack_obs(rows):
    """rows: list of encode() obs_np dicts (each key [1, ...]) -> dict key -> [B, ...] (Plan C's keys only)."""
    out = {}
    for k in PLANC_KEYS:
        a = np.concatenate([r[k] for r in rows], 0)
        if k == "ent_id":
            a = a[..., 0] if a.ndim == 3 else a              # Plan C reads the unit id column only
        out[k] = a
    return out


def to_inputs(obs, device, idx=None):
    """dict key -> np [B, ...] (as stack_obs) -> the tensors UnitNet reads (as the live _PlanCNet builds them)."""
    o = {}
    for k in PLANC_KEYS:
        a = obs[k] if idx is None else obs[k][idx]
        o[k] = torch.as_tensor(np.ascontiguousarray(a), device=device)
    o["ent_id"] = o["ent_id"].unsqueeze(-1)
    B, N = o["ent_id"].shape[0], o["ent_id"].shape[1]
    o["ent_combat"] = torch.zeros(B, N, N_CORE, dtype=torch.float16, device=device)
    o["opp_cycle"] = torch.zeros(B, 8, 5, dtype=torch.float32, device=device)
    return o


def to_inputs_packed(obs, device):
    """to_inputs with one upload for all keys (many small copies were a third of a worker's step)."""
    parts, off = [], 0
    for k in PLANC_KEYS:
        a = np.ascontiguousarray(obs[k])
        off = -(-off // 8) * 8
        parts.append((k, a, off))
        off += a.nbytes
    buf = np.empty(off, np.uint8)
    for _, a, at in parts:
        buf[at:at + a.nbytes] = np.frombuffer(a.tobytes(), np.uint8)
    t = torch.from_numpy(buf).to(device)
    o = {}
    for k, a, at in parts:
        x = t[at:at + a.nbytes]
        o[k] = (x.view(torch.from_numpy(a[:0]).dtype)).view(a.shape)
    o["ent_id"] = o["ent_id"].unsqueeze(-1)
    B, N = o["ent_id"].shape[0], o["ent_id"].shape[1]
    o["ent_combat"] = torch.zeros(B, N, N_CORE, dtype=torch.float16, device=device)
    o["opp_cycle"] = torch.zeros(B, 8, 5, dtype=torch.float32, device=device)
    return o


@torch.no_grad()
def act_forward(net, o, h, c):
    """One decision for a batch: -> (out, card log-probs [B, 5+K], value [B], h, c). Same calls as the live app."""
    out, (h2, c2) = net.forward_policy(o, (h, c))
    pol = net.policy_logits(out["card"].float())
    lp = torch.log_softmax(pol, 1)
    v = net.value_from(h2, o).float()
    return out, lp, v, h2, c2


PASS_COST = float(os.environ.get("PLANC_PASS_COST", "100000"))      # fixed cost of one pass, in units of rows x (units + 16)^2


def width_groups(width, pass_cost=None, max_groups=4):
    """Rows sorted by unit count, cut into at most max_groups passes so that fixed cost + padding is smallest.
    -> list of index arrays. width: real units per row (the encoder rounds a pass up to the next multiple of 8)."""
    pc = PASS_COST if pass_cost is None else pass_cost
    order = np.argsort(width, kind="stable")
    w = np.maximum(8, -(-np.asarray(width)[order] // 8) * 8)
    ends = np.append(np.flatnonzero(np.diff(w)) + 1, len(w))           # useful cut places: where the width steps up
    c = {int(e): (float(w[e - 1]) + 16.0) ** 2 for e in ends}
    best = {0: (0.0, [])}
    for _ in range(max_groups):
        nxt = dict(best)
        for a, (v, cuts) in best.items():
            for e in c:
                if e > a:
                    t = v + pc + (e - a) * c[e]
                    if e not in nxt or t < nxt[e][0]:
                        nxt[e] = (t, cuts + [e])
        best = nxt
    cuts = [0] + best[len(w)][1]
    return [order[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


@torch.no_grad()
def act_forward_grouped(net, o, h, c, width):
    """act_forward with busy and quiet boards in separate passes (the same numbers up to float rounding)."""
    gs = width_groups(width)
    if len(gs) == 1:
        return act_forward(net, o, h, c)
    parts = []
    for g in gs:
        it = torch.as_tensor(g, device=h.device)
        parts.append(act_forward(net, {k: v[it] for k, v in o.items()}, h[it], c[it]))
    back = torch.as_tensor(np.argsort(np.concatenate(gs)), device=h.device)
    wide = max(p[0]["f16"].shape[1] for p in parts)
    out = {}
    for k in ("h", "f16", "skip", "hand"):
        xs = [p[0][k] for p in parts]
        if k in ("f16", "skip"):                                       # tokens: empty ones at the end are masked out
            xs = [torch.nn.functional.pad(x, (0, 0, 0, wide - x.shape[1])) for x in xs]
        out[k] = torch.cat(xs, 0)[back]
    return (out,) + tuple(torch.cat([p[i] for p in parts], 0)[back] for i in (1, 2, 3, 4))


@torch.no_grad()
def place_logprobs(net, out, rows, sel, legal):
    """Tile log-probs [K, 576] for the chosen hand cards (sel 1-4) of rows; legal: bool [K, 576] (game tiles)."""
    sub = {k: out[k][rows] for k in ("h", "f16", "skip", "hand")}
    pl = net.place_logits(sub, sel).float()
    return torch.log_softmax(pl.masked_fill(~legal, -1e9), 1)


def amp_ctx(amp):
    """Mixed precision for the heavy parts (unit encoder, heads); None = full fp32."""
    import contextlib
    if not amp:
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def seq_forward(net, o, h0, c0, L, amp=None):
    """Learner: o flat [M*L, ...] (M sequences of L steps), h0/c0 [M, H] -> (out, card logits [M*L, 5+K], Hs [M*L, H]).
    The encoder runs on all M*L frames at once; the LSTMCell steps through time exactly as the actor's.
    amp: encoder and heads in 16-bit, the LSTM always in fp32."""
    with amp_ctx(amp):
        x, f16, skip, hand, abr = net.encode(o)
    x = x.float()
    M = h0.shape[0]
    xs = x.view(M, L, -1)
    h, c = h0, c0
    hs = []
    for t in range(L):
        h, c = net.lstm(xs[:, t], (h, c))
        hs.append(h)
    Hs = torch.stack(hs, 1).reshape(M * L, -1)
    out = dict(h=Hs, f16=f16, skip=skip, hand=hand)
    with amp_ctx(amp):
        card = net.action_logits(out, abr, o)
    return out, card.float(), Hs
