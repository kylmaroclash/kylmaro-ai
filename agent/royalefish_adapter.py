"""RoyaleFish 12.67M models (fabiospalla9-tech/RoyaleFish, Apache-2.0) on the Kylmaro AI bridge.

FRIENDLY BATTLES ONLY. The RoyaleFish author forbids ladder / ranked / online use. The bridge therefore never
starts a battle (no Battle / Play Again taps) while one of these models is loaded: it only plays the friendly
battles the user starts himself.

Inputs follow RoyaleFish's own encoder, conversion/prepare_dataset.py::encode and training/league.py::encode:

  E  [n, 20]  card, unit type, form, mine, x, y, hp, maxhp, flying, deploying, attacking, tower, stun,
              knockback, shield, charged, buffs, ability windup, ability active, spell
  G  [25]     elixir, tick, overtime, 6 tower HP, elixir rate, 3 x (button ready, active, cost), 3 x (enemy ready, active)
  H  [8, 3]   4 hand cards + next card (card, form, evo %), 3 ability buttons (card, 2, 0)
  M  [m, 7]   play history: card, form, mine, x, y, age, valid  (enemy plays only once they landed)

The model always sees itself at the bottom (own half = rows 0..14): side 1 is mirrored, as in training.
It was trained to decide every 10 ticks (0.5 s), one action per decision, cards landing at tile centres.

Known gap: RoyaleSim's unit-type table (244 rows) is not in the RoyaleFish repo. When
third_party/royalefish12m/units.json is present (exported once from royalesim 0.1.55) units get their real
row; otherwise every unit uses row 0 and the log says so once. The card name, HP, flying, etc. still reach
the model, so it plays, but it cannot tell apart units of the same card.
"""
from __future__ import annotations

import json
import math
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
RF_DIR = HERE / "third_party" / "royalefish12m"
DECISION_TICKS_RF = 10        # rl_env.DECISION_TICKS: one decision every 0.5 s
LAND = 20                     # rl_env.COMMAND_DELAY: a card lands 20 ticks after the command
MAXE, MAXH = 64, 160
WAIT_LOG = math.log(4.0)      # league_common.WAIT_LOG
T = 0.5                       # league_common.T
FRIENDLY_ONLY_NOTE = "This model should only be played against in friendly battles."


def is_royalefish_checkpoint(path: str | Path) -> bool:
    """A RoyaleFish 12.67M file: a bare state dict with `tau` and `net.cls` (NetB)."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                if name.endswith("data.pkl"):
                    blob = zf.read(name)
                    return b"tau" in blob and b"net.cls" in blob and b"net.mem_slot.weight" in blob
    except Exception:
        pass
    return False


class RoyaleFishLoaded:
    is_royalefish = True

    def __init__(self, net, tau: float, vocab: list[str], units: dict[str, int] | None, device: str,
                 checkpoint_sha256: str = "") -> None:
        self.net, self.tau, self.vocab, self.units, self.device = net, tau, vocab, units, device
        self.model = net                                   # the bridge's generic name for the network
        self.checkpoint_sha256 = checkpoint_sha256         # written to identity.json / result.json
        self.vid = {n: i for i, n in enumerate(vocab)}


def load_royalefish(path: str | Path, device: str = "cpu") -> RoyaleFishLoaded:
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("royalefish12m_model", RF_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                                   # type: ignore[union-attr]
    meta = json.loads((RF_DIR / "meta.json").read_text())
    sd = torch.load(str(path), map_location=device, weights_only=True)   # tensors only: no code runs
    net = mod.NetB(len(meta["vocab"]), meta["units"], meta["g_w"]).to(device)
    net.load_state_dict({k[4:]: v.float() for k, v in sd.items() if k.startswith("net.")})
    units = None
    if (RF_DIR / "units.json").exists():
        names = json.loads((RF_DIR / "units.json").read_text())
        units = {str(n): i for i, n in enumerate(names)}
    import hashlib
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return RoyaleFishLoaded(net.eval(), float(sd["tau"]), meta["vocab"], units, device, checkpoint_sha256=sha)


def _enum(v: Any) -> str:
    return str(getattr(v, "value", v) or "")


class RoyaleFishSession:
    """Drop-in for PolicySessionV4: start_episode / decide / end_episode, `raw` set by the bridge."""

    decision_ticks = DECISION_TICKS_RF

    def __init__(self, loaded: RoyaleFishLoaded, owner: int, mode: str = "Hybrid") -> None:
        import name_maps
        from play_mode import SteadyTimer, check_mode
        self.L = loaded
        self.owner = int(owner)
        # RoyaleFish is a sampled policy: league_common._act draws the play/wait gate, the card and the cell
        # (Categorical(...).sample()). Taking the top choice instead made it wait at 9-10 elixir (play chance
        # >50% in only 9% of decisions) and repeat one tile per card (Bats/Knight/Skeletons all at (8, 0)).
        # Hybrid is that author's setting. Deterministic rolls no dice; its SteadyTimer avoids the waiting.
        self.mode = check_mode(mode)
        self.sample = self.mode != "Deterministic"
        self.temp = 1.0 if self.mode == "Stochastic" else T
        self.timer = SteadyTimer()
        self.nm = name_maps
        self.raw: dict | None = None
        self.notes: dict[str, int] = {}
        self._said_units = False
        self._reset()

    # ------------------------------------------------------------------ episode
    def _reset(self) -> None:
        self.history: list[tuple[int, int, str, int, float, float]] = []   # (tick, owner, card, form, x, y) native
        self.seen_ids: set[int] = set()
        self.last_tick = -10 ** 9

    def start_episode(self, obs: Any, initial_elixir: dict | None = None) -> None:
        self._reset()
        for e in getattr(obs, "entities", ()) or ():      # already on the board when we join: not plays we saw
            self.seen_ids.add(int(e.entity_id))

    def end_episode(self) -> None:
        if self.notes:
            print(f"[RoyaleFish] match notes: {self.notes}", flush=True)
        self._reset()

    def _note(self, key: str) -> None:
        self.notes[key] = self.notes.get(key, 0) + 1

    # ------------------------------------------------------------------ helpers
    def _vid(self, card_id: Any) -> int:
        name = self.nm.card_name(card_id)
        if name is None:
            return self.L.vid["<unknown>"]
        return self.L.vid.get(name, self.L.vid["<unknown>"])

    def _frame(self, x: float, y: float) -> tuple[float, float]:
        """Native position -> the model's frame (itself at the bottom)."""
        return (18000.0 - x, 32000.0 - y) if self.owner == 1 else (x, y)

    def _unit_row(self, entity: Any) -> int:
        if self.L.units is None:
            if not self._said_units:
                print("[RoyaleFish] unit-type table missing (third_party/royalefish12m/units.json): units use row 0",
                      flush=True)
                self._said_units = True
            return 0
        name = self.nm.entity_unit_name(entity)
        idx = self.L.units.get(str(name)) if name else None
        return idx + 1 if idx is not None else 0

    def _player(self, obs: Any, owner: int) -> Any:
        return next((p for p in getattr(obs, "players", ()) or () if int(p.owner) == owner), None)

    # ------------------------------------------------------------------ history (plays both sides)
    def _track_plays(self, obs: Any, tick: int) -> None:
        for e in getattr(obs, "entities", ()) or ():
            eid = int(e.entity_id)
            if eid in self.seen_ids:
                continue
            self.seen_ids.add(eid)
            if e.owner is None or int(e.owner) == self.owner or e.card_id is None:
                continue                                    # own plays are recorded when we send them
            card = self.nm.card_name(e.card_id)
            if not card or not self.nm.is_card_own_object(card, self.nm.entity_unit_name(e)):
                continue
            if any(h[1] == int(e.owner) and h[2] == card and tick - h[0] < 15 for h in self.history[-8:]):
                continue                                    # several units of one card = one play
            x, y = float(e.position[0]), float(e.position[1])
            form = 1 if getattr(e, "evolution_state", None) is not None else 0
            self.history.append((tick - LAND, int(e.owner), card, form, x, y))   # it landed now: played LAND ago
        del self.history[:-MAXH]

    # ------------------------------------------------------------------ encoder (prepare_dataset.encode)
    def _entity_row(self, e: Any) -> list[float] | None:
        kind = str(getattr(e, "entity_kind", ""))
        if kind in ("projectile", "effect", "unknown"):
            return None
        x, y = self._frame(float(e.position[0]), float(e.position[1]))
        hp = float(e.hitpoints or 0.0)
        mhp = float(e.max_hitpoints or max(hp, 1.0))
        unit = self.nm.entity_unit_name(e)
        dep = getattr(e, "deployment_runtime", None) or {}
        deploying = 1.0 if (isinstance(dep, dict) or hasattr(dep, "get")) and dep.get("phase") == "deploying" else 0.0
        att = getattr(e, "attack_state", None)
        attacking = 1.0 if att is not None and _enum(att.phase) in ("windup", "release", "backswing", "channel") else 0.0
        effects = [(_enum(s.kind), s) for s in (getattr(e, "effect_states", ()) or ())]
        stun = 1.0 if any(k in ("stun", "freeze") for k, _ in effects) else 0.0
        knock = 1.0 if any(k in ("knockback", "pull") for k, _ in effects) else 0.0
        buffs = sum(1 for k, _ in effects if k in ("buff", "rage", "haste", "shield"))
        shield = 1.0 if (e.shield or 0) > 0 else 0.0
        charged = 1.0 if att is not None and _enum(att.phase) == "charging" else 0.0
        abil = [_enum(a.phase) for a in (getattr(e, "ability_states", ()) or ())]
        form = 2 if abil else (1 if getattr(e, "evolution_state", None) is not None else 0)
        fly = 1.0 if self.nm.is_airborne(unit, getattr(e, "native_data_global_id", None)) else 0.0
        mine = 1.0 if e.owner is not None and int(e.owner) == self.owner else 0.0
        if kind == "spell":
            return [self._vid(e.card_id), 0, 0, mine, x / 18000, y / 32000, 1.0, 0.0, 0, 1.0, 0, 0, 0, 0, 0, 0,
                    0.0, 0, 0, 1.0]
        return [self._vid(e.card_id), self._unit_row(e), form, mine, x / 18000, y / 32000, hp / max(1.0, mhp),
                math.log1p(max(mhp, 0.0)) / 9, fly, deploying, attacking, 0.0, stun, knock, shield, charged,
                min(buffs, 4) / 4, 1.0 if "casting" in abil else 0.0, 1.0 if "active" in abil else 0.0, 0.0]

    def encode(self, obs: Any, raw: dict | None) -> tuple:
        import numpy as np
        tick = int(obs.tick)
        now = tick + LAND
        rows: list[list[float]] = []
        towers = list(getattr(obs, "towers", ()) or ())
        for t in towers:
            if float(t.hitpoints) <= 0:
                continue
            x, y = self._frame(float(t.position[0]), float(t.position[1]))
            king = t.tower_kind == "king"
            rows.append([self.L.vid["<king>" if king else "<princess>"], 0, 0, 1.0 if int(t.owner) == self.owner else 0.0,
                         x / 18000, y / 32000, float(t.hitpoints) / max(1.0, float(t.max_hitpoints)),
                         math.log1p(max(float(t.max_hitpoints), 0.0)) / 9, 0, 0, 0, 1.0, 0, 0,
                         1.0 if float(t.shield or 0) > 0 else 0.0, 0, 0, 0, 0, 0])
        for e in getattr(obs, "entities", ()) or ():
            r = self._entity_row(e)
            if r is not None:
                rows.append(r)
        rows.sort(key=lambda r: (r[11] == 0.0, r[19], abs(r[5] * 32000 - 16000)))
        rows = rows[:MAXE]
        E = np.zeros((max(1, len(rows)), 20), np.float32)
        if rows:
            E[:len(rows)] = np.array(rows, np.float32)

        # globals: tower HP in RoyaleSim order (king, princess, princess) per side, own side first
        def side_hp(owner: int) -> list[float]:
            mine = [t for t in towers if int(t.owner) == owner]
            king = [float(t.hitpoints) for t in mine if t.tower_kind == "king"]
            princ = sorted((t for t in mine if t.tower_kind != "king"), key=lambda t: float(t.position[0]))
            p = [max(0.0, float(t.hitpoints)) for t in princ][:2]
            return [max(0.0, king[0]) if king else 0.0] + p + [0.0] * (2 - len(p))
        th = side_hp(self.owner) + side_hp(1 - self.owner)
        maxk, maxp = max(th[0], th[3], 1.0), max(th[1], th[2], th[4], th[5], 1.0)
        me = self._player(obs, self.owner)
        op = self._player(obs, 1 - self.owner)
        elixir = float((getattr(me, "elixir_exact", None) or getattr(me, "elixir_visible", None) or 0.0) if me else 0.0)
        rate = float(getattr(getattr(obs, "time", None), "elixir_multiplier", 1.0) or 1.0)
        overtime = 1.0 if tick >= 3600 else 0.0
        g = [elixir * 1000 / 10000, now / 7200, overtime, th[0] / maxk, th[1] / maxp, th[2] / maxp,
             th[3] / maxk, th[4] / maxp, th[5] / maxp, rate / 3]
        buttons = [[0, 0]] * 3
        ready = 0
        sources = list(getattr(obs.action_mask, "ability_sources", ()) or ())
        my_ab = list(getattr(me, "ability_runtime_states", ()) or ()) if me else []
        for k in range(3):
            a = my_ab[k] if k < len(my_ab) else None
            cost = float(a.elixir_cost or 0.0) if a is not None else 0.0
            ok = bool(a is not None and (a.available or _enum(a.phase) == "ready") and cost <= elixir
                      and (a.source_entity in sources if a.source_entity is not None else bool(sources)))
            ready |= (1 << k) if ok else 0
            g += [1.0 if ok else 0.0, 1.0 if a is not None and _enum(a.phase) in ("active", "casting") else 0.0,
                  cost / 10]
            if a is not None:
                src = next((e for e in obs.entities if int(e.entity_id) == int(a.source_entity or -1)), None)
                buttons[k] = [self._vid(src.card_id) if src is not None else self.L.vid["<unknown>"], 2]
        op_ab = list(getattr(op, "ability_runtime_states", ()) or ()) if op else []
        for k in range(3):
            a = op_ab[k] if k < len(op_ab) else None
            g += [1.0 if a is not None and (a.available or _enum(a.phase) == "ready") else 0.0,
                  1.0 if a is not None and _enum(a.phase) in ("active", "casting") else 0.0]
        G = np.array(g[:25] + [0.0] * (25 - len(g)), np.float32)

        # hand: 4 cards + next card; form from the reader's hand entries, evolution progress from the player state
        hand_ids = list(getattr(me, "hand", ()) or ())[:4] if me else []
        nxt = getattr(me, "next_card", None) if me else None
        forms = {}
        try:
            for h in next(p for p in (raw or {}).get("players") or () if int(p.get("owner", -1)) == self.owner).get("hand") or ():
                fc = h.get("formCode")
                if fc is None and h.get("cardParameter") is not None:
                    fc = int(h["cardParameter"]) & 0xF
                forms[int(h.get("handIndex", -1))] = int(fc) if fc in (0, 1, 2) else 0
        except (StopIteration, TypeError, ValueError):
            pass
        evo = {int(s.card_id): s for s in (getattr(me, "evolution_runtime_states", ()) or ())} if me else {}
        H = np.zeros((8, 3), np.int64)
        for k, cid in enumerate(hand_ids + [nxt]):
            if cid is None or int(cid) < 0 or k > 4:
                continue
            s = evo.get(int(cid))
            pct = 0
            if s is not None and s.cycle_required:
                done = (s.cycle_required - (s.cycle_remaining or 0))
                pct = int(100 * min(done / max(s.cycle_required, 1), 1))
            H[k] = [self._vid(cid), forms.get(k, 1 if (s is not None and s.ready) else 0), pct]
        for k, b in enumerate(buttons):
            H[5 + k] = [b[0], b[1], 0]

        # history: own plays at once, enemy plays once landed (league.encode)
        mrows = []
        for (tk, tm, card, f, x, y) in self.history[-MAXH:]:
            land = tk + LAND
            mine = tm == self.owner
            if not mine and land > now - LAND:
                continue
            mx, my = self._frame(x, y)
            mrows.append([self.L.vid.get(card, 3), f, 1.0 if mine else 0.0, mx / 18000, my / 32000, (now - land) / 600, 1.0])
        M = np.array(mrows, np.float32).reshape(-1, 7) if mrows else np.zeros((1, 7), np.float32)

        allowed = list(getattr(obs.action_mask, "hand_slots", ()) or ())
        A = [bool(allowed[k]) if k < len(allowed) else False for k in range(4)]
        return E, len(rows), G, H, M, ready, A

    # ------------------------------------------------------------------ decision
    ANYWHERE = {"Miner", "GoblinDrill", "GoblinBarrel"}      # league.py: catalogue kinds 2, 4, 5

    def _trained_cells(self, card: str | None):
        """The cells RoyaleFish could pick in training (league.py S + own_mask): its own half, plus the whole
        board for spells, Goblin Barrel, Miner and Drill. Never the enemy side for troops, even with a tower down."""
        import torch
        m = torch.zeros(576, dtype=torch.bool)
        m[:15 * 18] = True
        kind = self.nm._tables()["card_kind"].get(str(card)) if card else None
        if kind == "spell" or card in self.ANYWHERE:
            m[:] = True
        return m

    def _cell_mask(self, obs: Any, slot: int, card: str | None = None):
        """Training's cells for this card, kept only where the bridge says a tap is legal now, in the model's frame."""
        import torch
        trained = self._trained_cells(card)
        pm = (getattr(obs.action_mask, "placement_masks", None) or {}).get(str(slot))
        rows = pm.get("row_major") if pm is not None else None
        if rows is None:
            return trained
        legal = torch.zeros(576, dtype=torch.bool)
        for r in range(32):
            for c in range(18):
                nc, nr = (17 - c, 31 - r) if self.owner == 1 else (c, r)
                if rows[nr][nc]:
                    legal[r * 18 + c] = True
        both = trained & legal
        if both.any():
            return both
        self._note("no_trained_legal_cell")
        return legal if legal.any() else trained

    def decide(self, obs: Any, force_act: bool = False) -> Any:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from native_runner.contracts import ActionKind, ActionV1, TargetKind

        t0 = time.monotonic()
        tick = int(obs.tick)
        wait = [ActionV1(owner=self.owner, kind=ActionKind.WAIT)]
        self._track_plays(obs, tick)
        if tick - self.last_tick < DECISION_TICKS_RF - 2:      # reads are paced at 10 ticks; allow jitter
            return SimpleNamespace(inference_ms=0.0, decoded=SimpleNamespace(actions=wait), viz=None)
        self.last_tick = tick
        E, n, G, H, M, ready, A = self.encode(obs, self.raw)
        dev = self.L.device
        f = lambda a, ty: torch.as_tensor(np.asarray(a), device=dev).to(ty)[None]   # noqa: E731
        with torch.inference_mode():
            h, lg = self.L.net(f(E, torch.float32), torch.tensor([max(1, n)], device=dev), f(G, torch.float32),
                               f(H, torch.long), f(M, torch.float32), torch.tensor([int(ready)], device=dev))
            lg = lg.float().clone()
            Am = torch.tensor([A], dtype=torch.bool, device=dev)
            lg[:, 1:5] = lg[:, 1:5].masked_fill(~Am, -1e4)
            act = lg[:, 1:]
            if not self.sample:                            # the top choice must be playable, or it would be picked forever
                src = getattr(obs.action_mask, "ability_sources", ()) or ()
                for k in range(4, act.shape[1]):
                    if not src or not (int(ready) >> (k - 4)) & 1:
                        act[:, k] = -1e4
            z = torch.logsumexp(act, -1) - (lg[:, 0] + WAIT_LOG)
            tau = min(max(self.L.tau, 1e-4), 1 - 1e-4)
            x = (z - math.log(tau / (1 - tau))) / self.temp
            p_play = float(torch.sigmoid(x)[0])
            probs = F.softmax(act / self.temp, -1)[0]
            can = any(A) or bool((act[0, 4:] > -1e3).any())
            play = ((torch.rand(()) < p_play).item() if self.sample
                    else self.timer.fire(p_play if can else 0.0, force_act and any(A)))
            if force_act and any(A):
                play = True
            choice = int(torch.multinomial(probs, 1)[0]) if self.sample else int(torch.argmax(probs))
        slots = []
        names = list(getattr(self._player(obs, self.owner), "hand", ()) or ())[:4]
        for k in range(4):
            slots.append({"slot": k, "card": (self.nm.card_name(names[k]) if k < len(names) else None) or f"Slot {k + 1}",
                          "prob": float(probs[k]) * p_play, "playable": A[k]})
        viz = {"act_prob": p_play, "ability_prob": float(probs[4:].sum()) * p_play, "chosen_slot": None, "slots": slots}
        if not play:
            return SimpleNamespace(inference_ms=(time.monotonic() - t0) * 1000, decoded=SimpleNamespace(actions=wait), viz=viz)
        if choice >= 4:                                    # ability button 0..2
            sources = list(getattr(obs.action_mask, "ability_sources", ()) or ())
            if not sources or not (int(ready) >> (choice - 4)) & 1:
                self._note("ability_not_ready")
                return SimpleNamespace(inference_ms=(time.monotonic() - t0) * 1000, decoded=SimpleNamespace(actions=wait), viz=viz)
            k = min(choice - 4, len(sources) - 1)
            action = ActionV1(owner=self.owner, kind=ActionKind.ACTIVATE_ABILITY, source_entity=int(sources[k]),
                              metadata={"ability_slot": k + 1})
            return SimpleNamespace(inference_ms=(time.monotonic() - t0) * 1000, decoded=SimpleNamespace(actions=[action]), viz=viz)
        slot = choice
        if not A[slot]:
            self._note("slot_not_playable")
            return SimpleNamespace(inference_ms=(time.monotonic() - t0) * 1000, decoded=SimpleNamespace(actions=wait), viz=viz)
        with torch.inference_mode():
            cl = self.L.net.pos_logits(h, torch.tensor([slot], device=dev)).float()[0] / self.temp
            _card = self.nm.card_name(names[slot]) if slot < len(names) else None
            cl = cl.masked_fill(~self._cell_mask(obs, slot, _card).to(dev), -1e9)
            cell = int(torch.multinomial(F.softmax(cl, -1), 1)[0]) if self.sample else int(torch.argmax(cl))
        cx, cy = cell % 18, cell // 18
        col, row = (17 - cx, 31 - cy) if self.owner == 1 else (cx, cy)
        card = self.nm.card_name(names[slot]) if slot < len(names) else None
        if card:
            self.history.append((tick, self.owner, card, int(H[slot][1]), col * 1000 + 500.0, row * 1000 + 500.0))
        viz["chosen_slot"] = slot
        action = ActionV1(owner=self.owner, kind=ActionKind.PLAY_CARD, hand_slot=slot, target_kind=TargetKind.GRID,
                          target_grid=(col, row))
        return SimpleNamespace(inference_ms=(time.monotonic() - t0) * 1000, decoded=SimpleNamespace(actions=[action]), viz=viz)
