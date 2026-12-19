"""CR-Kata-v2 "gate_sharp" (chen-006, MIT; simulator: Apache-2.0 port of crforge) on live matches.

The model only reads battles of its own C++ simulator (a packed frame plus a forecast of what each card would do on
each tile). So the live match is mirrored: one simulated battle runs beside it, gets every card that is played, and
before each decision its units, towers, elixir and hand are set to what the reader shows. Levels: the model knows
level 11 only, so health is passed as a share of the maximum.

agent/kata_net: the author's runtime files unchanged; libcrsim_v2.dll was compiled here from the reviewed source plus
third_party_downloads/cr_kata_v2/live_shim (the author's prebuilt DLL is not used). Its SHA-256 is checked below.
The weights are a plain .npz (numpy arrays, loaded without pickle) and are checked against their manifest.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from play_mode import SteadyTimer, check_mode

HERE = Path(__file__).resolve().parent
NET = HERE / "kata_net"
DLL_SHA256 = "20eb9c229790491d5475ecd493161cb349a797bec4b7cb9d5028eff7814e6ee7"
WEIGHTS_SHA256 = "481a3f3a082368352cbbbbb829aeac351ab31f3057e95e0b6b1c6e5506adfb64"
TOWER_TROOPS = {159000000: 0, 159000001: 1, 159000002: 2, 159000004: 3}
PLACEHOLDER = ("Knight", "Archer", "Giant", "Musketeer", "Minions", "Cannon", "Fireball", "Zap")
PLAY_DEDUP_TICKS = 30
TIEBREAK_TICK = 5990            # end of overtime: no card decides anything after it
CYCLE_PLAYS = 3                  # a card is back in hand after 4 other plays; 3 allows for one that was not seen
I = C.c_int32


class Unit(C.Structure):
    _fields_ = [(k, I) for k in ("sim_id", "side", "unit_row", "x", "y", "hp_ppm", "shield_ppm", "deploy_ms", "deploy_index")]


class Tower(C.Structure):
    _fields_ = [(k, I) for k in ("side", "king", "x", "hp_ppm")]


@dataclass
class KataLoaded:
    actor: Any
    engine: Any
    sim: Any
    policy: Any
    choose: Any
    device: str
    checkpoint_sha256: str
    is_kata: bool = True


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_kata_checkpoint(path) -> bool:
    return Path(path).suffix.lower() == ".npz"


def load_kata(path, device: str = "cpu") -> KataLoaded:
    path = Path(path)
    sha = _sha(path)
    if sha != WEIGHTS_SHA256:
        raise ValueError(f"{path.name} is not the released CR-Kata-v2 enhanced_actor file")
    if _sha(NET / "sim/build/libcrsim_v2.dll") != DLL_SHA256:
        raise ValueError("kata_net/sim/build/libcrsim_v2.dll is not the one compiled from the reviewed source")
    rt = str(NET / "runtime")
    if rt not in sys.path:
        sys.path.append(rt)
    import apex18m_decision as D
    import apex18m_torch as T
    import crsim_v4_min as S
    import json
    policy = D.Settings(**json.loads((NET / "weights/decision.json").read_text("utf-8"))["settings"])
    engine = S.CrSimV4Engine(path)
    for name, res, *args in (
        ("unit_row", I, C.c_void_p, C.c_char_p), ("tick", I, C.c_void_p), ("ended", I, C.c_void_p),
        ("play", I, C.c_void_p, I, I, I, I, I, I), ("private", I, C.c_void_p, I, I, C.c_void_p, C.c_void_p, C.c_void_p, I),
        ("sync", I, C.c_void_p, C.c_void_p, I, C.c_void_p, I, C.c_void_p, C.c_void_p), ("step", I, C.c_void_p, I),
        ("run_pending", I, C.c_void_p, I, I), ("champion", I, C.c_void_p, I, I), ("read", I, C.c_void_p, C.c_void_p, I),
    ):
        fn = getattr(engine.lib, "crsim_v2_kata_" + name)
        fn.restype, fn.argtypes = res, args
        setattr(engine.lib, "kata_" + name, fn)
    return KataLoaded(T.Apex18MActor(path, device=device), engine, S, policy, D.choose, device, sha)


def _xy(p) -> tuple[float, float]:
    if p is None:
        return 0.0, 0.0
    return (float(p.x), float(p.y)) if hasattr(p, "x") else (float(p[0]), float(p[1]))


def base_card(nm, card_id, v2_hero=None, unit: str = "") -> int:
    """Normal card id of a board unit: an evolved unit carries its evolution's id (13xxxxxx), a hero 203xxxxxx."""
    cid = int(card_id or 0)
    if cid // 1_000_000 == 13:
        from native_runner.battle_env import NR16635_EVOLUTION_FORM_TO_BASE_CARD as EVO
        return int(EVO.get(cid, 0)) or 26_000_000 + cid % 1_000_000
    if cid // 1_000_000 == 203:
        stem = unit.split("Hero")[0] if "Hero" in unit else ""      # BerserkerHero is 203000076, its card 26000102
        named = [c for c, n in nm._tables()["card_name"].items() if stem and (n == stem or stem in nm._tables()["card_places"].get(n, ()))]
        if len(named) == 1:
            return named[0]
        like = [f * 1_000_000 + cid % 1_000_000 for f in (26, 27, 28) if nm.card_name(f * 1_000_000 + cid % 1_000_000)]
        good = [c for c in like if v2_hero is None or v2_hero(nm.card_name(c))]
        return (good or like or [0])[0]
    return cid


def _places(nm, card: str, unit: str) -> bool:
    """`unit` is what the card itself puts down. Stricter than name_maps.is_card_own_object, which also takes the
    Goblins of a Goblin Drill for a new Goblin Drill."""
    if not unit:
        return True
    for p in nm._tables()["card_places"].get(card, {card}):
        stem = p.split("_")[0]                         # Furnace_rework -> Furnace_EV1
        if unit in (p, p.rstrip("s")) or unit.startswith(tuple(x + y for x in (p, p.rstrip("s"), stem) for y in ("_", "Hero"))):
            return True
    return False


def _form(unit: str) -> int:
    return 1 if "_EV" in unit else 2 if "Hero" in unit else 0


class KataSession:
    """Same calls as the bridge's other sessions: start_episode, decide, end_episode."""

    def __init__(self, loaded: KataLoaded, owner: int, deck_forms=None, seed: int | None = None, mode: str = "Hybrid") -> None:
        import name_maps
        self.L, self.owner, self.nm = loaded, int(owner), name_maps
        self.lib, self.vocab = loaded.engine.lib, loaded.engine.vocab
        self.v2 = self.vocab["name_to_v2_card"]
        self.deck_forms = tuple(deck_forms or ()) or None
        self.seed = int(time.time()) if seed is None else int(seed)
        self.mode = check_mode(mode)
        import apex18m_decision as D
        # Stochastic: the network's own chances, without the author's sharpening and finishing rule
        self.policy = D.Settings(g=1.0, o=1.0, t=1.0, s=1.0) if self.mode == "Stochastic" else loaded.policy
        self.battle = None
        self.rows: dict[str, int] = {}
        self.bases: dict = {}

    # ------------------------------------------------------------ episode
    def start_episode(self, obs: Any, initial_elixir=None) -> None:
        import apex18m_torch as T
        self.end_episode()
        self.stats: dict[str, int] = {}
        self.links: dict[int, int] = {}                # live entity id -> simulator unit id
        self.seen: set[int] = set()
        self.last_play: tuple[dict, dict] = ({}, {})   # per side: card id -> tick
        self.submitted: dict[int, int] = {}            # our card id -> tick the mirror was told to play it
        self.play_log: list[tuple[int, int]] = []      # opponent plays seen (tick, card id), for tests
        self.deploys: dict[tuple[int, int], int] = {}  # (side, card id) -> deployment number in the mirror
        self.prev_hand: set[int] = set()
        self.timer = SteadyTimer()
        self.max_gap = 0
        self.rng = T.init_seat_rng(self.seed, self.owner)
        me = self._me(obs)
        troops = {0: 0, 1: 0}
        for t in obs.towers:
            if getattr(t, "tower_kind", "") != "king":
                troops[int(t.owner)] = TOWER_TROOPS.get(int(getattr(t, "tower_troop_id", 0) or 0), 0)
        names = [self.nm.card_name(c) for c in list(me.deck)[:8]]
        forms = self.deck_forms or (0,) * 8
        evo = [i for i, n in enumerate(names) if forms[i] == 1 and n in self.v2 and self.vocab["base_to_evo"][self.v2[n]]]
        hero = [i for i, n in enumerate(names) if forms[i] == 2 and n in self.v2 and self.vocab["base_to_hero"][self.v2[n]]]
        bad = [n for n in names if n not in self.v2]
        if len(names) != 8 or bad:
            raise ValueError(f"CR-Kata-v2 does not know this deck: {bad or names}")
        self.setup = (names, evo, hero, troops)
        E = self.L.engine
        mine = E.deck_from_names(names, evo, hero, troops[self.owner])
        self.my_deck = {self.v2[n] for n in names}
        theirs = E.deck_from_names(PLACEHOLDER, (), (), troops[1 - self.owner])
        self.opp_deck, self.opp_seen = [self.v2[n] for n in PLACEHOLDER], set()
        self.battle = self.L.sim.CrSimV4Battle(E)
        self.battle.init_paired_deck(self.seed, *((mine, theirs) if self.owner == 0 else (theirs, mine)))
        self._step_to(int(obs.tick) - 1)
        self.seen.update(int(e.entity_id) for e in obs.entities)

    def _restart_mirror(self, obs, tick: int) -> None:
        """The mirror's match ended but the live one goes on: start a new mirror at the same time of the match. It knows
        the opponent's cards seen so far, but not its past plays. The next sync puts the live units and towers on it."""
        towers = [(int(t.owner), t.tower_kind, int(t.hitpoints or 0)) for t in obs.towers]
        print(f"[KATA] mirror ended at tick {tick} while the match goes on, restarted. Towers {towers}", flush=True)
        self._note("mirror_restarted")
        E, (names, evo, hero, troops) = self.L.engine, self.setup
        back = {v: k for k, v in self.v2.items()}
        mine = E.deck_from_names(names, evo, hero, troops[self.owner])
        theirs = E.deck_from_names([back[c] for c in self.opp_deck], (), (), troops[1 - self.owner])
        self.battle.close()
        self.battle = self.L.sim.CrSimV4Battle(E)
        self.battle.init_paired_deck(self.seed, *((mine, theirs) if self.owner == 0 else (theirs, mine)))
        self.links, self.deploys = {}, {}
        for t in range(50, tick, 50):                  # towers are refilled between steps, so nothing falls on the way
            self._step_to(t)
        self._step_to(tick - 1)

    def end_episode(self) -> None:
        if self.battle is not None:
            if self.stats or self.links:
                print(f"[KATA] mirror: biggest correction {self.max_gap / 1000:.1f} tiles, notes {self.stats}", flush=True)
            self.battle.close()
            self.battle = None

    def _note(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n

    def _me(self, obs):
        return next(p for p in obs.players if int(p.owner) == self.owner)

    def _step_to(self, tick: int) -> None:
        n = tick - self.lib.kata_tick(self.battle.ptr)
        if n > 0 and not self.lib.kata_ended(self.battle.ptr):
            if self.lib.kata_step(self.battle.ptr, n):
                raise RuntimeError("the simulator stopped")

    # ------------------------------------------------------------ live match -> mirror
    def _base(self, e) -> int:
        key = (e.card_id, e.native_data_global_id)
        if key not in self.bases:
            self.bases[key] = base_card(self.nm, e.card_id, lambda n: n in self.v2 and self.vocab["base_to_hero"][self.v2[n]],
                                        self.nm.entity_unit_name(e) or "")
        return self.bases[key]

    def _plays(self, obs, tick: int) -> None:
        """Cards that appeared on the board: every opponent play, and our own when the mirror did not play it already."""
        new = {}
        for e in obs.entities:
            oid = int(e.entity_id)
            if oid in self.seen or getattr(e, "owner", None) is None:
                continue
            self.seen.add(oid)
            cid, side = self._base(e), int(e.owner)
            card, unit = self.nm.card_name(cid), self.nm.entity_unit_name(e) or ""
            if not card or card not in self.v2 or not _places(self.nm, card, unit):
                continue
            pos, ps = e.position, getattr(e, "projectile_state", None)
            if e.max_hitpoints is None and cid // 1_000_000 != 28:
                continue                               # a shot of a unit on the board, not a card
            if ps is not None:
                if getattr(ps, "target_position", None) is not None:
                    pos = ps.target_position
                elif getattr(e, "movement_target", None) is not None:
                    pos = e.movement_target
                else:
                    self._note("spell_without_target")
            form = {13: 1, 203: 2}.get(int(e.card_id) // 1_000_000) or _form(unit)
            new.setdefault((side, cid), []).append((_xy(pos), form))
        for (side, cid), got in new.items():
            last, mine = self.last_play[side], side == self.owner
            if mine and tick - self.submitted.get(cid, -999) < 120:
                last[cid] = tick
                continue                               # our own move, already played in the mirror
            if tick - last.get(cid, -999) < PLAY_DEDUP_TICKS:
                continue
            if cid in last and len({c for c, t in last.items() if t > last[cid]}) < CYCLE_PLAYS:
                self._note("repeat_ignored")           # not back in hand yet: something the card spawned
                continue
            last[cid] = tick
            v2 = self.v2[self.nm.card_name(cid)]
            x = sum(p[0] for p, _ in got) / len(got)
            y = sum(p[1] for p, _ in got) / len(got)
            spare = 0
            if not mine:
                self.play_log.append((tick, cid))
                if v2 in self.opp_deck:
                    spare = self.opp_deck.index(v2)
                else:
                    spare = next((i for i in range(8) if i not in self.opp_seen), 0)
                    self.opp_deck[spare] = v2
                self.opp_seen.add(spare)
            elif v2 not in self.my_deck:
                continue
            r = self.lib.kata_play(self.battle.ptr, side, v2, max(f for _, f in got), int(x), int(y), spare)
            self._note(("own" if mine else "opp") + ("_plays" if r >= 0 else "_play_refused"))
            if r >= 0:
                self.deploys[(side, cid)] = r

    def _hand(self, me):
        """Card id of each of the 4 hand places, None while a place waits for its new card (me.hand closes that gap)."""
        out = [None] * 4
        for card, slot in ((getattr(me, "metadata", None) or {}).get("hand_slot_by_card") or {}).items():
            if 0 <= int(slot) < 4:
                out[int(slot)] = int(card)
        return out

    def _sync(self, obs, tick: int) -> None:
        me, b = self._me(obs), self.battle.ptr
        hand = self._hand(me)
        held = {c for c in hand if c}
        for cid in self.prev_hand - held:         # our card was played: the mirror plays it now
            self.lib.kata_run_pending(b, self.owner, self.v2[self.nm.card_name(cid)])
        self.prev_hand = held
        self._plays(obs, tick)
        self._step_to(tick)
        rt = (getattr(me, "metadata", None) or {}).get("hand_runtime_by_slot") or {}
        ids = [self.v2[self.nm.card_name(c)] if c else 0 for c in hand]
        ready = [int((rt.get(str(i)) or {}).get("form_code", 0) == 1) for i in range(4)]
        rest = [self.v2[self.nm.card_name(c)] for c in me.deck if int(c) not in held]
        nxt = me.next_card
        if nxt is not None and not isinstance(nxt, int):
            nxt = nxt.card_id
        nv = self.v2.get(self.nm.card_name(nxt) or "") if nxt else None
        if nv in rest:
            rest.remove(nv)
            rest.insert(0, nv)
        if self.lib.kata_private(b, self.owner, int(float(me.elixir_exact or 0.0) * 10000), (I * 4)(*ids),
                                 (I * 4)(*ready), (I * 8)(*rest[:8]), min(8, len(rest))):
            self._note("hand_refused")
        units, live = [], []
        for e in obs.entities:
            if getattr(e, "owner", None) is None or str(e.entity_kind).lower() == "projectile":
                continue                               # other kinds are not checked: evolved units and heroes read "unknown",
                                                       # "hero" or "spell"; what has health is a unit
            hp, mx = e.hitpoints, e.max_hitpoints
            if mx is None or hp is None or hp <= 0:
                continue
            name = self.nm.entity_unit_name(e) or ""
            if name not in self.rows:
                self.rows[name] = self.lib.kata_unit_row(self.L.engine.ptr, name.encode())
            if self.rows[name] < 0:
                self._note("unknown_unit:" + name)
                continue
            dep = getattr(e, "deployment_runtime", None) or {}
            ms = dep.get("remaining_native_ms") if hasattr(dep, "get") else None
            x, y = _xy(e.position)
            ss = getattr(e, "shield_state", None)
            smax = float(getattr(ss, "max_hitpoints", 0) or 0) if ss is not None else 0.0
            shield = -1 if e.shield is None else 0 if e.shield <= 0 else int(1e6 * min(1.0, e.shield / smax)) if smax else -1
            oid = int(e.entity_id)
            units.append(Unit(self.links.get(oid, -1), int(e.owner), self.rows[name], int(x), int(y),
                              int(1e6 * min(1.0, hp / mx)), shield, -1 if ms is None else int(ms),
                              self.deploys.get((int(e.owner), self._base(e)), -1)))
            live.append(oid)
        towers, awake = [], (I * 2)(0, 0)
        for t in obs.towers:
            king = t.tower_kind == "king"
            if king and "activated" in (getattr(t, "status", ()) or ()):
                awake[int(t.owner)] = 1
            towers.append(Tower(int(t.owner), int(king), int(_xy(t.position)[0]),
                                int(1e6 * max(0.0, min(1.0, (t.hitpoints or 0) / max(1.0, t.max_hitpoints or 1))))))
        ua, out = (Unit * max(1, len(units)))(*units), (I * 5)()
        rc = self.lib.kata_sync(b, ua, len(units), (Tower * max(1, len(towers)))(*towers), len(towers), awake, out)
        if rc < 0:
            raise RuntimeError("the simulator refused the live units")
        self.links = {oid: ua[i].sim_id for i, oid in enumerate(live) if ua[i].sim_id > 0}
        for key, v in zip(("linked", "added", "removed", "no_room"), out):
            if v:
                self._note(key, v)
        self.max_gap = max(self.max_gap, out[4])

    # ------------------------------------------------------------ decision
    def _live_cells(self, obs, slot: int, even: bool):
        """The game's own legal tiles for this hand slot, in the model's view [576], or None when not read."""
        try:
            m = obs.action_mask.placement_masks.get(str(slot))
            rows = np.asarray(m.get("row_major"), dtype=bool)
        except Exception:
            return None
        if rows.shape != (32, 18):
            return None
        view = rows if self.owner == 0 else rows[::-1, ::-1]
        if even:                                       # the model names the building's centre corner, the game the cell before it
            out = np.zeros_like(view)
            out[1:, 1:] = view[:-1, :-1]
            view = out
        return view.reshape(-1)

    def _best(self, w, o, tile, legal, cells, p, force: bool) -> tuple[int, int]:
        """Deterministic: the author's finishing-spell rule, else the top card on its top tile when the timer says so."""
        import apex18m_decision as D
        special = D._finish(w, o, tile, legal, cells, self.policy.finish) if self.policy.finish else None
        if special is not None:
            self.timer.wish = 0.0
            return int(special[0]), int(special[1])
        if not self.timer.fire(sum(p[1:]), force and bool(legal.any())) or not legal.any():
            return 0, 0
        slot = 1 + int(np.argmax(np.where(legal, np.asarray(p[1:]), -1.0)))
        return slot, int(np.argmax(np.where(cells[slot - 1], tile[slot - 1], -np.inf))) if slot < 5 else 0

    def decide(self, obs: Any, force_act: bool = False) -> Any:
        import torch
        from native_runner.contracts import ActionKind, ActionV1, TargetKind
        t0, tick = time.monotonic(), int(obs.tick)
        wait = [ActionV1(owner=self.owner, kind=ActionKind.WAIT)]
        hand = self._hand(self._me(obs))
        hand_names = [self.nm.card_name(c) if c else None for c in hand]

        def result(actions, p_act=0.0, p_ab=0.0, slots=(0.0,) * 4, legal=(False,) * 6, chosen=None):
            viz = {"act_prob": p_act, "ability_prob": p_ab, "chosen_slot": chosen,
                   "ab_legal": int(sum(map(bool, legal[4:]))), "ab_sources": len(obs.action_mask.ability_sources or ()),
                   "slots": [{"slot": k, "card": hand_names[k] or f"Slot {k + 1}", "prob": float(slots[k]),
                              "playable": bool(legal[k])} for k in range(4)]}
            return SimpleNamespace(inference_ms=(time.monotonic() - t0) * 1000.0, decoded=SimpleNamespace(actions=actions), viz=viz)

        if self.lib.kata_ended(self.battle.ptr):
            if tick < TIEBREAK_TICK:
                self._restart_mirror(obs, tick)
            if self.lib.kata_ended(self.battle.ptr):
                self._note("mirror_ended_early")
                return result(wait)
        self._sync(obs, tick)
        w, o, fault = self.battle.extract_obs_v4_public(self.owner)
        if fault:
            self._note("fault")
            return result(wait)
        flags = int(w[176])
        legal = np.array([bool(flags >> i & 1) for i in range(6)])
        cells = np.unpackbits(w[104:176].view("u1"), bitorder="little").reshape(4, 576).astype(bool)
        even = [bool(flags >> (8 + i) & 1) for i in range(4)]
        playable = list(obs.action_mask.hand_slots or ())[:4] + [False] * 4
        if "hand_costs" in (getattr(self._me(obs), "metadata", None) or {}):    # the bridge lists held cards only, no gaps
            it = iter(playable)
            playable = [next(it) if c else False for c in hand]
        for k in range(4):
            if legal[k]:
                m = self._live_cells(obs, k, even[k])
                if m is not None:
                    cells[k] &= m
                legal[k] = bool(playable[k]) and cells[k].any()
        sources = {int(s) for s in (obs.action_mask.ability_sources or ())}
        back = {v: k for k, v in self.links.items()}
        ability = [back.get(self.lib.kata_champion(self.battle.ptr, self.owner, k)) for k in range(2)]
        for k in range(2):
            legal[4 + k] = bool(legal[4 + k]) and ability[k] in sources
        z, tile = self.L.actor.forward_batch(w, o)
        z, tile = z[0], tile[0]
        import apex18m_decision as D
        if force_act and legal.any():
            z = np.array(z, copy=True)
            z[0] = -1e8
        with torch.inference_mode():
            g = D.gate_logits(z, legal, flags, int(w[186]), self.policy)
            g[1:].masked_fill_(~torch.from_numpy(legal), -torch.inf)
            p = g.softmax(0).tolist()
            if self.mode == "Deterministic":
                slot, pos = self._best(w, o, tile, legal, cells, p, force_act)
            else:
                slot, pos, self.rng = self.L.choose(w, o, z, tile, legal, cells, self.rng, self.policy)
        act = sum(p[1:5])
        shown = [p[1 + k] / act if act > 1e-6 else 0.0 for k in range(4)]
        if slot == 0:
            return result(wait, act, sum(p[5:]), shown, legal)
        ok, reason = self.battle.submit_action(self.owner, slot, pos)
        if not ok:
            self._note(f"mirror_refused_{reason}")     # the live game still decides
        elif slot < 5 and hand[slot - 1]:
            self.submitted[hand[slot - 1]] = tick
        if slot >= 5:
            return result([ActionV1(owner=self.owner, kind=ActionKind.ACTIVATE_ABILITY, source_entity=int(ability[slot - 5]),
                                    metadata={"ability_slot": slot - 4})], act, sum(p[5:]), shown, legal)
        tx, ty, sign = pos % 18, pos // 18, 1.0 if self.owner == 0 else -1.0
        if even[slot - 1]:
            tx, ty = tx - 1, ty - 1
        col, row = (tx, ty) if self.owner == 0 else (17 - tx, 31 - ty)
        return result([ActionV1(owner=self.owner, kind=ActionKind.PLAY_CARD, hand_slot=slot - 1, target_kind=TargetKind.GRID,
                                target_grid=(int(col), int(row)),
                                subcell_offset=(0.5 * sign, 0.5 * sign) if even[slot - 1] else None)],
                      act, sum(p[5:]), shown, legal, slot - 1)
