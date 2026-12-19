"""crforge battle <-> the live bridge's frame, for Plan C training and exams.

Same code as crforge-work/sim_planc.py (tested: 70 matches, 0 faults, 0 refused moves, every card, evolutions),
plus one unit-name alias: crforge's data has a few characters Plan C's unit list does not (BarrelGoblin, the
Goblin Barrel's goblins), whose table row carries the name of a character it does know (Name = "Goblin": same
stats). The model's input itself is built by the bridge's own session code (cr_rl_adapter.CrRlSession.encode),
so training sees exactly what the live app sees.
"""
import json
import os
from types import SimpleNamespace

import numpy as np

from planc_adapter import PlanCSession  # noqa: E402  (agent dir must be on sys.path; adds cr_ai)
from cr_ai.env import tables as T_cr  # noqa: E402
from cr_ai.env.engine_adapter import CLS_BUILDING, CLS_KING, CLS_PROJ, CLS_SPELL, CLS_TOWER, CLS_TROOP, UNIT_DTYPE  # noqa: E402
from cr_rl_adapter import _status_vector  # noqa: E402
from native_runner.contracts import ActionKind  # noqa: E402

FURNACE = ["FirespiritHut", "ElectroWizard", "GiantSkeleton", "Assassin", "RageBarbarian", "BattleRam", "Heal", "Arrows"]
FURNACE_FORMS = {"FirespiritHut": "evo", "BattleRam": "evo", "ElectroWizard": "hero"}


def skip_unused_raster():
    """Plan C never reads the board image (gi / gf are not in PLANC_KEYS), so training does not draw it. Call it in a
    training or exam process only; the live app is not touched."""
    from planc_adapter import PLANC_KEYS
    from cr_ai.env import rasterize as R
    assert "gi" not in PLANC_KEYS and "gf" not in PLANC_KEYS
    empty = (np.zeros((1,), np.int16), np.zeros((1,), np.float32))
    R.rasterize = lambda units, p, *a, **k: empty


class LazyMask:
    """{"row_major": rows} as the reader gives it, turned into lists only when the session asks for it."""

    def __init__(self, world):
        self.world = world

    def get(self, key, default=None):
        return self.world.tolist() if key == "row_major" else default


def ability_costs(tables_dir):
    d = json.load(open(os.path.join(tables_dir, "character_abilities.json"), encoding="utf-8"))
    rows = d.get("rows", d)
    return {k: int((r.get("columns") or {}).get("ManaCost", 0) or 0) for k, r in rows.items()}


def unit_aliases(tables_dir, uvoc):
    """crforge character rows Plan C's unit list lacks -> a known unit with the same in-game Name."""
    out = {}
    for t in ("characters", "buildings", "projectiles", "area_effect_objects"):
        p = os.path.join(tables_dir, t + ".json")
        if not os.path.exists(p):
            continue
        rows = json.load(open(p, encoding="utf-8"))["rows"]
        for k, r in rows.items():
            if k in uvoc or k.split("_")[0] in uvoc:
                continue
            nm = (r.get("columns") or {}).get("Name")
            if isinstance(nm, str) and nm in uvoc and nm in rows:
                out[k] = nm
    return out


def slot_flags(schema, cards, forms):
    return [(schema.slot_evolution if forms.get(c) == "evo" else schema.slot_hero if forms.get(c) == "hero" else 0)
            for c in cards]


class SimPlanCSession(PlanCSession):
    """PlanCSession with crforge's rows in place of the reader's: units come from the frame built by Seat."""

    aliases = {}

    def _resolve_card_name(self, card_id, fallback=None):
        if isinstance(card_id, str):
            return card_id
        return fallback or ""

    def _build_units(self, obs, abilities_by_src):
        rows = list(obs._tower_rows)
        statuses = dict(obs._tower_status)
        for (oid, name, own, cls, air, x, y, vx, vy, hp, mhp, dep, radius, buffs) in obs._unit_rows:
            uid = self.uvoc.get(name)
            if uid is None:
                uid = self.uvoc.get(name.split("_")[0])
            if uid is None:
                uid = self.uvoc.get(self.aliases.get(name, ""), T_cr.UNK)
            ab_ready, ab_cost = 0, 0
            if oid in abilities_by_src:
                ok, cost = abilities_by_src[oid]
                ab_ready, ab_cost = int(bool(ok)), int(round(cost))
            sv = _status_vector([SimpleNamespace(effect_id=b, active=True, kind="") for b in buffs]) if buffs else None
            if sv is not None:
                statuses[oid] = sv
            rows.append((oid, uid, own, cls, air, x, y, vx, vy, hp, mhp, dep, radius, ab_ready, ab_cost))
        for card in obs._new_enemy_plays:
            if T_cr.card_id(card) != T_cr.UNK:
                self.opp_tracker.on_play(card, "", int(obs.tick), T_cr.card_cost(card))
        if not rows:
            return np.zeros(0, dtype=UNIT_DTYPE), statuses
        return np.array(rows, dtype=UNIT_DTYPE), statuses


class Seat:
    """One seat's crforge observation -> the bridge's frame; the model's move -> crforge's action number.
    Towers are labelled King / Princess whatever the tower troop, as the live app does (the reader does not
    report the opponent's tower troop: blank in all 36 recorded live matches)."""

    def __init__(self, v, seat, ab_cost, uvoc):
        self.v, self.seat, self.s = v, seat, v.schema
        self.ab_cost = ab_cost
        self._uvoc = uvoc
        self.enemy_seen_count = 0

    def world(self, x, y):
        return (18000 - x, y) if self.seat == 0 else (x, 32000 - y)

    def world_v(self, dx, dy):
        return (-dx, dy) if self.seat == 0 else (dx, -dy)

    def frame(self, o, m):
        s, v, H, E, FL = self.s, self.v, self.s.header, self.s.entity, self.s.flags
        voc = v.vocabulary
        name = lambda i: voc[i] if 0 <= i < len(voc) else None  # noqa: E731
        hv = lambda k, j=0: int(o[H[k][j]])  # noqa: E731
        tick = hv("tick")
        p = self.seat
        dt = max(1, hv("decision_ticks"))
        rows = s.entities(o).tolist()
        towers, tower_rows, tower_status, unit_rows = [], [], {}, []
        for r in rows:
            kind, side, flags = int(r[E["kind"]]), int(r[E["side"]]), int(r[E["flags"]])
            if side == 2:
                continue
            own = p if side == 0 else 1 - p
            oid = int(r[E["id"]])
            x, y = self.world(int(r[E["x"]]), int(r[E["y"]]))
            mhp = int(r[E["max_hp"]])
            hp = int(r[E["hp"]])
            hp = mhp if hp < 0 else hp                      # health bar not shown: an unhurt unit (as the bridge)
            buffs = [v.buff_names[int(r[E[f"buff_{k}"]])] for k in range(min(3, int(r[E["buff_count"]])))
                     if 0 <= int(r[E[f"buff_{k}"]]) < len(v.buff_names)]
            if kind == 2:                                     # tower
                if not flags & FL["alive"]:
                    continue
                king = bool(flags & FL["king"])
                tower_rows.append((oid, self._uvoc.get("KingTower" if king else "PrincessTower", T_cr.UNK), own,
                                   CLS_KING if king else CLS_TOWER, 0, x, y, 0.0, 0.0, hp, max(1, mhp), 0.0, 0.0, 0, 0))
                sv = _status_vector([SimpleNamespace(effect_id=b, active=True, kind="") for b in buffs]) if buffs else None
                if sv is not None:
                    tower_status[oid] = sv
                woke = king and tick > 0 and bool(flags & FL["awake"])
                towers.append(SimpleNamespace(tower_kind="king" if king else "princess", hitpoints=hp, max_hitpoints=mhp,
                                              position=(x, y), owner=own, entity_id=oid,
                                              status=("activated",) if woke else (), effect_states=()))
                continue
            if kind == 1:
                cls = CLS_BUILDING if flags & FL["building"] else CLS_TROOP
            elif kind == 3:
                cls = CLS_PROJ
            else:
                cls = CLS_SPELL
            nm = name(int(r[E["row"]])) or ""
            vx, vy = self.world_v(int(r[E["dx"]]), int(r[E["dy"]]))
            radius = float(r[E["radius"]]) if kind == 4 else 0.0
            unit_rows.append((oid, nm, own, cls, 1 if flags & FL["air"] else 0, x, y, vx / dt, vy / dt, hp, max(1, mhp),
                              float(r[E["deploy_ms"]]), radius, buffs))

        place = {}
        playable = []
        for slot in range(4):
            seatm = np.asarray(m[1 + slot * 576: 1 + (slot + 1) * 576], bool).reshape(32, 18)
            world = seatm[::-1] if p == 1 else seatm[:, ::-1]
            place[str(slot)] = LazyMask(world)
            playable.append(bool(seatm.any()))

        hand = [name(hv("hand_card", k)) for k in range(4)]
        forms = {str(k): {"form_code": hv("hand_form", k)} for k in range(4)}
        elixir = hv("elixir") / 10000.0
        eff = (hv("elixir") - hv("elixir_reserved")) / 10000.0

        abil, legal_src = [], []
        self._ab_slot = {}                                   # hero unit -> crforge ability slot (slots can be empty)
        for k in range(2):
            unit = hv("ability_unit", k)
            champ = name(hv("ability_champion", k))
            if unit < 0 or not champ:
                continue
            open_ = bool(m[s.first_ability + k])
            self._ab_slot[int(unit)] = k
            cost = next((c for a, c in self.ab_cost.items() if a.startswith(champ.split("_")[0])), 0)
            abil.append(SimpleNamespace(source_entity=unit, elixir_cost=cost, available=open_, ability_id=champ))
            if open_:
                legal_src.append(unit)

        pend = []
        for k in range(hv("pending_count")):
            card = name(hv("pending_card", k))
            px, py = self.world(hv("pending_x", k), hv("pending_y", k))
            slot = next((j for j in range(4) if hand[j] == card and hv("hand_pending", j)), None)
            pend.append(SimpleNamespace(action=SimpleNamespace(hand_slot=slot, card_id=card,
                                                              target_grid=(min(17, px // 1000), min(31, py // 1000))),
                                        expected_execution_tick=tick + hv("pending_ticks", k)))

        n_enemy = hv("enemy_play_count")
        new = max(0, min(8, n_enemy - self.enemy_seen_count))
        self.enemy_seen_count = n_enemy
        new_plays = [name(hv("enemy_play_card", j)) for j in range(new) if hv("enemy_play_card", j) >= 0][::-1]

        me = SimpleNamespace(owner=p, elixir_exact=elixir, elixir=elixir, ability_runtime_states=abil,
                             hand=[SimpleNamespace(card_id=h, form=None) for h in hand],
                             metadata={"hand_runtime_by_slot": forms}, next_card=name(hv("next_card")),
                             deck=[name(hv("deck", k)) for k in range(8)])
        return SimpleNamespace(
            tick=tick, players=[me], towers=towers, entities=[], pending_actions=pend, next_card=me.next_card,
            action_mask=SimpleNamespace(hand_slots=playable, reasons={"effective_elixir": eff},
                                        ability_sources=legal_src, placement_masks=place),
            _tower_rows=tower_rows, _tower_status=tower_status, _unit_rows=unit_rows, _new_enemy_plays=new_plays,
            _hand=hand, _elixir=elixir)

    def action(self, act):
        if act.kind == ActionKind.PLAY_CARD:
            cx, row = act.target_grid
            c, r = (17 - cx, row) if self.seat == 0 else (cx, 31 - row)
            return 1 + int(act.hand_slot) * 576 + r * 18 + c
        if act.kind == ActionKind.ACTIVATE_ABILITY:
            src = getattr(act, "source_entity", None)
            if src is not None and int(src) in getattr(self, "_ab_slot", {}):
                return self.s.first_ability + self._ab_slot[int(src)]     # by the hero unit: the session's option
            k = int((act.metadata or {}).get("ability_slot", 1)) - 1      # number skips empty slots
            return self.s.first_ability + k
        return self.s.wait
