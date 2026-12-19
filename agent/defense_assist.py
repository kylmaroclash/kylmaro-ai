"""Defense assist: make the model defend a tower it is letting die for no reason.

Measured on 209 v15-general matches (2026-12-14/15): about 3 times a match an enemy hit one of our towers for
2+ seconds while the model sat on 5-7 elixir and played nothing (52% then did nothing for 3 more seconds, only
1% counter-pushed). Matches with none of these won 71%, matches with 3+ won 53%.

The fix keeps the model in charge. When a tower has been taking hits for GRACE_TICKS with no answer, the bridge
forces this step's play (the same mechanism as at full elixir) and narrows the legal tiles to the zone around the
attackers: the model still picks which card and which tile, from its own scores. It is not a scripted defense.

It does NOT step in when not defending can be right:
  * a counter-push: our troops on the enemy side are worth more than the attack and aim at a weaker tower;
  * a race: an enemy tower is nearly down and our troops are on it;
  * a small poke the tower kills by itself (a Skeleton, a spirit);
  * a defense already on the way (a card in flight, or our own troops fighting the attackers);
  * spell damage alone (nothing to put a card against).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

GRACE_TICKS = 20          # the tower must be taking hits for 1 s first: the model gets its chance to answer
WINDOW_TICKS = 20         # damage is measured over the last second
MIN_DAMAGE = 150          # HP lost in that second for it to count as an attack
SMALL_ATTACK_HP = 260     # attackers worth less than this (one Skeleton / spirit) are left to the tower
NEAR = 7000.0             # attacker within 7 tiles of the tower (same as the bridge's threats_near)
ZONE = 6000.0             # tiles offered to the model: within 6 tiles of the attackers, on our side
COOLDOWN_TICKS = 50       # a forced card lands after 20 ticks: give it time to work before forcing again
RACE_TOWER_HP = 700       # an enemy tower at or below this, with our troops on it, is a race worth taking


@dataclass
class Assist:
    tower: str                     # "left" / "right" / "king", seen from our side
    lost_hp: int
    attackers: int
    attacker_hp: int
    observation: Any               # observation with the legal tiles narrowed to the defense zone

    def describe(self) -> str:
        return (f"{self.tower} tower lost {self.lost_hp} HP in 1 s to {self.attackers} attacker(s) "
                f"({self.attacker_hp} HP) with no answer")


@dataclass
class DefenseAssist:
    owner: int
    hp_history: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    attacked_since: dict[str, int] = field(default_factory=dict)
    last_forced_tick: int = -10 ** 9
    forced: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    def _mine(self, y: float) -> bool:
        return y < 16000 if self.owner == 0 else y > 16000

    def _key(self, t: Any) -> str:
        if t.tower_kind == "king":
            return "king"
        left = t.position[0] < 9000 if self.owner == 0 else t.position[0] >= 9000
        return "left" if left else "right"

    @staticmethod
    def _is_unit(e: Any) -> bool:
        kind = str(getattr(e, "entity_kind", ""))
        return ("troop" in kind or kind == "building") and (e.hitpoints is None or e.hitpoints > 0)

    def _skip(self, why: str) -> None:
        self.skipped[why] = self.skipped.get(why, 0) + 1

    # ------------------------------------------------------------------ main
    def check(self, obs: Any) -> Assist | None:
        tick = int(obs.tick)
        my_towers = [t for t in obs.towers if int(t.owner) == self.owner and float(t.hitpoints or 0) > 0]
        foe_towers = [t for t in obs.towers if int(t.owner) != self.owner and float(t.hitpoints or 0) > 0]
        hit: tuple[float, Any, str] | None = None
        for t in my_towers:
            key = self._key(t)
            hist = self.hp_history.setdefault(key, [])
            hist.append((tick, float(t.hitpoints or 0)))
            while hist and hist[0][0] < tick - 3 * WINDOW_TICKS:
                hist.pop(0)
            past = [hp for tk, hp in hist if tk <= tick - WINDOW_TICKS]
            lost = (past[-1] - hist[-1][1]) if past else 0.0
            if lost >= MIN_DAMAGE:
                self.attacked_since.setdefault(key, tick)
                if hit is None or lost > hit[0]:
                    hit = (lost, t, key)
            else:
                self.attacked_since.pop(key, None)
        if hit is None:
            return None
        lost, tower, key = hit
        if tick - self.attacked_since.get(key, tick) < GRACE_TICKS:
            return None                                    # the model still has its second to answer
        if tick - self.last_forced_tick < COOLDOWN_TICKS:
            return None
        if obs.pending_actions:
            self._skip("card already on the way")
            return None
        tx, ty = float(tower.position[0]), float(tower.position[1])
        units = [e for e in obs.entities if self._is_unit(e) and e.owner is not None]
        attackers = [e for e in units if int(e.owner) != self.owner and self._mine(float(e.position[1]))
                     and abs(float(e.position[0]) - tx) < NEAR and abs(float(e.position[1]) - ty) < NEAR]
        if not attackers:
            self._skip("spell damage only")
            return None
        a_hp = sum(float(e.hitpoints or 0) for e in attackers)
        # One lone Skeleton / spirit: the tower kills it. Several small units (Graveyard, Skeleton Army, Goblins)
        # are a real attack even when their total HP is low: the first live match lost 5 chunks to a Graveyard
        # that the assist had waved off as a "small poke".
        if len(attackers) == 1 and a_hp < SMALL_ATTACK_HP:
            self._skip("small poke, the tower handles it")
            return None
        cx = sum(float(e.position[0]) for e in attackers) / len(attackers)
        cy = sum(float(e.position[1]) for e in attackers) / len(attackers)
        mine = [e for e in units if int(e.owner) == self.owner and "troop" in str(e.entity_kind)]
        defenders = sum(float(e.hitpoints or 0) for e in mine
                        if abs(float(e.position[0]) - cx) < ZONE and abs(float(e.position[1]) - cy) < ZONE)
        if defenders >= 0.5 * a_hp:
            self._skip("already defending with troops")
            return None
        pushing = [e for e in mine if not self._mine(float(e.position[1]))]
        push_hp = sum(float(e.hitpoints or 0) for e in pushing)
        for ft in foe_towers:
            near_push = [e for e in pushing if abs(float(e.position[0]) - float(ft.position[0])) < NEAR
                         and abs(float(e.position[1]) - float(ft.position[1])) < NEAR]
            if near_push and float(ft.hitpoints) <= RACE_TOWER_HP:
                self._skip("racing a nearly dead enemy tower")
                return None
            if (near_push and push_hp >= max(1200.0, a_hp) and ft.tower_kind != "king"
                    and float(ft.hitpoints) < float(tower.hitpoints)):
                self._skip("counter-push on a weaker enemy tower")
                return None
        narrowed = self._narrow(obs, cx, cy)
        if narrowed is None:
            self._skip("no playable card in the defense zone")
            return None
        self.last_forced_tick = tick
        self.forced += 1
        return Assist(key, int(lost), len(attackers), int(a_hp), narrowed)

    def _narrow(self, obs: Any, cx: float, cy: float) -> Any | None:
        """The same observation, legal tiles cut to our side within ZONE of the attackers."""
        mask = obs.action_mask
        masks, hand = {}, list(mask.hand_slots)
        any_ok = False
        for slot, entry in mask.placement_masks.items():
            rows = entry.get("row_major") if hasattr(entry, "get") else None
            k = int(slot)
            if rows is None or not (0 <= k < 4) or not hand[k]:
                masks[slot] = entry
                continue
            new_rows = tuple(
                tuple(bool(rows[r][c]) and self._mine(r * 1000 + 500.0)
                      and abs(c * 1000 + 500.0 - cx) <= ZONE and abs(r * 1000 + 500.0 - cy) <= ZONE
                      for c in range(18))
                for r in range(32))
            if any(any(row) for row in new_rows):
                masks[slot] = {**dict(entry), "row_major": new_rows}
                any_ok = True
            else:
                masks[slot] = entry
                hand[k] = False
        if not any_ok:
            return None
        return replace(obs, action_mask=replace(mask, placement_masks=masks, hand_slots=tuple(hand)))
