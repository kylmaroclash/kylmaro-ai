"""Defend every attack: a stronger, separate version of the defense assist (app switch "Defend every attack").

The normal defense assist (defense_assist.py) only steps in when a tower loses 150+ HP per second for a full second
and nobody is near the attackers. On Dec 16 that was rare (13 times in 28 matches, none at all in 21 of them, and 0
in a match with 4 unanswered attacks). This mode makes the AI answer every real attack on its side:

  * it reacts as soon as enemy troops reach one of our towers (within 7 tiles, on our half), not only once the tower
    is losing HP fast; slow damage (300+ HP over the last 3 s) also counts;
  * the model still gets half a second to answer by itself first;
  * our troops only count as "already defending" if they can fight back (cards that attack only buildings, like Battle
    Ram, Hog Rider, Giant or Balloon, do not count) and are worth at least the attackers' HP.

It still leaves alone: a lone small unit the tower kills (one Skeleton, a spirit), spell damage with no troops to
target, an attack a card is already on the way to, and a nearly dead enemy tower our troops are about to take.
As in the normal assist, the model keeps picking the card and the tile; only the zone is narrowed to the attack.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from defense_assist import NEAR, RACE_TOWER_HP, SMALL_ATTACK_HP, ZONE, Assist, DefenseAssist

REACT_TICKS = 10          # the model gets 0.5 s to answer by itself
SLOW_WINDOW_TICKS = 60    # slow damage: HP lost over the last 3 s ...
SLOW_DAMAGE = 300         # ... at least this much
COOLDOWN_TICKS = 40       # a forced card lands after 20 ticks: give it 1 s more to work before forcing again
CARD_SPECS = Path(__file__).resolve().parent.parent / "native_runner" / "data" / "competitive" / "card_specs.json.gz"


@lru_cache(maxsize=1)
def building_only_cards() -> frozenset[int]:
    """Cards whose troops attack only buildings (from the game data): they cannot defend."""
    try:
        specs = json.load(gzip.open(CARD_SPECS))["specs"]
    except Exception:
        return frozenset()
    return frozenset(int(s["card_id"]) for s in specs
                     if (s.get("categorical_features") or {}).get("target_only_buildings") is True)


class EveryAttackAssist(Assist):
    def describe(self) -> str:
        lost = f", {self.lost_hp} HP lost in 3 s" if self.lost_hp > 0 else ""
        return (f"every-attack defense: {self.attackers} attacker(s) ({self.attacker_hp} HP) "
                f"at the {self.tower} tower{lost}")


@dataclass
class EveryAttackDefense(DefenseAssist):
    near_since: dict[str, int] = field(default_factory=dict)

    def check(self, obs: Any) -> Assist | None:
        tick = int(obs.tick)
        my_towers = [t for t in obs.towers if int(t.owner) == self.owner and float(t.hitpoints or 0) > 0]
        foe_towers = [t for t in obs.towers if int(t.owner) != self.owner and float(t.hitpoints or 0) > 0]
        units = [e for e in obs.entities if self._is_unit(e) and e.owner is not None]
        foes = [e for e in units if int(e.owner) != self.owner and self._mine(float(e.position[1]))]

        def dist2(e, t):
            return (float(e.position[0]) - float(t.position[0])) ** 2 + (float(e.position[1]) - float(t.position[1])) ** 2
        # each attacker belongs to its closest tower (a troop at a princess tower is often within 7 tiles of the King)
        closest = {id(e): min(my_towers, key=lambda t: dist2(e, t)) for e in foes} if my_towers else {}
        best = None                                   # (score, tower, key, attackers, lost)
        for t in my_towers:
            key = self._key(t)
            hist = self.hp_history.setdefault(key, [])
            hist.append((tick, float(t.hitpoints or 0)))
            while hist and hist[0][0] < tick - SLOW_WINDOW_TICKS:
                hist.pop(0)
            lost = hist[0][1] - hist[-1][1] if hist else 0.0
            tx, ty = float(t.position[0]), float(t.position[1])
            near = [e for e in foes if closest.get(id(e)) is t
                    and abs(float(e.position[0]) - tx) < NEAR and abs(float(e.position[1]) - ty) < NEAR]
            if near or lost >= SLOW_DAMAGE:
                self.near_since.setdefault(key, tick)
                score = sum(float(e.hitpoints or 0) for e in near) + lost
                if best is None or score > best[0]:
                    best = (score, t, key, near, lost)
            else:
                self.near_since.pop(key, None)
        if best is None:
            return None
        _, tower, key, attackers, lost = best
        if tick - self.near_since.get(key, tick) < REACT_TICKS:
            return None                                # the model's half second to answer by itself
        if tick - self.last_forced_tick < COOLDOWN_TICKS:
            return None
        if obs.pending_actions:
            self._skip("card already on the way")
            return None
        if not attackers:
            self._skip("spell damage only")
            return None
        a_hp = sum(float(e.hitpoints or 0) for e in attackers)
        if len(attackers) == 1 and a_hp < SMALL_ATTACK_HP:
            self._skip("small poke, the tower handles it")
            return None
        cx = sum(float(e.position[0]) for e in attackers) / len(attackers)
        cy = sum(float(e.position[1]) for e in attackers) / len(attackers)
        no_defense = building_only_cards()
        mine = [e for e in units if int(e.owner) == self.owner]
        defenders = sum(float(e.hitpoints or 0) for e in mine
                        if int(e.card_id or 0) not in no_defense
                        and abs(float(e.position[0]) - cx) < ZONE and abs(float(e.position[1]) - cy) < ZONE)
        if defenders >= a_hp:
            self._skip("already defending with troops that can fight")
            return None
        pushing = [e for e in mine if not self._mine(float(e.position[1]))]
        for ft in foe_towers:
            if float(ft.hitpoints) <= RACE_TOWER_HP and any(
                    abs(float(e.position[0]) - float(ft.position[0])) < NEAR
                    and abs(float(e.position[1]) - float(ft.position[1])) < NEAR for e in pushing):
                self._skip("racing a nearly dead enemy tower")
                return None
        narrowed = self._narrow(obs, cx, cy)
        if narrowed is None:
            self._skip("no playable card in the defense zone")
            return None
        self.last_forced_tick = tick
        self.forced += 1
        return EveryAttackAssist(key, int(lost), len(attackers), int(a_hp), narrowed)
