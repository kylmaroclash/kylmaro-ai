"""Kylmaro AI emotes: picks when to send which emote, from what is happening in the match.

    match state (probe) -> events + mood -> rules table -> safety veto -> one emote key (or nothing)

Pure logic, no I/O: kylmaro_bridge.py feeds a StepState every decision step and taps whatever key comes back.
Modes set how many emotes a match gets and which ones are allowed:

    nice_low       2-3   goblin kiss only
    nice_medium    ~10   friendly: kiss + Good luck / Well played / Wow / Thanks / Good game
    cheeky_low     ~20   everything; laughs when the opponent loses a tower
    cheeky_medium  ~35
    cheeky_max     ~60   spam pace: the opponent will notice (they can mute it with one tap)

Plays always win: no emote while a card play is likely, pending or just sent, or while a push is on our towers
(the emote menu covers the hand). So busy matches end below the target count.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

# ------------------------------------------------------------------ the 14 emotes (screen order)
EMOTES = ("skeleton_cry", "king_laugh", "foam_finger", "pixel_king",        # top row
          "pig", "goblin_kiss", "goblin_flex", "goblin_smug")               # bottom row
PHRASES = ("good_luck", "well_played", "wow",                                # quick chat, top row
           "thanks", "good_game", "oops")                                    # quick chat, bottom row
ALL = EMOTES + PHRASES
LABEL = {"skeleton_cry": "crying skeleton", "king_laugh": "laughing king", "foam_finger": "CRL #1 foam finger",
         "pixel_king": "pixel king", "pig": "pig", "goblin_kiss": "goblin kiss", "goblin_flex": "goblin flex",
         "goblin_smug": "smug goblin", "good_luck": "Good luck!", "well_played": "Well played!", "wow": "Wow!",
         "thanks": "Thanks!", "good_game": "Good game!", "oops": "Oops"}

# moods (used by filler emotes)
LAUGH = ("king_laugh", "pixel_king", "pig")
HYPE = ("foam_finger", "goblin_flex")
SMUG = ("goblin_smug", "pixel_king")
SAD = ("skeleton_cry",)

FRIENDLY = ("goblin_kiss", "good_luck", "well_played", "wow", "thanks", "good_game")


@dataclass(frozen=True)
class Mode:
    target: tuple[int, int]      # emotes per match (min, max): one value is drawn per match
    allowed: tuple[str, ...]
    min_gap_s: float             # never two emotes closer than this
    filler: bool                 # emote between events too, to reach the target
    repeat_ok: float             # chance the same emote may follow itself (spam)


MODES = {
    "nice_low": Mode((2, 3), ("goblin_kiss",), 25.0, True, 0.0),
    "nice_medium": Mode((9, 11), FRIENDLY, 9.0, True, 0.0),
    "cheeky_low": Mode((18, 22), ALL, 5.0, True, 0.10),
    "cheeky_medium": Mode((32, 38), ALL, 3.5, True, 0.25),
    "cheeky_max": Mode((55, 65), ALL, 2.0, True, 0.45),
}
MODE_NAMES = ("off",) + tuple(MODES)

# ------------------------------------------------------------------ rules: event -> (chance, {emote: weight})
# Chance is per event, for the cheeky family; nice modes use their own table below.
# Weights only count emotes the mode allows; anything else is dropped before drawing.
CHEEKY_RULES: dict[str, tuple[float, dict[str, int]]] = {
    "match_start":        (0.85, {"good_luck": 30, "pixel_king": 20, "goblin_smug": 15, "foam_finger": 15, "goblin_flex": 10, "pig": 10}),
    "took_tower":         (1.00, {"king_laugh": 30, "pixel_king": 25, "pig": 15, "foam_finger": 15, "goblin_flex": 10, "thanks": 5}),
    "took_last_tower":    (1.00, {"king_laugh": 35, "pixel_king": 30, "good_game": 20, "goblin_smug": 15}),
    "lost_tower":         (0.75, {"wow": 25, "skeleton_cry": 25, "goblin_smug": 20, "well_played": 15, "oops": 15}),
    "enemy_tower_low":    (0.70, {"pixel_king": 30, "goblin_smug": 25, "king_laugh": 25, "pig": 20}),
    "our_tower_low":      (0.45, {"skeleton_cry": 40, "wow": 30, "goblin_smug": 30}),
    "big_defense":        (0.80, {"goblin_flex": 30, "goblin_smug": 25, "king_laugh": 20, "foam_finger": 15, "thanks": 10}),
    "push_damage":        (0.65, {"foam_finger": 25, "goblin_flex": 25, "pixel_king": 25, "pig": 25}),
    "play_failed":        (0.60, {"oops": 70, "skeleton_cry": 30}),
    "double_elixir":      (0.45, {"goblin_flex": 40, "foam_finger": 30, "wow": 30}),
    "overtime":           (0.60, {"wow": 30, "goblin_smug": 30, "skeleton_cry": 20, "pig": 20}),
    "final_seconds_lead": (0.80, {"good_game": 40, "king_laugh": 30, "pixel_king": 30}),
    "final_seconds_down": (0.50, {"well_played": 40, "skeleton_cry": 35, "wow": 25}),
    "comeback":           (0.85, {"goblin_flex": 30, "foam_finger": 25, "king_laugh": 25, "wow": 20}),
}
NICE_RULES: dict[str, tuple[float, dict[str, int]]] = {
    "match_start":        (0.90, {"good_luck": 70, "goblin_kiss": 30}),
    "took_tower":         (0.35, {"thanks": 50, "goblin_kiss": 50}),
    "took_last_tower":    (0.60, {"good_game": 60, "goblin_kiss": 40}),
    "lost_tower":         (0.70, {"well_played": 70, "goblin_kiss": 30}),
    "enemy_tower_low":    (0.00, {}),
    "our_tower_low":      (0.20, {"wow": 100}),
    "big_defense":        (0.35, {"wow": 50, "goblin_kiss": 50}),
    "push_damage":        (0.15, {"goblin_kiss": 100}),
    "play_failed":        (0.00, {}),
    "double_elixir":      (0.10, {"goblin_kiss": 100}),
    "overtime":           (0.35, {"wow": 60, "goblin_kiss": 40}),
    "final_seconds_lead": (0.80, {"good_game": 70, "goblin_kiss": 30}),
    "final_seconds_down": (0.80, {"well_played": 60, "good_game": 40}),
    "comeback":           (0.40, {"wow": 60, "goblin_kiss": 40}),
}
# Filler emotes (between events), by how the match is going.
CHEEKY_FILLER: dict[str, dict[str, int]] = {
    "winning_big": {"king_laugh": 30, "pixel_king": 30, "pig": 20, "goblin_smug": 20},
    "winning":     {"pixel_king": 25, "goblin_smug": 25, "king_laugh": 20, "goblin_flex": 15, "foam_finger": 15},
    "even":        {"goblin_smug": 25, "goblin_flex": 20, "pig": 20, "foam_finger": 20, "pixel_king": 15},
    "losing":      {"goblin_smug": 35, "pig": 25, "wow": 20, "skeleton_cry": 20},
    "losing_big":  {"skeleton_cry": 35, "goblin_smug": 30, "pig": 20, "wow": 15},
}
NICE_FILLER: dict[str, dict[str, int]] = {
    "winning_big": {"goblin_kiss": 60, "thanks": 40},
    "winning":     {"goblin_kiss": 60, "wow": 40},
    "even":        {"goblin_kiss": 50, "wow": 30, "good_luck": 20},
    "losing":      {"goblin_kiss": 50, "well_played": 50},
    "losing_big":  {"well_played": 60, "goblin_kiss": 40},
}
# Events that are worth an emote even when the mode is close to its target.
PRIORITY = {"match_start", "took_tower", "took_last_tower", "lost_tower", "final_seconds_lead",
            "final_seconds_down", "comeback"}

MATCH_S = 180.0          # regulation; overtime extends the pacing window
OVERTIME_S = 120.0


@dataclass
class StepState:
    t_s: float                         # seconds since the battle started
    crowns_me: int = 0
    crowns_foe: int = 0
    my_hp: dict[str, float] = field(default_factory=dict)    # tower key -> HP (king/left/right)
    foe_hp: dict[str, float] = field(default_factory=dict)
    threats_near: int = 0              # enemy troops near our towers
    act_prob: float = 0.0              # model's "play now" probability
    pending_plays: int = 0
    since_play_s: float = 99.0         # seconds since our last card play
    failed_plays: int = 0              # running count (plays that never landed)
    in_overtime: bool = False


class EmoteEngine:
    def __init__(self, mode: str, rng: random.Random | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown emote mode: {mode}")
        self.mode_name, self.mode = mode, MODES[mode]
        self.rng = rng or random.Random()
        self.target = self.rng.randint(*self.mode.target)
        self.sent: list[tuple[float, str]] = []
        self.queue: list[tuple[float, str]] = []      # events waiting for a safe moment: (t seen, event)
        self.prev: StepState | None = None
        self.max_my_hp: dict[str, float] = {}
        self.max_foe_hp: dict[str, float] = {}
        self.low_flagged: set[str] = set()
        self.recent_foe_damage: list[tuple[float, float]] = []
        self.threat_peak = 0
        self.threat_hp_start = 0.0
        self.flags: set[str] = set()
        self.worst_diff = 0
        self.last_reason = ""
        self.steps = self.safe_steps = 0      # how often it has been safe to emote this match (for pacing)

    # ---------------------------------------------------------------- public
    def step(self, s: StepState) -> str | None:
        """Call once per decision step. Returns the emote to send now, or None."""
        for ev in self._events(s):
            self.queue.append((s.t_s, ev))
        self.queue = [(t, ev) for t, ev in self.queue if s.t_s - t <= 6.0]   # stale reactions are dropped
        self.prev = s
        self.steps += 1
        if not self._safe(s):
            return None
        self.safe_steps += 1
        if len(self.sent) >= self.target and not any(ev in PRIORITY for _, ev in self.queue):
            return None
        if self.sent and s.t_s - self.sent[-1][0] < self.mode.min_gap_s:
            return None
        if len(self.sent) >= self.target + round(self.target * 0.1):
            return None                              # hard cap, priority events included
        while self.queue:
            _, ev = self.queue.pop(0)
            choice = self._react(ev)
            if choice:
                return self._send(s, choice, ev)
        if self.mode.filler and self._filler_due(s):
            choice = self._pick(self._filler_table()[self._match_state(s)])
            if choice:
                return self._send(s, choice, "filler")
        return None

    @property
    def count(self) -> int:
        return len(self.sent)

    # ---------------------------------------------------------------- events
    def _events(self, s: StepState) -> list[str]:
        ev: list[str] = []
        p = self.prev
        for k, hp in s.my_hp.items():
            self.max_my_hp[k] = max(self.max_my_hp.get(k, 0.0), hp)
        for k, hp in s.foe_hp.items():
            self.max_foe_hp[k] = max(self.max_foe_hp.get(k, 0.0), hp)
        if p is None:
            if s.t_s < 15:
                ev.append("match_start")
            return ev
        # towers
        if s.crowns_me > p.crowns_me:
            ev.append("took_last_tower" if s.crowns_me >= 2 else "took_tower")
        if s.crowns_foe > p.crowns_foe:
            ev.append("lost_tower")
        for side, hp_now, hp_max in (("foe", s.foe_hp, self.max_foe_hp), ("me", s.my_hp, self.max_my_hp)):
            for k, hp in hp_now.items():
                key = f"{side}:{k}"
                if hp > 0 and hp_max.get(k) and hp / hp_max[k] < 0.15 and key not in self.low_flagged:
                    self.low_flagged.add(key)
                    ev.append("enemy_tower_low" if side == "foe" else "our_tower_low")
        # our push dealing damage: 25% of a tower's max HP within 6 s
        dealt = sum(max(0.0, p.foe_hp.get(k, 0.0) - s.foe_hp.get(k, 0.0)) for k in s.foe_hp)
        if dealt > 0:
            self.recent_foe_damage.append((s.t_s, dealt))
        self.recent_foe_damage = [(t, d) for t, d in self.recent_foe_damage if s.t_s - t <= 6.0]
        top = max(self.max_foe_hp.values(), default=0.0)
        if top and sum(d for _, d in self.recent_foe_damage) >= 0.25 * top and "push" not in self.flags:
            self.flags.add("push")
            ev.append("push_damage")
        if not self.recent_foe_damage:
            self.flags.discard("push")
        # big defense: 4+ enemy troops near our towers, cleared, our towers lost under 10%
        if s.threats_near > self.threat_peak:
            if self.threat_peak == 0:
                self.threat_hp_start = sum(s.my_hp.values())
            self.threat_peak = s.threats_near
        if s.threats_near == 0 and self.threat_peak:
            lost = self.threat_hp_start - sum(s.my_hp.values())
            mine_top = max(self.max_my_hp.values(), default=1.0)
            if self.threat_peak >= 4 and lost < 0.10 * mine_top:
                ev.append("big_defense")
            self.threat_peak = 0
        if s.failed_plays > p.failed_plays:
            ev.append("play_failed")
        # clock
        if p.t_s < 120 <= s.t_s:
            ev.append("double_elixir")
        if s.in_overtime and not p.in_overtime:
            ev.append("overtime")
        end = MATCH_S + (OVERTIME_S if s.in_overtime else 0.0)
        if end - 8 <= s.t_s < end and "final" not in self.flags:
            diff = s.crowns_me - s.crowns_foe
            if diff:
                self.flags.add("final")
                ev.append("final_seconds_lead" if diff > 0 else "final_seconds_down")
        # comeback: we were 1+ crown down and are now level or ahead
        diff = s.crowns_me - s.crowns_foe
        self.worst_diff = min(self.worst_diff, diff)
        if self.worst_diff < 0 and diff >= 0 and (p.crowns_me - p.crowns_foe) < 0:
            ev.append("comeback")
        return ev

    # ---------------------------------------------------------------- choosing
    def _rules(self) -> dict[str, tuple[float, dict[str, int]]]:
        return NICE_RULES if self.mode_name.startswith("nice") else CHEEKY_RULES

    def _filler_table(self) -> dict[str, dict[str, int]]:
        return NICE_FILLER if self.mode_name.startswith("nice") else CHEEKY_FILLER

    def _react(self, ev: str) -> str | None:
        chance, table = self._rules().get(ev, (0.0, {}))
        if self.mode_name == "nice_low":
            # 2-3 kisses a match: start, a tower lost, the final seconds
            chance = {"match_start": 0.9, "lost_tower": 0.6, "final_seconds_lead": 0.8,
                      "final_seconds_down": 0.8, "took_last_tower": 0.5}.get(ev, 0.0)
            table = {"goblin_kiss": 1}
        if self.rng.random() >= chance:
            return None
        return self._pick(table)

    def _pick(self, table: dict[str, int]) -> str | None:
        last = self.sent[-1][1] if self.sent else None
        opts = {k: w for k, w in table.items() if k in self.mode.allowed and w > 0}
        if last in opts and len(opts) > 1 and self.rng.random() >= self.mode.repeat_ok:
            opts.pop(last)
        if not opts:
            return None
        r = self.rng.random() * sum(opts.values())
        for k, w in opts.items():
            r -= w
            if r <= 0:
                return k
        return next(iter(opts))

    def _match_state(self, s: StepState) -> str:
        diff = s.crowns_me - s.crowns_foe
        mine = sum(s.my_hp.values()) / max(1.0, sum(self.max_my_hp.values()))
        foe = sum(s.foe_hp.values()) / max(1.0, sum(self.max_foe_hp.values()))
        edge = mine - foe                     # tower HP edge, -1..1
        if diff >= 2 or (diff == 1 and edge > 0.25):
            return "winning_big"
        if diff == 1 or edge > 0.12:
            return "winning"
        if diff <= -2 or (diff == -1 and edge < -0.25):
            return "losing_big"
        if diff == -1 or edge < -0.12:
            return "losing"
        return "even"

    def _filler_due(self, s: StepState) -> bool:
        """Spread the emotes still owed over the time left (with some randomness)."""
        end = MATCH_S + (OVERTIME_S if s.in_overtime else 0.0)
        left_s = max(8.0, end - s.t_s)
        owed = self.target - len(self.sent)
        if owed <= 0:
            return False
        # safe steps left: decisions every 0.25 s, at the safe rate seen so far (min gap blocks some too)
        safe_rate = (self.safe_steps + 5) / (self.steps + 10)
        steps_left = left_s / 0.25 * safe_rate
        gap_steps = self.mode.min_gap_s / 0.25
        return self.rng.random() < min(1.0, owed * (1.0 + 0.5 * owed * gap_steps / max(1.0, steps_left)) / steps_left)

    # ---------------------------------------------------------------- safety
    def _safe(self, s: StepState) -> bool:
        if s.pending_plays or s.since_play_s < 0.8:
            return False                      # a play is in flight: the menu would cover it
        if s.act_prob >= 0.35:
            return False                      # the model is about to play
        if s.threats_near >= 2:
            return False                      # defending: keep the hand free
        return True

    def _send(self, s: StepState, emote: str, why: str) -> str:
        self.sent.append((s.t_s, emote))
        self.last_reason = why
        return emote
