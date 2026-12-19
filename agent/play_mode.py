"""The Mode switch for the models that used to roll dice whatever it said (CR-Kata, RoyaleFish, GolemSmash).

Deterministic  no dice: best card, best tile, and SteadyTimer below decides when.
Hybrid         the author's own setting: exactly how the model played before the switch worked.
Stochastic     more random than the author's setting (temperature 1).
"""
from __future__ import annotations

import math

MODES = ("Deterministic", "Hybrid", "Stochastic")


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    return mode


class SteadyTimer:
    """When to play, without dice. "Play only above 50 %" makes these models sit on full elixir (RoyaleFish is above it
    in 9 % of its decisions). So the wish to play adds up: at 50 % it plays at once, at 20 % after 4 decisions, at 10 %
    after 11. It fades by a tenth per decision, so a chance that stays under about 6 % never plays."""

    KEEP = 0.9

    def __init__(self) -> None:
        self.wish = 0.0

    def fire(self, p_play: float, force: bool = False) -> bool:
        p = min(max(float(p_play), 0.0), 1.0 - 1e-9)
        self.wish = self.wish * self.KEEP - math.log1p(-p)
        if force or self.wish >= math.log(2.0) - 1e-9:
            self.wish = 0.0
            return True
        return False
