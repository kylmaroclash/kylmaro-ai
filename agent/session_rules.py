"""Session stop rules for Kylmaro AI: rating deltas (trophies / medals / league steps), floor protection,
match timeout, connection errors and repeated recognition failures.

Pure logic lives here so it can be tested without the app, MuMu or the bridge.  The only I/O is
read_result_delta(), which reads the +/- rating change on the end screen with Windows' built-in OCR
(Windows.Media.Ocr through PowerShell: no extra Python package).
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
OCR_SCRIPT = HERE / "ocr_words.ps1"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# ladder key -> (config prefix, unit shown in logs, needs the end-screen reading, default loss size)
LADDERS = {
    "trophies": ("tr", "trophies", True, 30),
    "medals": ("md", "medals", True, 40),
    "steps": ("st", "steps", False, 1),
}

# BridgeError texts (printed as "MATCH n interrupted: <text>") that mean the game left the battle:
# connection lost, kicked back to the lobby, probe gone.
_CONNECTION_WORDS = ("battle manager lost", "refusing commands", "connection", "socket", "refused",
                     "reset by peer", "timed out", "unreachable", "lobby")


def is_connection_error(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in _CONNECTION_WORDS)


# ----------------------------------------------------------------------------- rating tracking
@dataclass
class RatingTracker:
    """Rating change since the session started: net delta and the drop from the best point reached."""
    net: int = 0
    peak: int = 0
    matches: int = 0
    unread: int = 0
    last_loss: int = 0

    def add(self, delta: int) -> None:
        self.net += int(delta)
        self.peak = max(self.peak, self.net)
        self.matches += 1
        if delta < 0:
            self.last_loss = -int(delta)

    @property
    def drawdown(self) -> int:
        return self.peak - self.net

    def as_dict(self) -> dict:
        return {"net": self.net, "peak": self.peak, "drawdown": self.drawdown,
                "matches": self.matches, "unread": self.unread}


def step_delta(won: bool | None) -> int:
    """League steps (Path of Legends below Ultimate Champion): +1 per win, -1 per loss."""
    return 1 if won is True else -1 if won is False else 0


@dataclass
class RuleConfig:
    ladder: str = "trophies"
    down: int = 0               # stop when the rating drops by this much (0 = off)
    up: int = 0                 # stop when the rating rises by this much (0 = off)
    drop_from: str = "peak"     # "peak": drop from the best point of the run; "start": net loss since start
    floor_on: bool = False
    current: int = 0            # absolute rating now (kept up to date after every match)
    floor: int = 0              # stop before a loss could take the rating below this (0 = off)
    target: int = 0             # stop once the rating reaches this (new arena / league) (0 = off)

    @classmethod
    def from_cfg(cls, cfg: dict) -> "RuleConfig":
        ladder = cfg.get("ladder") if cfg.get("ladder") in LADDERS else "trophies"
        p = LADDERS[ladder][0]
        return cls(ladder=ladder, down=int(cfg.get(f"{p}_down", 0)), up=int(cfg.get(f"{p}_up", 0)),
                   drop_from=str(cfg.get("drop_from", "peak")), floor_on=bool(cfg.get("floor_on", False)),
                   current=int(cfg.get(f"{p}_cur", 0)), floor=int(cfg.get(f"{p}_floor", 0)),
                   target=int(cfg.get(f"{p}_target", 0)))

    @property
    def needs_reading(self) -> bool:
        """True when a rule depends on the end-screen +/- number (trophies or medals)."""
        if not LADDERS[self.ladder][2]:
            return False
        return bool(self.down or self.up or (self.floor_on and (self.floor or self.target)))


def rating_stop_reason(rc: RuleConfig, tr: RatingTracker) -> str | None:
    """The reason to stop now, or None. Evaluated after each match, before Play Again is tapped."""
    unit = LADDERS[rc.ladder][1]
    if rc.up and tr.net >= rc.up:
        return f"{unit} up {tr.net:+d} (limit +{rc.up})"
    if rc.down:
        drop = tr.drawdown if rc.drop_from == "peak" else -tr.net
        if drop >= rc.down:
            where = f"from the session peak ({tr.peak:+d})" if rc.drop_from == "peak" else "since the start"
            return f"{unit} dropped {drop} {where} (limit {rc.down})"
    if rc.floor_on:
        if rc.target and rc.current >= rc.target:
            return f"reached {rc.current} {unit} (target {rc.target}: new arena / league)"
        if rc.floor:
            risk = tr.last_loss or LADDERS[rc.ladder][3]
            if rc.current - risk < rc.floor:
                return (f"floor protection: {rc.current} {unit}, one more loss (~{risk}) "
                        f"could drop below {rc.floor}")
    return None


# ----------------------------------------------------------------------------- end-screen reading
_SIGNED = re.compile(r"([+\-−–])\s?(\d{1,3})(?!\d)")


def pick_delta(words: list[dict], height: int, won: bool | None, min_y_frac: float = 0.45) -> int | None:
    """Choose the player's rating change among OCR words.

    The player's own banner is the lower half of the end screen; the sign must agree with the result
    (a win never reads as a loss).  Anything ambiguous returns None: never guess."""
    if won is None:
        return None
    lines: dict[int, list[dict]] = {}
    for w in words:
        if float(w.get("y", 0)) + float(w.get("h", 0)) / 2 < height * min_y_frac:
            continue                              # opponent's half
        lines.setdefault(int(float(w["y"]) // 20), []).append(w)
    found: list[int] = []
    for ws in lines.values():
        ws.sort(key=lambda w: float(w["x"]))
        text = " ".join(str(w["t"]) for w in ws)
        for m in _SIGNED.finditer(text):
            val = int(m.group(2)) * (1 if m.group(1) == "+" else -1)
            if 0 < abs(val) < 200 and (val > 0) == bool(won):
                found.append(val)
    found = sorted(set(found))
    return found[0] if len(found) == 1 else None


def ocr_words(png: bytes, *, timeout: float = 15.0) -> tuple[list[dict], int]:
    """OCR an image with Windows.Media.Ocr. Returns (words with boxes, image height)."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "shot.png"
        path.write_bytes(png)
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(OCR_SCRIPT),
                            str(path)], capture_output=True, text=True, timeout=timeout,
                           creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError((r.stderr or "no OCR output").strip().splitlines()[-1][:200])
    data = json.loads(r.stdout)
    words = data.get("words") or []
    if isinstance(words, dict):
        words = [words]
    return words, int(data.get("h") or 0)


def _variants(png: bytes) -> list[tuple[bytes, float]]:
    """The lower half of the screen, plain and as dark-on-light text (game text is white with an outline).
    Returns (png, y offset as a fraction of the full height)."""
    from PIL import Image, ImageOps
    img = Image.open(io.BytesIO(png)).convert("RGB")
    w, h = img.size
    top = int(h * 0.40)
    crop = img.crop((0, top, w, int(h * 0.97)))
    scale = min(2.0, 2400 / max(crop.size))
    if scale > 1.05:
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
    gray = ImageOps.grayscale(crop)
    bright = gray.point(lambda v: 0 if v > 200 else 255)
    out = []
    for im in (crop, bright):
        buf = io.BytesIO()
        im.save(buf, "PNG")
        out.append((buf.getvalue(), top / h))
    return out


def read_result_delta(png: bytes, won: bool | None) -> tuple[int | None, str]:
    """(+/- rating change, the OCR text it came from) from an end-screen screenshot; None when unsure."""
    seen = []
    for img, _off in _variants(png):
        words, h = ocr_words(img)
        seen.append(" ".join(str(w["t"]) for w in words)[:160])
        # the crop starts at 40% of the screen: everything in it is already the player's half
        val = pick_delta(words, h, won, min_y_frac=0.0)
        if val is not None:
            return val, seen[-1]
    return None, " | ".join(seen)


# ----------------------------------------------------------------------------- failures / timeout
@dataclass
class FailureCounter:
    limit: int = 3
    count: int = 0
    reasons: list[str] = field(default_factory=list)

    def add(self, reason: str) -> bool:
        """Record a failure; True when the limit is reached (0 = never)."""
        self.count += 1
        self.reasons.append(reason)
        return bool(self.limit) and self.count >= self.limit

    def reset(self) -> None:
        self.count = 0
