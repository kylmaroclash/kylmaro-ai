"""Pont sonde x86_64 (Supercell 160635013) -> ObservationV1 -> Kylmaro AI -> ADB.

Chaine :
    observe (JSON de la sonde, lecture seule)
      -> ObservationV1 (contrat natif complet : dataGlobalId, events, pending_actions,
         effective_elixir, decision_ready, deck adverse observe)
      -> Light_AI_final.pt via PolicySessionV4 (LSTM garde la memoire du match)
      -> ActionV1 (wait | play_card)
      -> glisser-deposer adb (carte -> case) avec verification de confirmation (< 150 ms),
         reessai unique en cas d'echec et blocage temporaire (1 s) de l'emplacement.

Garde-fous :
  1. attestation PROPRE A CETTE CIBLE : SHA-256 local == sonde chargee, build-id libg epingle,
     live-status actif sans refus ;
  2. `refusedCommands` == 0 a chaque decision ;
  3. `--observe-only` : l'IA decide, on journalise ce qu'elle AURAIT touche, aucun tap ;
  4. `--auto-ui` / `--loop-matches` : enchainement automatique avec garde gemmes stricte.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SONDE = HERE.parent
if str(SONDE) not in sys.path:
    sys.path.insert(0, str(SONDE))

# ---------------------------------------------------------------- attestation epinglee
EXPECTED_LIBG_BUILD_ID = "6c2b4a7f47d8670685e0dadd1f5bcdcd50ea1f88"   # Clash Royale 15.535 (cr_reader)
NULLS_LIBG_BUILD_ID = "179ac4bd38c205bc5041d372a79f1c2f929b1c30"      # Null's Royale 16.635 (probe/NULLS_READER.md)
EXPECTED_PROBE_SHA256 = "9a7de680a01105dd35a70c9db7981f2856babf561efe8d073c4652ea03ac29e2"
EXPECTED_PROBE_PATH = SONDE / "probe" / "out" / "cr_reader"
DEFAULT_GEOMETRY_PROFILES = HERE / "geometry_profiles.json"
GATE_STATUS_FLAGS = ("readOnly", "stepHook", "networkStepHook", "destroyHook")
MASK_DEBUG = True
TICK_MS = 50
COMMAND_DELAY_TICKS = 20   # the game applies a card / ability 20 ticks (1 s) after the touch
GAMEPLAY_MS = 300_000
DECISION_TICKS = 5

# MuMu's own adb.exe (the app finds it and passes it in KYLMARO_ADB).
DEFAULT_ADB = os.environ.get("KYLMARO_ADB", r"C:\Program Files\Netease\MuMuPlayer\nx_main\adb.exe")
DEFAULT_SERIAL = "127.0.0.1:16384"  # MuMu's first instance
# fast_tap: Clash AI's touch helper (their original binary, not modified). Missing = "input tap".
FAST_TAP_PATH = SONDE / "tools" / "fast_tap" / "fast_tap"
FAST_TAP_SHA256 = "18d81a8aac52cb955767d37c65a4b51669d4fb2e5935e7c69c5444b4f3bb1cc3"
FAST_TAP_REMOTE = "/data/local/tmp/light_fast_tap"
DEFAULT_CHECKPOINT = SONDE / "models" / "v15-general-migrated-16635.pt"

RULESET_ID = hashlib.sha256(b"supercell.160635013.x86_64").hexdigest()


class BridgeError(RuntimeError):
    pass


# ---------------------------------------------------------------- journal rotatif
class ReadPacer:
    """Lectures a intervalle fixe, de lecture a lecture (la duree de la lecture ne s'ajoute pas)."""

    def __init__(self, step_s: float) -> None:
        self.step_s = float(step_s)
        self.next_at: float | None = None

    def wait_s(self, now: float) -> float:
        """Attente avant la prochaine lecture. En retard : lire tout de suite, sans rattrapage en rafale."""
        due = now + self.step_s if self.next_at is None else self.next_at
        start = max(now, due)
        self.next_at = start + self.step_s
        return start - now


class RotatingJsonlWriter:
    """Ecrit un fichier JSONL avec rotation automatique au-dela de `max_bytes`."""

    def __init__(self, path: Path, *, max_bytes: int = 10 * 1024 * 1024, max_files: int = 5) -> None:
        self.path = path
        self.max_bytes = max(1024, int(max_bytes))
        self.max_files = max(1, int(max_files))
        self._fp = path.open("w", encoding="utf-8", buffering=1)
        self._written = 0

    def write_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record) + "\n"
        encoded_len = len(line.encode("utf-8"))
        if self._written + encoded_len > self.max_bytes and self._written > 0:
            self._rotate()
        self._fp.write(line)
        self._written += encoded_len

    def _rotate(self) -> None:
        self._fp.close()
        for idx in range(self.max_files - 1, 0, -1):
            src = self.path.with_name(f"{self.path.stem}.{idx}{self.path.suffix}")
            dst = self.path.with_name(f"{self.path.stem}.{idx + 1}{self.path.suffix}")
            if src.exists():
                src.replace(dst)
        first = self.path.with_name(f"{self.path.stem}.1{self.path.suffix}")
        if self.path.exists():
            self.path.replace(first)
        self._fp = self.path.open("w", encoding="utf-8", buffering=1)
        self._written = 0

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "RotatingJsonlWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ---------------------------------------------------------------- sonde
class Probe:
    def __init__(self, host: str, port: int, timeout: float = 8.0) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.last_ok = 0.0

    def request(self, command: str, *, tries: int = 3) -> dict:
        last: Exception | None = None
        self.attempts: list[str] = []
        for _ in range(tries):
            _t_try = time.monotonic()
            try:
                with socket.create_connection((self.host, self.port), self.timeout) as sock:
                    sock.sendall(command.encode() + b"\n")
                    chunks = b""
                    while not chunks.endswith(b"\n"):
                        block = sock.recv(1 << 20)
                        if not block:
                            break
                        chunks += block
                payload = json.loads(chunks)
            except Exception as error:
                last = error
                self.attempts.append(f"{command} {(time.monotonic() - _t_try) * 1000:.0f}ms {type(error).__name__}")
                time.sleep(0.15)
                continue
            if payload.get("ok"):
                self.last_ok = time.monotonic()
                self.attempts.append(f"{command} {(time.monotonic() - _t_try) * 1000:.0f}ms ok")
                return payload
            last = BridgeError(str(payload.get("error")))
            self.attempts.append(f"{command} {(time.monotonic() - _t_try) * 1000:.0f}ms refused: {str(payload.get('error'))[:60]}")
            time.sleep(0.15)
        raise BridgeError(f"{command}: {last}")

    def observe(self) -> dict:
        return self.request("observe")

    def observe_atomic(self) -> tuple[dict, Any]:
        """Capture atomique (ordinary + rich) identique a BattleEnvV1 sur Null's Royale.
        Retourne (ordinary_raw, RichTelemetrySnapshot | None). En cas d'echec transitoire
        de `observe-atomic`, bascule proprement sur `observe()` sans interrompre le match."""
        self.atomic_attempts: list[str] = []
        try:
            from native_runner.rich_telemetry_adapter import bind_rich_telemetry
            try:
                cap = self.request("observe-atomic", tries=3)
            finally:
                self.atomic_attempts = list(getattr(self, "attempts", []))
            raw = cap.get("ordinary")
            rich = cap.get("rich")
            if isinstance(raw, dict) and isinstance(rich, dict) and raw.get("ok") and rich.get("ok"):
                # Normalise les objets et projectiles de la sonde x86_64 vers le schema v3/v2 strict v1881.
                extra_obj_keys = ("deploying", "deployRemainingMs", "deployTimeMs", "zone", "kind")
                proj_v2_keys = {
                    "projectileDataGlobalId", "sourceEntityKey", "sourceEntityValidated",
                    "targetEntityKey", "targetEntityValidated", "homingTargetEntityKey",
                    "homingTargetEntityValidated", "destinationX", "destinationY",
                    "terminal", "nativePhase", "dragStage",
                }
                for obj in rich.get("objects") or ():
                    if isinstance(obj, dict):
                        for key in extra_obj_keys:
                            obj.pop(key, None)
                        proj = obj.get("projectile")
                        if isinstance(proj, dict):
                            # Renommage NR16.635 -> v1881 : secondaryTarget* -> homingTarget*
                            if "homingTargetEntityKey" not in proj:
                                proj["homingTargetEntityKey"] = proj.get("secondaryTargetEntityKey")
                            if "homingTargetEntityValidated" not in proj:
                                proj["homingTargetEntityValidated"] = bool(
                                    proj.get("secondaryTargetEntityValidated", False)
                                )
                            obj["projectile"] = {k: v for k, v in proj.items() if k in proj_v2_keys}
                snapshot = bind_rich_telemetry(raw, rich)
                self.last_rich = rich     # the rich frame as read (Hog 2.6 / daybreak reads its targets and buffs)
                return raw, snapshot
        except Exception as err:
            msg = f"{type(err).__name__}: {err}"
            if getattr(self, "_last_rich_err", None) != msg:
                self._last_rich_err = msg
                print(f"[rich fallback] {msg}", flush=True)
        return self.observe(), None


class Gate:
    """Attestation de la cible + surveillance des refus, verifiee a chaque decision."""

    def __init__(self, probe: Probe, probe_path: Path, libg_build_id: str, strict: bool = True) -> None:
        self.probe, self.probe_path, self.libg_build_id, self.strict = probe, probe_path, libg_build_id, strict
        self.attestation: dict = {}

    def verify_start(self) -> dict:
        if not self.probe_path.is_file():
            raise BridgeError(f"probe artifact missing: {self.probe_path}")
        local_sha = hashlib.sha256(self.probe_path.read_bytes()).hexdigest()
        payload = self.probe.request("attest", tries=1)["attestation"]
        status = self.probe.request("live-status", tries=1)

        problems = []
        if payload.get("probe_sha256") != local_sha:
            problems.append(f"sonde chargee {payload.get('probe_sha256')} != artefact local {local_sha}")
        if payload.get("libg_build_id") != self.libg_build_id:
            problems.append(f"build libg {payload.get('libg_build_id')} != {self.libg_build_id}")
        if payload.get("hook_install_ok") is not True:
            problems.append("hook_install_ok faux")
        if status.get("mode") != "live-observer":
            problems.append(f"mode {status.get('mode')}")
        for flag in GATE_STATUS_FLAGS:
            if status.get(flag) is not True:
                problems.append(f"live-status {flag} faux")
        if int(status.get("refusedCommands", 0)) != 0:
            problems.append(f"{status.get('refusedCommands')} commandes refusees")
        if problems:
            message = "new probe attestation: " + "; ".join(problems)
            if self.strict:
                raise BridgeError(message)
            print("WARNING " + message, flush=True)
        if status.get("active") is not True:
            print("no battle in progress: `active` will be required once the battle starts", flush=True)
        self.attestation = payload
        return {"probe_sha256_local": local_sha, "attestation": payload}

    def verify_tick(self, status: dict, require_active: bool = True) -> None:
        if int(status.get("refusedCommands", 0)) != 0:
            raise BridgeError("probe started refusing commands: stopping")
        if not require_active or status.get("active") is True:
            return
        try:
            if bool(self.probe.observe().get("ended")):
                return
        except BridgeError:
            pass
        raise BridgeError("probe inactive (battle manager lost): stopping")


# ---------------------------------------------------------------- geometrie ecran
@dataclass(frozen=True)
class Geometry:
    """Geometrie calibree par resolution (defaut : 900x2000, arene 226..1490, main y=1825)."""

    width: int = 900
    height: int = 2000
    hand_y: int = 1825
    hand_x0: int = 280
    hand_dx: int = 169
    arena_top: int = 226
    arena_bottom: int = 1490
    arena_left: int = 40
    arena_right: int = 860
    mirror_x: bool = False
    # Bords du terrain pour les taps (Clash Royale). arena_top/arena_bottom servent a l'affichage : avec eux,
    # 69 cartes sur 80 tombaient une case trop bas. None = ancien calcul (Null's, pas encore mesure).
    tap_top: float | None = None
    tap_bottom: float | None = None
    tap_left: float | None = None
    tap_right: float | None = None
    bottom_margin: float = 0.0       # marge basse minimale en pixels (Null's en demande une plus grande)
    row_shift: float = 0.0           # rows to move every tap up (-) or down (+) on screen, arena_top/bottom mapping
    ui: dict[str, tuple[int, int]] = field(default_factory=lambda: {
        "play_again": (310, 1652),
        "result_ok": (590, 1652),
        "home_focus": (450, 900),
        "home_combat": (450, 1640),
        "reward_bubble": (190, 870),
        "reward_dismiss": (450, 1850),
        "ability_1": (807, 1610),   # bouton de droite (seule capacite, ou la plus ancienne)
        "ability_2": (93, 1610),    # bouton de gauche (deuxieme capacite)
    })

    @classmethod
    def from_profile(cls, profile_path: Path, resolution: str | None = None, *, mirror_x: bool = False) -> "Geometry":
        if not profile_path.is_file():
            return cls(mirror_x=mirror_x)
        data = json.loads(profile_path.read_text(encoding="utf-8"))
        profiles = data.get("profiles") or {}
        key = resolution if (resolution and resolution in profiles) else data.get("default", "900x2000")
        entry = profiles.get(key)
        if not isinstance(entry, dict):
            return cls(mirror_x=mirror_x)
        ui_raw = entry.get("ui") or {}
        ui_parsed = {k: (int(v[0]), int(v[1])) for k, v in ui_raw.items() if isinstance(v, (list, tuple)) and len(v) == 2}
        return cls(
            width=int(entry.get("width", 900)),
            height=int(entry.get("height", 2000)),
            hand_y=int(entry.get("hand_y", 1705)),
            hand_x0=int(entry.get("hand_x0", 265)),
            hand_dx=int(entry.get("hand_dx", 205)),
            arena_top=int(entry.get("arena_top", 120)),
            arena_bottom=int(entry.get("arena_bottom", 1500)),
            arena_left=int(entry.get("arena_left", 50)),
            arena_right=int(entry.get("arena_right", 850)),
            tap_top=entry.get("tap_top"),
            tap_bottom=entry.get("tap_bottom"),
            tap_left=entry.get("tap_left"),
            tap_right=entry.get("tap_right"),
            mirror_x=mirror_x,
            ui=ui_parsed or cls().ui,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width, "height": self.height,
            "hand_y": self.hand_y, "hand_x0": self.hand_x0, "hand_dx": self.hand_dx,
            "arena_top": self.arena_top, "arena_bottom": self.arena_bottom,
            "arena_left": self.arena_left, "arena_right": self.arena_right,
            "tap_top": self.tap_top, "tap_bottom": self.tap_bottom,
            "tap_left": self.tap_left, "tap_right": self.tap_right,
            "mirror_x": self.mirror_x,
            "bottom_margin": self.bottom_margin, "row_shift": self.row_shift,
        }

    def card_point(self, hand_index: int) -> tuple[int, int]:
        if not 0 <= hand_index <= 3:
            raise BridgeError(f"hand slot outside 0..3: {hand_index}")
        return (self.hand_x0 + self.hand_dx * hand_index, self.hand_y)

    def ability_point(self, slot: int = 1) -> tuple[int, int]:
        pt = self.ui.get(f"ability_{slot}") or self.ui.get("ability_1", (807, 1610))
        return (int(pt[0]), int(pt[1]))

    def arena_point(self, col: int, row: int, owner: int,
                    offset: tuple[float, float] | None = None) -> tuple[int, int]:
        """Screen pixel of a native cell. `offset` is the model's sub-tile anchor (-0.5..0.5 tiles, native
        axes): 2x2 buildings such as Furnace sit on a tile corner, not a tile centre."""
        if not (0 <= col < 18 and 0 <= row < 32):
            raise BridgeError(f"cell outside arena: col={col} row={row}")
        ox, oy = (float(offset[0]), float(offset[1])) if offset else (0.0, 0.0)
        # Prouve par capture + observe simultanes :
        # Camp 0 : x=14500 est a GAUCHE, x=3500 a DROITE, y=3000 en BAS -> col=17-col, row=31-row.
        # Camp 1 (rotation 180 deg) : x=3500 est a GAUCHE, x=14500 a DROITE, y=29000 en BAS -> col, row.
        if owner == 0:
            col = 17 - col
            row = 31 - row
            ox, oy = -ox, -oy                 # side 0 sees the board rotated 180 degrees
        left = self.arena_left if self.tap_left is None else self.tap_left
        right = self.arena_right if self.tap_right is None else self.tap_right
        x = left + (col + 0.5 + ox) * (right - left) / 18.0
        # Derniere ligne (derriere le Roi) : en 900x2000, y=1431 passe toujours, y=1455 est toujours refuse.
        if self.tap_top is not None and self.tap_bottom is not None:
            row_height = (self.tap_bottom - self.tap_top) / 32.0
            y = min(self.tap_top + (row + 0.5 + oy) * row_height, self.tap_bottom - 0.55 * row_height)
        else:
            row_height = (self.arena_bottom - self.arena_top) / 32.0
            y = self.arena_top + (row + 0.5 + oy + self.row_shift) * row_height
            y = min(y, self.arena_bottom - max(float(self.bottom_margin), 1.5 * row_height))
        if self.mirror_x:
            x = self.width - x
        return (int(round(x)), int(round(y)))


def detect_resolution(adb: str, serial: str) -> str | None:
    try:
        proc = subprocess.run([adb, "-s", serial, "shell", "wm", "size"],
                              capture_output=True, text=True, timeout=5, check=False)
        match = re.search(r"(\d+)x(\d+)", proc.stdout or "")
        return f"{match.group(1)}x{match.group(2)}" if match else None
    except Exception:
        return None


def parse_touch_device(getevent_lp: str) -> tuple[str, int, int] | None:
    """Premier peripherique multitouch de la sortie de "getevent -lp" : (chemin, max_x, max_y)."""
    for block in re.split(r"(?m)^add device \d+: ", getevent_lp)[1:]:
        mx = re.search(r"ABS_MT_POSITION_X.*?max\s+(\d+)", block)
        my = re.search(r"ABS_MT_POSITION_Y.*?max\s+(\d+)", block)
        path = block.split(None, 1)[0] if block.split() else ""
        if mx and my and int(mx.group(1)) > 0 and int(my.group(1)) > 0 and path.startswith("/dev/input/event"):
            return path, int(mx.group(1)), int(my.group(1))
    return None


def raw_tap_command(dev: str, x: int, y: int) -> str:
    """Commande shell d'un appui puis d'un relachement (slot 0) sur le peripherique tactile."""
    down = ((3, 47, 0), (3, 57, 4242), (3, 53, int(x)), (3, 54, int(y)), (1, 330, 1), (0, 0, 0))
    up = ((3, 47, 0), (3, 57, 4294967295), (1, 330, 0), (0, 0, 0))
    send = lambda events: "; ".join(f"sendevent {dev} {t} {c} {v}" for t, c, v in events)
    return f"su 0 sh -c '{send(down)}; sleep 0.08; {send(up)}'"


class FastTap:
    """Pilote de fast_tap, qui reste ouvert dans l'emulateur et ecrit sur l'ecran tactile existant.
    Seuls les appuis simples sont utilises (`taph`, `placeh`)."""

    HOLD_MS, GAP_MS = 16, 8   # Clash AI's default settings

    def __init__(self, adb: str, serial: str, device: str) -> None:
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._base = [adb, "-s", serial]
        self._flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if hashlib.sha256(FAST_TAP_PATH.read_bytes()).hexdigest() != FAST_TAP_SHA256:
            raise RuntimeError("unexpected fast_tap file")
        if FAST_TAP_SHA256 not in self._run("shell", f"sha256sum {FAST_TAP_REMOTE}"):
            self._run("push", str(FAST_TAP_PATH), FAST_TAP_REMOTE)
            if FAST_TAP_SHA256 not in self._run("shell", f"chmod 755 {FAST_TAP_REMOTE}; sha256sum {FAST_TAP_REMOTE}"):
                raise RuntimeError("could not copy fast_tap to the emulator")
        self._proc = subprocess.Popen([*self._base, "shell", f"su 0 {FAST_TAP_REMOTE} {device}"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, creationflags=self._flags)
        threading.Thread(target=self._read, args=(self._proc.stdout,), daemon=True).start()
        if '"ready"' not in self._answer(5.0):
            self.close()
            raise RuntimeError("fast_tap did not start")

    def _run(self, *args: str) -> str:
        r = subprocess.run([*self._base, *args], capture_output=True, text=True, timeout=15,
                           creationflags=self._flags)
        return r.stdout or ""

    def _read(self, stream) -> None:
        for line in iter(stream.readline, b""):
            self._lines.put(line.decode("utf-8", "replace"))
        self._lines.put("")     # programme termine

    def _answer(self, timeout_s: float) -> str:
        try:
            return self._lines.get(timeout=timeout_s)
        except queue.Empty:
            return ""

    def send(self, command: str) -> bool:
        """True si le geste est parti. False = rien n'a ete touche, l'appelant peut utiliser "input tap"."""
        if self._proc is None or self._proc.poll() is not None:
            self.close()
            return False
        try:
            self._proc.stdin.write((command + "\n").encode("ascii"))
            self._proc.stdin.flush()
        except (OSError, ValueError):
            self.close()
            return False
        answer = self._answer(1.0)
        if '"error"' in answer:
            self.close()
            return False
        if not answer:
            # Geste peut-etre deja fait : ne pas le rejouer, la confirmation par la sonde tranchera.
            print("[TOUCH] fast_tap stopped answering: back to ADB taps", flush=True)
            self.close()
        return True

    def tap(self, x: int, y: int) -> bool:
        return self.send(f"taph {x} {y} {self.HOLD_MS}")

    def place(self, x0: int, y0: int, x1: int, y1: int) -> bool:
        return self.send(f"placeh {x0} {y0} {x1} {y1} {self.GAP_MS} {self.HOLD_MS}")

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.stdin.write(b"quit\n")
            proc.stdin.close()
            proc.wait(timeout=1.0)
        except Exception:
            proc.kill()


class Touch:
    def __init__(self, adb: str, serial: str, geometry: Geometry, *, dry_run: bool, pause_ms: int = 120) -> None:
        self.adb, self.serial, self.geometry, self.dry_run, self.pause_ms = adb, serial, geometry, dry_run, pause_ms
        self.log: list[dict] = []
        self.last_play = 0.0
        # Pre-select (--preselect): the hand slot the game has selected after our tap, and its card.
        # Tapping a selected card deselects it, so play() only taps the tile when the card is already up.
        self.selected_slot: int | None = None
        self.selected_card: int | None = None
        self.last_select = 0.0
        self.play_label: dict | None = None   # card name + play % for the overlay line (display only)
        self._shell_proc: subprocess.Popen | None = None
        self._cmd_seq: int = 0
        # (peripherique, max_x, max_y) du tactile, ou None : raw_tap passe alors par "input tap"
        self._touch_dev: tuple[str, int, int] | None = self._detect_touch_device()
        self._fast: FastTap | None = self._start_fast_tap()

    def _start_fast_tap(self) -> FastTap | None:
        """KYLMARO_FAST_TAP=0 desactive fast_tap."""
        if self.dry_run or self._touch_dev is None or os.environ.get("KYLMARO_FAST_TAP") == "0":
            return None
        try:
            fast = FastTap(self.adb, self.serial, self._touch_dev[0])
        except Exception as error:
            print(f"[TOUCH] fast_tap unavailable ({error}): using ADB taps", flush=True)
            return None
        print("[TOUCH] fast_tap ready", flush=True)
        return fast

    def _device_point(self, x: int, y: int) -> tuple[int, int]:
        _, max_x, max_y = self._touch_dev
        return round(x * max_x / self.geometry.width), round(y * max_y / self.geometry.height)

    def _detect_touch_device(self) -> tuple[str, int, int] | None:
        """Cherche l'ecran tactile de l'emulateur (le numero /dev/input/eventN change d'un PC a l'autre)."""
        if self.dry_run:
            return None
        for prefix in ("", "su 0 "):
            try:
                out = subprocess.run([self.adb, "-s", self.serial, "shell", prefix + "getevent -lp"],
                                     capture_output=True, text=True, timeout=6,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout or ""
            except Exception:
                continue
            dev = parse_touch_device(out)
            if dev is not None:
                if (dev[1] > dev[2]) != (self.geometry.width > self.geometry.height):
                    break   # axes tournes par rapport a l'ecran : "input tap" est plus sur
                return dev
        print("[AUTO-UI] touch device not found: using plain ADB taps for the menu buttons", flush=True)
        return None

    def _ensure_shell(self) -> subprocess.Popen | None:
        if self.dry_run:
            return None
        if self._shell_proc is not None and self._shell_proc.poll() is None:
            return self._shell_proc
        self._close_shell()
        try:
            self._shell_proc = subprocess.Popen(
                [self.adb, "-s", self.serial, "shell"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            return self._shell_proc
        except Exception:
            self._shell_proc = None
            return None

    def close(self) -> None:
        if self._fast is not None:
            self._fast.close()
        self._close_shell()

    def _close_shell(self) -> None:
        proc = self._shell_proc
        self._shell_proc = None
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write("exit\n")
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _adb_shell(self, *args: str) -> None:
        if self.dry_run:
            return
        cmd_str = " ".join(args)
        proc = self._ensure_shell()
        if proc is not None and proc.stdin is not None and proc.stdout is not None:
            self._cmd_seq += 1
            marker = f"__KYLMARO_OK_{self._cmd_seq}__"
            try:
                proc.stdin.write(f"{cmd_str}; echo {marker}\n")
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise BrokenPipeError("adb shell persistant ferme")
                    if marker in line:
                        return
            except Exception:
                self._close_shell()
        # Repli securise si le shell persistant a ete interrompu
        subprocess.run([self.adb, "-s", self.serial, "shell", *args],
                       check=True, timeout=15,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def tap(self, x: int, y: int) -> None:
        if self._fast is not None and self._fast.tap(*self._device_point(x, y)):
            return
        self._adb_shell("input", "tap", str(x), str(y))

    def raw_tap(self, x: int, y: int) -> None:
        """Tap par evenements du tactile ("input tap" est muet sur certains ecrans de menu).
        Les commandes sont envoyees directement : aucun script a installer dans l'emulateur."""
        if self._touch_dev is None:
            self.tap(int(x), int(y))
            return
        self._adb_shell(raw_tap_command(self._touch_dev[0], *self._device_point(x, y)))

    def swipe(self, x0: int, y0: int, x1: int, y1: int, duration_ms: int = 240) -> None:
        self._adb_shell("input", "swipe", str(x0), str(y0), str(x1), str(y1), str(duration_ms))

    def select(self, hand_index: int, card_id: int | None = None) -> None:
        """Tap a hand card once so it shows selected in the game (nothing is placed)."""
        if self.dry_run:
            return
        x, y = self.geometry.card_point(hand_index)
        self.tap(x, y)
        self.selected_slot, self.selected_card = int(hand_index), card_id
        self.last_select = time.monotonic()

    def clear_selection(self) -> None:
        self.selected_slot = self.selected_card = None

    # Emote menu (measured on Null's Royale 900x2000): 8 emotes in two rows over the arena,
    # 6 quick-chat phrases where the hand normally is. The button that opens the menu is set per screen.
    EMOTE_POINTS = {
        "skeleton_cry": (231, 1473), "king_laugh": (396, 1473), "foam_finger": (559, 1473), "pixel_king": (718, 1473),
        "pig": (231, 1606), "goblin_kiss": (396, 1606), "goblin_flex": (559, 1606), "goblin_smug": (718, 1606),
        "good_luck": (267, 1793), "well_played": (535, 1793), "wow": (774, 1793),
        "thanks": (267, 1880), "good_game": (535, 1880), "oops": (774, 1880),
    }

    def emote(self, key: str, button: tuple[int, int]) -> None:
        """Open the emote menu and send one emote (the menu closes itself)."""
        if self.dry_run:
            return
        sx, sy = self.geometry.width / 900.0, self.geometry.height / 2000.0
        ex, ey = self.geometry.ui.get(f"emote_{key}") or self.EMOTE_POINTS[key]
        if not self.geometry.ui.get(f"emote_{key}"):
            ex, ey = int(ex * sx), int(ey * sy)
        self.tap(int(button[0]), int(button[1]))
        time.sleep(0.22)                     # menu slide-in
        self.tap(int(ex), int(ey))
        self.clear_selection()               # the menu may have cleared the pre-selected card
        self.last_play = time.monotonic()    # the next play waits its usual gap: the menu is closing

    # In a match: open the menu in one decision step, send the emote at the start of the next one, so the
    # decision loop never sleeps through the menu animation (it used to skip a model step per emote).
    emote_open_at: float = 0.0
    emote_key: str | None = None

    def emote_begin(self, key: str, button: tuple[int, int]) -> None:
        if self.dry_run or self.emote_key is not None:
            return
        self.tap(int(button[0]), int(button[1]))
        self.emote_key, self.emote_open_at = key, time.monotonic()
        self.clear_selection()

    def emote_finish(self) -> None:
        if self.emote_key is None:
            return
        wait = 0.22 - (time.monotonic() - self.emote_open_at)
        if wait > 0:
            time.sleep(wait)
        sx, sy = self.geometry.width / 900.0, self.geometry.height / 2000.0
        ex, ey = self.geometry.ui.get(f"emote_{self.emote_key}") or self.EMOTE_POINTS[self.emote_key]
        if not self.geometry.ui.get(f"emote_{self.emote_key}"):
            ex, ey = int(ex * sx), int(ey * sy)
        self.tap(int(ex), int(ey))
        self.emote_key = None
        self.clear_selection()
        self.last_play = time.monotonic()

    def play(self, owner: int, hand_index: int, col: int, row: int, *, use_swipe: bool = True,
             offset: tuple[float, float] | None = None) -> dict:
        card = self.geometry.card_point(hand_index)
        arena = (self.geometry.arena_point(col, row, owner, offset) if offset
                 else self.geometry.arena_point(col, row, owner))
        record = {"card": card, "arena": arena, "hand_index": hand_index, "cell": (col, row),
                  "dry_run": self.dry_run, "mode": ("swipe" if use_swipe else "tap")}
        preselected = self.selected_slot == int(hand_index)
        self.clear_selection()              # after a play the game has nothing selected
        label, self.play_label = self.play_label, None
        if not self.dry_run:
            gap = 0.06 - (time.monotonic() - self.last_select)
            if gap > 0:
                time.sleep(gap)             # 60 ms max: never on top of a selection tap still in flight
            _write_play_line(card, arena, self.geometry, label)
            if preselected and not use_swipe:
                # The card is already selected: a second tap on it would deselect it. Tap the tile only.
                self.tap(arena[0], arena[1])
                record["mode"] = "tile_tap"
            elif use_swipe:
                self.swipe(card[0], card[1], arena[0], arena[1], 220)
            elif self._fast is not None and self._fast.place(*self._device_point(*card), *self._device_point(*arena)):
                record["mode"] = "fast_tap"
            else:
                # Double-tap en une seule ligne sur le shell ADB persistant (0 spawn adb.exe).
                self._adb_shell(
                    f"input tap {card[0]} {card[1]} && sleep {self.pause_ms / 1000.0:.3f} && input tap {arena[0]} {arena[1]}"
                )
            self.last_play = time.monotonic()
        self.log.append(record)
        return record

    def activate_ability(self, source_entity: int | None = None, slot: int = 1) -> dict:
        pt = self.geometry.ability_point(slot)
        record = {"ability": pt, "slot": slot, "source_entity": source_entity,
                  "dry_run": self.dry_run, "mode": "tap"}
        if not self.dry_run:
            self.tap(pt[0], pt[1])
            self.last_play = time.monotonic()
        self.log.append(record)
        return record


# ---------------------------------------------------------------- suivi etat combat
@dataclass
class TrackedPendingAction:
    owner: int
    hand_slot: int
    card_id: int
    cost: float
    col: int
    row: int
    requested_tick: int
    created_monotonic: float
    pre_elixir: float
    pre_object_ids: frozenset[int]
    timeout_s: float = 1.0
    offset: tuple[float, float] | None = None
    confirmed_tick: int | None = None


HERO_UNIT_OFFSET = 203000000 - 26000000   # Hero units on the board: card 26000042 -> unit card id 203000042


def _card_object_ids(card_id: int) -> set[int]:
    """Card ids a played card's own board objects can carry: the card itself, or its Hero unit id."""
    ids = {int(card_id)}
    if 26000000 <= int(card_id) < 27000000:
        ids.add(int(card_id) + HERO_UNIT_OFFSET)
    return ids


class PendingActionTracker:
    """Suit les poses en attente de confirmation, calcule effective_elixir et bloque
    temporairement (1 s) les emplacements dont le geste a echoue."""

    def __init__(self, *, block_duration_s: float = 1.0) -> None:
        self.block_duration_s = block_duration_s
        self.pending: list[TrackedPendingAction] = []
        self.blocked_slots: dict[int, float] = {}
        self.blocked_cells: dict[tuple[int, int], float] = {}
        self.confirmed_count: int = 0
        self.expired_count: int = 0
        # Confirmed plays whose card has not landed yet (the game applies a card 20 ticks after the touch).
        # The model keeps seeing them as "on the way" until then, as in training.
        self.landing: list[TrackedPendingAction] = []
        self.place_log: list[dict] = []
        self.ability_blocked: dict[int, float] = {}
        # Echecs repetes sur une meme zone : blocage de plus en plus long (3 s, 6 s, 12 s... max 30 s),
        # sinon le modele retape sans fin une case injouable (ex. derriere le Roi sur Null's Royale).
        self.cell_failures: dict[tuple[int, int], int] = {}

    def _block_failed_cell(self, col: int, row: int, t: float) -> None:
        n = self.cell_failures.get((col, row), 0) + 1
        for dc in (-1, 0, 1):
            key = (col + dc, row)
            self.cell_failures[key] = max(self.cell_failures.get(key, 0), n if dc == 0 else n - 1)
        dur = min(30.0, max(3.0, self.block_duration_s) * (2 ** (n - 1)))
        for dc in (-1, 0, 1):
            if 0 <= col + dc < 18:
                key = (col + dc, row)
                self.blocked_cells[key] = max(self.blocked_cells.get(key, 0.0), t + (dur if dc == 0 else dur / 2))

    def block_ability(self, source_entity: int, *, seconds: float = 1.5, now: float | None = None) -> None:
        """Le bouton de capacite vient d'etre touche : on ne le re-propose pas tant qu'il se resout."""
        self.ability_blocked[int(source_entity)] = (time.monotonic() if now is None else now) + seconds

    def is_ability_blocked(self, source_entity: int, *, now: float | None = None) -> bool:
        exp = self.ability_blocked.get(int(source_entity))
        if exp is None:
            return False
        if (time.monotonic() if now is None else now) >= exp:
            del self.ability_blocked[int(source_entity)]
            return False
        return True

    def register(
        self,
        *,
        owner: int,
        hand_slot: int,
        card_id: int,
        cost: float,
        col: int,
        row: int,
        tick: int,
        pre_elixir: float,
        pre_object_ids: frozenset[int],
        now: float | None = None,
        timeout_s: float = 2.2,
        offset: tuple[float, float] | None = None,
    ) -> TrackedPendingAction:
        entry = TrackedPendingAction(
            owner=owner, hand_slot=hand_slot, card_id=card_id, cost=float(cost),
            col=col, row=row, requested_tick=tick,
            created_monotonic=(time.monotonic() if now is None else now),
            pre_elixir=pre_elixir, pre_object_ids=pre_object_ids,
            timeout_s=timeout_s, offset=offset,
        )
        self.pending.append(entry)
        return entry

    def mark_failed(self, hand_slot: int, col: int, row: int, *, now: float | None = None) -> None:
        ts = (time.monotonic() if now is None else now) + self.block_duration_s
        self.blocked_slots[hand_slot] = ts
        self.blocked_cells[(col, row)] = ts

    def is_slot_blocked(self, hand_slot: int, *, now: float | None = None) -> bool:
        if any(p.hand_slot == hand_slot for p in self.pending):
            return True
        t = time.monotonic() if now is None else now
        exp = self.blocked_slots.get(hand_slot)
        if exp is None:
            return False
        if t >= exp:
            del self.blocked_slots[hand_slot]
            return False
        return True

    def is_cell_blocked(self, col: int, row: int, *, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        exp = self.blocked_cells.get((col, row))
        if exp is None:
            return False
        if t >= exp:
            del self.blocked_cells[(col, row)]
            return False
        return True

    def is_confirmed(self, entry: TrackedPendingAction, raw: dict) -> bool:
        try:
            me = _owner_of(raw, entry.owner)
        except BridgeError:
            return False
        elixir_now = float(me.get("elixir") or 0.0)
        drop_threshold = max(0.3, entry.cost - 1.1)
        if elixir_now <= entry.pre_elixir - drop_threshold:
            return True
        for h in me.get("hand") or ():
            if int(h.get("handIndex", -1)) == entry.hand_slot:
                if int(h.get("cardId", -1)) != entry.card_id:
                    return True
        # A new object counts only if it is this card's own (unit, building or spell). Any new object of ours used
        # to count: a Furnace's Fire Spirit or a Witch's Skeleton spawning just then made a missed tap look played,
        # the model then waited for a card that never came, and the failed-play count stayed too low.
        own_ids = _card_object_ids(entry.card_id)
        for obj in raw.get("objects") or ():
            if int(obj.get("owner", -1)) == entry.owner and int(obj.get("cardId", -1)) in own_ids:
                oid = int(obj.get("nativeObjectId", 0))
                if oid > 0 and oid not in entry.pre_object_ids:
                    return True
        return False

    def reconcile(self, raw: dict, *, now: float | None = None) -> list[TrackedPendingAction]:
        t = time.monotonic() if now is None else now
        confirmed: list[TrackedPendingAction] = []
        still_pending: list[TrackedPendingAction] = []
        tick_now = int(raw.get("tick") or 0)
        self._update_landing(raw, tick_now)
        for entry in self.pending:
            if self.is_confirmed(entry, raw):
                confirmed.append(entry)
                self.confirmed_count += 1
                self.cell_failures.pop((entry.col, entry.row), None)
                entry.confirmed_tick = tick_now
                self.landing.append(entry)
            elif (t - entry.created_monotonic) < entry.timeout_s:
                still_pending.append(entry)
            else:
                self.expired_count += 1
                # Bloque temporairement la case en echec pour eviter de boucler sur une case non cliquable.
                self._block_failed_cell(entry.col, entry.row, t)
        self.pending = still_pending
        return confirmed

    LAND_GRACE_TICKS = 12          # stop showing a card as "on the way" this long after it was due

    def _update_landing(self, raw: dict, tick_now: int) -> None:
        """Find each confirmed card's unit when it appears: log where/when it landed vs the request."""
        keep = []
        for e in self.landing:
            hit = None
            own_ids = _card_object_ids(e.card_id)
            for obj in raw.get("objects") or ():
                if int(obj.get("owner", -1)) != e.owner or int(obj.get("cardId", -1)) not in own_ids:
                    continue
                oid = int(obj.get("nativeObjectId", 0))
                if oid > 0 and oid not in e.pre_object_ids:
                    hit = obj
                    break
            due = e.requested_tick + COMMAND_DELAY_TICKS
            if hit is not None:
                try:
                    lx, ly = float(hit.get("x")), float(hit.get("y"))
                    ox, oy = e.offset or (0.0, 0.0)
                    want_x, want_y = (e.col + 0.5 + ox) * 1000.0, (e.row + 0.5 + oy) * 1000.0
                    self.place_log.append({"card": e.card_id, "cell": [e.col, e.row], "offset": [ox, oy],
                                           "dx_tiles": round((lx - want_x) / 1000.0, 2),
                                           "dy_tiles": round((ly - want_y) / 1000.0, 2),
                                           "late_ticks": tick_now - due})
                except (TypeError, ValueError):
                    pass
            elif tick_now <= due + self.LAND_GRACE_TICKS:
                keep.append(e)
        self.landing = keep

    @property
    def reserved_elixir(self) -> float:
        return sum(p.cost for p in self.pending)

    @property
    def decision_ready(self) -> bool:
        return len(self.pending) == 0

    def to_contracts(self) -> tuple:
        from native_runner.contracts import ActionKind, ActionV1, PendingActionV1, TargetKind

        out = []
        for p in list(self.pending) + list(self.landing):
            out.append(PendingActionV1(
                action=ActionV1(
                    owner=p.owner,
                    kind=ActionKind.PLAY_CARD,
                    hand_slot=p.hand_slot,
                    card_id=(int(p.card_id) if int(p.card_id or 0) > 0 else None),
                    target_kind=TargetKind.GRID,
                    target_grid=(p.col, p.row),
                ),
                requested_tick=p.requested_tick,
                expected_execution_tick=p.requested_tick + COMMAND_DELAY_TICKS,
                status="queued",
            ))
        return tuple(out)


class OpponentDeckTracker:
    """Remplace progressivement le deck adverse factice par les cartes reellement observees."""

    def __init__(self, opponent_owner: int, initial_deck: tuple[int, ...] | None = None) -> None:
        self.opponent_owner = opponent_owner
        self.placeholder = tuple(range(26000000, 26000008))
        self.observed: list[int] = []
        if initial_deck and len(initial_deck) == 8 and tuple(initial_deck) != self.placeholder:
            self.observed = list(initial_deck)

    def update(self, raw: dict) -> tuple[int, ...]:
        for player in raw.get("players") or ():
            if int(player.get("owner", -1)) == self.opponent_owner:
                for entry in player.get("deck") or ():
                    cid = int(entry.get("cardId", 0))
                    self._record(cid)
                for entry in player.get("hand") or ():
                    cid = int(entry.get("cardId", 0))
                    self._record(cid)
        for obj in raw.get("objects") or ():
            if int(obj.get("owner", -1)) == self.opponent_owner:
                cid = int(obj.get("cardId", -1))
                # Exclut les tours (5000000+) et les identifiants invalides (-1/0)
                if cid >= 26000000:
                    self._record(cid)
        return self.deck

    def _record(self, card_id: int) -> None:
        if card_id > 0 and card_id not in self.observed and len(self.observed) < 8:
            self.observed.append(card_id)

    @property
    def deck(self) -> tuple[int, ...]:
        result = list(self.observed)
        for fallback in self.placeholder:
            if len(result) >= 8:
                break
            if fallback not in result:
                result.append(fallback)
        return tuple(result[:8])


class RevealedCardTracker:
    """V4 parity with FirstLight BattleEnvV1._revealed: per owner, the cards that owner has PUBLICLY played.

    A card counts once an object carrying its card id appears on the board for that owner (troops,
    buildings and spells all do).  Hands/decks are deliberately ignored: Null's exposes both hands, and
    FirstLight's feature means "played", not "held"."""

    def __init__(self, card_specs: Any) -> None:
        self.card_specs = card_specs
        self.revealed: dict[int, set[int]] = {0: set(), 1: set()}

    def update(self, raw: dict) -> None:
        for obj in raw.get("objects") or ():
            owner = int(obj.get("owner", -1))
            cid = int(obj.get("cardId", -1) or -1)
            if owner in (0, 1) and 26000000 <= cid < 29000000 and cid in self.card_specs:
                self.revealed[owner].add(cid)

    def cards(self, owner: int) -> tuple[int, ...]:
        return tuple(sorted(self.revealed.get(owner, ())))


def _elixir_multiplier(elapsed_ms: int) -> float:
    """V4 parity: TimeStateV1.elixir_multiplier as BattleEnvV1 sets it (x1 / x2 / x3), same boundaries as
    _elixir_bar_ms.  Left at its 1.0 default, the model was told 'single elixir' for the whole match."""
    if elapsed_ms >= 240_000:
        return 3.0
    if elapsed_ms >= 120_000:
        return 2.0
    return 1.0


class EventTracker:
    """Genere un anneau d'EventV1 par difference entre observations consecutives."""

    def __init__(self, *, max_events: int = 32, window_ticks: int = 40) -> None:
        self.ring: deque = deque(maxlen=max_events)
        self.window_ticks = window_ticks
        self._prev_objects: dict[int, dict] = {}
        self._prev_tick: int | None = None
        self._birth_tick: dict[int, int] = {}
        self.velocities: dict[int, tuple[float, float]] = {}
        self._prev_hand: dict[int, dict[int, int]] = {}
        self._prev_king_activated: dict[int, bool] = {}
        self._prev_tower_target: dict[int, int | None] = {}
        self._prev_entity_target: dict[int, int | None] = {}

    def birth_tick(self, entity_id: int, default_tick: int) -> int:
        return self._birth_tick.get(entity_id, default_tick)

    def update_rich(self, tick: int, towers: list, entities: list) -> tuple:
        """Genere les evenements riches (tower_activate, tower_aggro_change,
        target_acquire/change/lose) a partir des etats construits."""
        from native_runner.contracts import EventV1

        seen_towers: set[int] = set()
        for t in towers:
            tid = int(t.entity_id)
            seen_towers.add(tid)
            if t.tower_kind == "king":
                act = "activated" in t.status
                prev_act = self._prev_king_activated.get(tid)
                if prev_act is False and act:
                    self.ring.append(EventV1(
                        tick=tick,
                        event_type="tower_activate",
                        owner=t.owner,
                        entity_id=tid,
                        card_id=None,
                        position=t.position,
                        data={"kind": "tower-king"},
                    ))
                self._prev_king_activated[tid] = act
            if tid in self._prev_tower_target and self._prev_tower_target[tid] != t.visible_target:
                self.ring.append(EventV1(
                    tick=tick,
                    event_type="tower_aggro_change",
                    owner=t.owner,
                    entity_id=tid,
                    card_id=None,
                    position=t.position,
                    data={"kind": t.tower_kind, "target_entity": t.visible_target},
                ))
            self._prev_tower_target[tid] = t.visible_target

        seen_entities: set[int] = set()
        for e in entities:
            eid = int(e.entity_id)
            seen_entities.add(eid)
            if eid in self._prev_entity_target:
                prev_tgt = self._prev_entity_target[eid]
                cur_tgt = e.visible_target
                if prev_tgt != cur_tgt:
                    if prev_tgt is None and cur_tgt is not None:
                        ev_type = "target_acquire"
                    elif prev_tgt is not None and cur_tgt is None:
                        ev_type = "target_lose"
                    else:
                        ev_type = "target_change"
                    self.ring.append(EventV1(
                        tick=tick,
                        event_type=ev_type,
                        owner=e.owner,
                        entity_id=eid,
                        card_id=e.card_id,
                        position=e.position,
                        data={"kind": e.entity_kind, "target_entity": cur_tgt},
                    ))
            self._prev_entity_target[eid] = e.visible_target

        # Purge des entites disparues
        for dead in list(self._prev_entity_target):
            if dead not in seen_entities:
                del self._prev_entity_target[dead]

        cutoff = tick - self.window_ticks
        return tuple(ev for ev in self.ring if ev.tick >= cutoff)

    def update(self, raw: dict) -> tuple:
        from native_runner.contracts import EventV1

        tick = int(raw.get("tick") or 0)
        dt = (tick - self._prev_tick) if (self._prev_tick is not None and tick > self._prev_tick) else 0
        curr_objects: dict[int, dict] = {}
        new_velocities: dict[int, tuple[float, float]] = {}
        for item in raw.get("objects") or ():
            oid = int(item.get("nativeObjectId", 0))
            if oid > 0:
                curr_objects[oid] = item
                if oid not in self._birth_tick:
                    self._birth_tick[oid] = tick
                prev = self._prev_objects.get(oid)
                if prev is not None and dt > 0:
                    vx = (float(item.get("x", 0)) - float(prev.get("x", 0))) / float(dt)
                    vy = (float(item.get("y", 0)) - float(prev.get("y", 0))) / float(dt)
                    new_velocities[oid] = (vx, vy)
                elif oid in self.velocities:
                    new_velocities[oid] = self.velocities[oid]
        self.velocities = new_velocities

        if self._prev_objects:
            for oid, item in curr_objects.items():
                if oid not in self._prev_objects:
                    pos = (float(item.get("x", 0)), float(item.get("y", 0)))
                    cid = int(item.get("cardId", -1))
                    kind = str(item.get("kind") or "unknown")
                    ev_type = (
                        "projectile_spawn" if kind == "projectile"
                        else ("area_create" if kind in ("spell", "effect") else "spawn")
                    )
                    self.ring.append(EventV1(
                        tick=tick,
                        event_type=ev_type,
                        owner=(int(item["owner"]) if item.get("owner") is not None else None),
                        entity_id=oid,
                        card_id=(cid if cid > 0 else None),
                        position=pos,
                        data={"kind": kind},
                    ))
                else:
                    old = self._prev_objects[oid]
                    pos = (float(item.get("x", 0)), float(item.get("y", 0)))
                    kind = str(item.get("kind") or "unknown")
                    item_owner = int(item["owner"]) if item.get("owner") is not None else None
                    is_tower = _tower_kind(item) is not None
                    old_hp = old.get("hp")
                    cur_hp = item.get("hp")
                    if old_hp is not None and cur_hp is not None:
                        dhp = float(old_hp) - float(cur_hp)
                        if dhp > 0.0:
                            self.ring.append(EventV1(
                                tick=tick,
                                event_type=("tower_damage" if is_tower else "damage"),
                                owner=item_owner,
                                entity_id=oid,
                                card_id=None,
                                position=pos,
                                data={"kind": kind, "amount": dhp},
                            ))
                        elif dhp < 0.0 and not is_tower:
                            self.ring.append(EventV1(
                                tick=tick,
                                event_type="heal",
                                owner=item_owner,
                                entity_id=oid,
                                card_id=None,
                                position=pos,
                                data={"kind": kind, "amount": -dhp},
                            ))
                    old_sh = old.get("shield")
                    cur_sh = item.get("shield")
                    if old_sh is not None and cur_sh is not None:
                        dsh = float(old_sh) - float(cur_sh)
                        if dsh > 0.0:
                            self.ring.append(EventV1(
                                tick=tick,
                                event_type=("shield_break" if float(cur_sh) <= 0.0 else "shield_damage"),
                                owner=item_owner,
                                entity_id=oid,
                                card_id=None,
                                position=pos,
                                data={"kind": kind, "amount": dsh},
                            ))
            for oid, old in self._prev_objects.items():
                if oid not in curr_objects:
                    pos = (float(old.get("x", 0)), float(old.get("y", 0)))
                    kind = str(old.get("kind") or "unknown")
                    if _tower_kind(old) is not None:
                        ev_type = "tower_destroyed"
                    elif kind == "projectile":
                        ev_type = "projectile_expire"
                    elif kind in ("spell", "effect"):
                        ev_type = "area_expire"
                    else:
                        ev_type = "death"
                    cid = int(old.get("cardId", -1))
                    self.ring.append(EventV1(
                        tick=tick,
                        event_type=ev_type,
                        owner=(int(old["owner"]) if old.get("owner") is not None else None),
                        entity_id=oid,
                        card_id=(cid if cid > 0 else None),
                        position=pos,
                        data={"kind": kind},
                    ))

        self._prev_objects = curr_objects
        self._prev_tick = tick
        cutoff = tick - self.window_ticks
        return tuple(ev for ev in self.ring if ev.tick >= cutoff)


# ---------------------------------------------------------------- observe -> ObservationV1
KIND_TO_ENTITY = {
    "troop": "troop",
    "building": "building",
    "spell": "spell",
    "projectile": "projectile",
    "effect": "effect",
    "object": "unknown",
}


class _Tee:
    """Copie tout ce que le pont affiche dans <dossier de la serie>/bridge.log (pour le diagnostic)."""

    def __init__(self, stream, fp) -> None:
        self.stream, self.fp = stream, fp

    def write(self, data):
        try:
            self.fp.write(data)
        except Exception:
            pass
        return self.stream.write(data)

    def flush(self):
        try:
            self.fp.flush()
        except Exception:
            pass
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _tee_stdout(path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fp = path.open("a", encoding="utf-8", buffering=1)
        import sys as _sys
        if not isinstance(_sys.stdout, _Tee):
            _sys.stdout = _Tee(_sys.stdout, fp)
        # stderr too: crashes (tracebacks) and "STOP:" errors used to reach only the app window, so a crashed run
        # looked like a manual stop in bridge.log (e.g. the RoyaleFish crash of 17:44 left no trace there).
        if not isinstance(_sys.stderr, _Tee):
            _sys.stderr = _Tee(_sys.stderr, fp)
    except Exception:
        pass


def _is_nulls_probe(args) -> bool:
    """Null's Royale : sonde injectee (libcrprobe.so) ou lecteur externe (nulls_reader)."""
    p = str(getattr(args, "probe", "") or "")
    return "libcrprobe" in p or "nulls_reader" in p


def _infer_kind(item: dict) -> str:
    """Meme classement que cr_reader.c (kind_of) pour une sonde qui n'envoie pas `kind` (Null's Royale).
    Sans lui, toutes les troupes etaient vues comme "unknown" par l'IA (aucune menace, jeu passif)."""
    card_id = int(item.get("cardId", -1) or -1)
    x, y = int(item.get("x", 0) or 0), int(item.get("y", 0) or 0)
    has_hp = item.get("maxHp") is not None and item.get("hp") is not None
    native_id = int(item.get("nativeObjectId", 0) or 0)
    if 27000000 <= card_id < 28000000:
        return "building"
    if 28000000 <= card_id < 29000000 or 200000000 <= card_id < 210000000:
        return "spell"
    if 26000000 <= card_id < 27000000:
        return "troop"
    if has_hp:
        if card_id == -1 and x == 9000 and y in (3000, 29000):
            return "tower-king"
        if card_id == -1 and x in (3500, 14500) and y in (6500, 25500):
            return "tower-princess"
        return "troop"
    return "projectile" if 4000000 <= native_id < 5000000 else "effect"


TOWER_MIN_MAX_HP = 1000.0  # lowest real tower max HP is well above this; card-less spawned units are below


def _is_real_tower(item: dict) -> bool:
    """cr_reader classe tout personnage sans carte (cardId -1) avec des PV comme une tour. Les unites
    creees sans carte (cochons maudits de la Mother Witch, etc.) etaient donc prises pour des tours puis
    jetees (6 tours deja vues) : ni l'IA ni la vue ne les voyaient. Une vraie tour a un dataGlobalId 35xxxxxx ;
    sans dataGlobalId, on verifie la position."""
    gid = _native_data_global_id(item)
    if gid is not None and gid // 1000000 == 35:
        return True
    x, y = int(item.get("x", 0) or 0), int(item.get("y", 0) or 0)
    at_anchor = (abs(x - 9000) <= 600 and (y <= 4500 or y >= 27500)) or (
        (abs(x - 3500) <= 600 or abs(x - 14500) <= 600) and (5000 <= y <= 8000 or 24000 <= y <= 27000))
    if gid is None:
        return at_anchor
    # Null's 16.635: some opponents' towers carry a non-35xxxxxx dataGlobalId (seen: 1471932914 king,
    # 3191249505 princesses) and were relabelled "troop" -> the model saw NO enemy tower for a whole match.
    # A card-less, slot-less object with tower HP sitting on a tower anchor is a tower whatever its id;
    # card-less spawned units (cursed hogs...) are still rejected: they are not on an anchor with tower HP.
    return (
        at_anchor
        and int(item.get("cardId", 0) or 0) == -1
        and int(item.get("objectIndex", -1) if item.get("objectIndex") is not None else -1) == -1
        and float(item.get("maxHp") or 0) >= TOWER_MIN_MAX_HP
    )


def _fill_missing_kinds(raw: dict | None) -> None:
    for item in (raw or {}).get("objects") or ():
        if not isinstance(item, dict):
            continue
        if not item.get("kind"):
            item["kind"] = _infer_kind(item)
        if str(item.get("kind")).startswith("tower") and not _is_real_tower(item):
            item["kind"] = "troop"


def _tower_kind(item: dict) -> str | None:
    kind = item.get("kind")
    if kind == "tower-king":
        return "king"
    if kind == "tower-princess":
        return "princess_left" if int(item.get("x", 0)) < 9000 else "princess_right"
    # Fallback for Null's Royale live-observer probe (which omits "kind" on objects)
    if (int(item.get("cardId", 0)) == -1 and int(item.get("objectIndex", 0)) == -1 and item.get("maxHp")
            and _is_real_tower(item)):
        x = int(item.get("x", 0))
        y = int(item.get("y", 0))
        if abs(x - 9000) <= 600 and (y <= 4500 or y >= 27500):
            return "king"
        if (abs(x - 3500) <= 600 or abs(x - 14500) <= 600) and (5000 <= y <= 8000 or 24000 <= y <= 27000):
            return "princess_left" if x < 9000 else "princess_right"
    return None


def _native_data_global_id(item: dict) -> int | None:
    # La sonde emet `dataGlobalId` directement sur chaque objet (troupes, batiments,
    # projectiles et zones) ; on garde le repli sur les sous-blocs pour compatibilite.
    top = item.get("dataGlobalId")
    if top is not None and int(top) > 0:
        return int(top)
    for block in ("projectile", "zone"):
        payload = item.get(block)
        if isinstance(payload, dict):
            value = payload.get("projectileDataGlobalId") or payload.get("zoneDataGlobalId")
            if value:
                return int(value)
    return None


def _owner_of(raw: dict, owner: int) -> dict:
    for player in raw["players"]:
        if int(player["owner"]) == owner:
            return player
    raise BridgeError(f"side {owner} missing from observation")


def _battle_phase(elapsed_ms: int) -> str:
    if elapsed_ms >= GAMEPLAY_MS:
        return "tiebreak"
    if elapsed_ms >= 180_000:
        return "overtime"
    if elapsed_ms >= 120_000:
        return "double_elixir"
    return "normal"


LIVE_PRINCESS_TOWER_TROOP_ID = 159_000_000
LIVE_ROYAL_CHEF_TOWER_TROOP_ID = 159_000_004


def _live_tower_troop_id(configured_id: int, tower_kind: str) -> int | None:
    """Tower troop label per tower, exactly as training's BattleEnvV1._tower_troop_id: the Royal Chef sits on the
    King tower (side towers are Princess); every other troop is on the side towers and the King has none."""
    if configured_id == LIVE_ROYAL_CHEF_TOWER_TROOP_ID:
        return LIVE_ROYAL_CHEF_TOWER_TROOP_ID if tower_kind == "king" else LIVE_PRINCESS_TOWER_TROOP_ID
    return None if tower_kind == "king" else configured_id


DECK_EVO_SLOT_BIT = 0x80000      # nulls_reader card_packed_of: slot is an evolution slot (charged or not)
DECK_HERO_SLOT_BIT = 0x100000    # nulls_reader card_packed_of: hero slot


def _deck_slot_form(entry: dict) -> int:
    """Static form of a DECK slot (0 normal, 1 evolution slot, 2 hero), for the model's deck form availability.

    cardParameter & 0xF is the card's CURRENT form: 1 only while its evolution is charged, so at match start every
    evolution slot reads 0. The reader also sets DECK_EVO_SLOT_BIT on evolution slots whatever the charge.
    """
    raw = entry.get("cardParameter")
    if raw is None:
        return _hand_form_code(entry)
    packed = int(raw)
    if (packed & 0xF) == 2 or packed & DECK_HERO_SLOT_BIT:
        return 2
    if packed & DECK_EVO_SLOT_BIT:
        return 1
    return _hand_form_code(entry)


def _hand_form_code(entry: dict) -> int:
    raw_fc = entry.get("formCode")
    if raw_fc is None and entry.get("cardParameter") is not None:
        raw_fc = int(entry["cardParameter"]) & 0xF
    if raw_fc is not None:
        fc = int(raw_fc)
        if fc in (0, 1, 2):
            return fc
    return 0


def _elixir_bar_ms(elapsed_ms: int) -> int:
    """Duree d'une barre complete de 10 elixirs selon la phase (x1 / x2 / x3)."""
    if elapsed_ms >= 240_000:
        return 9_333
    if elapsed_ms >= 120_000:
        return 14_000
    return 28_000


_PLACEMENT_MASK_CACHE: dict[tuple, Any] = {}


_SEMANTIC_FALLBACKS: dict[int, int] = {
    26000103: 26000046,  # Boss Bandit -> Bandit
    26000108: 26000069,  # Barbarian King -> Skeleton King
}


def _remap_unknown_card(cid: int, bundle: Any, unknown_map: dict[int, int], used_ids: set[int]) -> int:
    """Consistently map any unknown/new card_id to an unused known card_id in bundle.card_specs."""
    if cid <= 0 or cid in bundle.card_specs:
        return cid
    if cid in unknown_map:
        return unknown_map[cid]
    pref = _SEMANTIC_FALLBACKS.get(cid)
    if pref is not None and pref in bundle.card_specs and pref not in used_ids:
        unknown_map[cid] = pref
        used_ids.add(pref)
        return pref
    if 28000000 <= cid < 29000000:
        lo, hi = 28000000, 29000000
    elif 27000000 <= cid < 28000000:
        lo, hi = 27000000, 28000000
    else:
        lo, hi = 26000000, 27000000
    rep = next((k for k in bundle.card_specs if lo <= k < hi and k not in used_ids), None)
    if rep is None:
        rep = next((k for k in bundle.card_specs if k not in used_ids), 26000000)
    unknown_map[cid] = rep
    used_ids.add(rep)
    return rep


def _sanitize_raw_cards(raw: Any, bundle: Any, unknown_map: dict[int, int]) -> None:
    """Remap unknown cardIds (26xxxxxx-28xxxxxx) anywhere in raw/rich_snapshot consistently in place."""
    if not isinstance(raw, (dict, list)):
        return
    used: set[int] = set()
    if isinstance(raw, dict):
        for pl in raw.get("players") or ():
            if not isinstance(pl, dict):
                continue
            for lst_key in ("deck", "hand", "cycle"):
                for entry in pl.get(lst_key) or ():
                    if isinstance(entry, dict):
                        c = int(entry.get("cardId") or 0)
                        if c in bundle.card_specs:
                            used.add(c)
            nxt = pl.get("next") or {}
            if isinstance(nxt, dict):
                c = int(nxt.get("cardId") or 0)
                if c in bundle.card_specs:
                    used.add(c)

    _CARD_KEYS = ("cardId", "card_id", "sourceCardId", "source_card_id")

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for k in _CARD_KEYS:
                if k in node and node[k] is not None:
                    try:
                        c = int(node[k])
                    except Exception:
                        c = 0
                    if 26000000 <= c < 29000000 and c not in bundle.card_specs:
                        node[k] = _remap_unknown_card(c, bundle, unknown_map, used)
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    _walk(item)

    _walk(raw)


def _tile_is_legal(observation, hand_slot: int, col: int, row: int) -> bool:
    """True when the placement mask sent to the model allows this tile for this hand slot.
    No mask available (older contract, spell without mask...) -> True: never block on missing data."""
    try:
        masks = observation.action_mask.placement_masks
        m = masks.get(str(int(hand_slot))) if masks is not None else None
        rows = m.get("row_major") if m is not None else None
        if rows is None:
            return True
        if not (0 <= row < len(rows) and 0 <= col < len(rows[row])):
            return False
        return bool(rows[row][col])
    except Exception:
        return True


def build_observation(
    raw: dict,
    owner: int,
    bundle,
    ruleset_id: str,
    episode_id: str = "sonde-live",
    *,
    pending_tracker: PendingActionTracker | None = None,
    event_tracker: EventTracker | None = None,
    opponent_tracker: OpponentDeckTracker | None = None,
    rich_snapshot: Any = None,
    effect_catalog: Any = None,
    ability_specs: dict | None = None,
    revealed_tracker: RevealedCardTracker | None = None,
):
    """Traduit l'observation de la sonde en ObservationV1 (tier FAIR), avec telemetrie
    riche (observe-atomic) identique a BattleEnvV1 sur Null's Royale quand disponible."""
    from native_runner.arena import card_placement_mask
    from native_runner.battle_env import BattleEnvV1
    from native_runner.contracts import (
        COMPETITIVE_TOWER_TROOP_IDS,
        ENTITY_RUNTIME_SEMANTIC_FIELDS,
        ActionMaskV1,
        EntityStateV1,
        ObservationTier,
        ObservationV1,
        OpponentBeliefV1,
        PlayerStateV1,
        SemanticEvidenceLevel,
        SemanticProvenanceV1,
        TerminalV1,
        TimeStateV1,
        TowerStateV1,
    )
    from native_runner.match_factory import PRINCESS_TOWER_TROOP_ID

    me = _owner_of(raw, owner)
    tick = int(raw["tick"])
    crowns_raw = raw.get("crownsRaw") or [0, 0]

    if pending_tracker is not None:
        pending_tracker.reconcile(raw)
    events = event_tracker.update(raw) if event_tracker is not None else ()
    opp_deck = opponent_tracker.update(raw) if opponent_tracker is not None else ()
    if revealed_tracker is not None:
        revealed_tracker.update(raw)

    raw_elixir = float(me.get("elixir") or 0.0)
    reserved_elixir = pending_tracker.reserved_elixir if pending_tracker is not None else 0.0
    effective_elixir = max(0.0, raw_elixir - reserved_elixir)
    decision_ready = pending_tracker.decision_ready if pending_tracker is not None else True

    # Contexte riche (cibles, etats d'attaque, effets, visibilite, boucliers, evolutions, capacites)
    rich_by_oid: dict[int, Any] = {}
    canonical_ids: dict[Any, int] = {}
    visible_keys: frozenset = frozenset()
    project_runtime_fn = None
    project_player_runtime_fn = None
    if rich_snapshot is not None:
        try:
            from native_runner.rich_telemetry_adapter import (
                load_default_effect_catalog,
                project_player_runtime as _project_player_runtime,
                project_runtime as _project_runtime,
            )
            if effect_catalog is None:
                effect_catalog = load_default_effect_catalog()
            for r_obj in rich_snapshot.objects_by_key.values():
                oid = int(r_obj.native_object_id)
                rich_by_oid[oid] = r_obj
                canonical_ids[r_obj.entity_key] = oid
            visible_keys = frozenset(canonical_ids)
            project_runtime_fn = _project_runtime
            project_player_runtime_fn = _tolerant_player_runtime(_project_player_runtime)
        except Exception:
            rich_snapshot = None

    tower_troop: dict[int, int] = {}
    active_princess_by_owner: dict[int, int] = {0: 0, 1: 0}
    for item in raw.get("objects") or ():
        seen = int(item.get("cardId", 0))
        if seen in COMPETITIVE_TOWER_TROOP_IDS:
            tower_troop.setdefault(int(item.get("owner", 0)), seen)
        tk = _tower_kind(item)
        if tk in ("princess_left", "princess_right") and float(item.get("hp") or 0) > 0:
            t_own = int(item.get("owner", 0))
            active_princess_by_owner[t_own] = active_princess_by_owner.get(t_own, 0) + 1

    towers: list = []
    seen_tower_slots: set[tuple[int, str]] = set()
    entities: list = []
    for item in raw.get("objects") or ():
        # Coordonnees natives monde (0..18000 x 0..32000), identiques a BattleEnvV1 (PAS / 1000).
        x, y = float(item.get("x", 0)), float(item.get("y", 0))
        entity_id = int(item.get("nativeObjectId", 0))
        rich_item = rich_by_oid.get(entity_id)
        tower_kind = _tower_kind(item)
        if tower_kind is not None:
            hp = item.get("hp")
            max_hp = item.get("maxHp")
            if hp is None or not max_hp:
                continue
            t_owner = int(item.get("owner", 0))
            t_slot = (t_owner, tower_kind)
            if t_slot in seen_tower_slots or len(towers) >= 6:
                continue
            seen_tower_slots.add(t_slot)
            t_runtime_kwargs: dict[str, Any] = {}
            if rich_item is not None and project_runtime_fn is not None:
                try:
                    rt = project_runtime_fn(
                        rich_item,
                        canonical_ids=canonical_ids,
                        rich_objects=rich_snapshot.objects_by_key,
                        visible_keys=visible_keys,
                        observed_tick=tick,
                        effect_catalog=effect_catalog,
                        phase_runtime=rich_snapshot.phase_runtime,
                        phase_events=(),
                        card_spec=None,
                        evolution_active=False,
                    )
                    t_runtime_kwargs = {
                        "visible_target": rt.target_entity,
                        "shield_state": rt.shield_state,
                        "effect_states": rt.effect_states,
                        "attack_state": rt.attack_state,
                        "visibility_state": rt.visibility_state,
                        "runtime_provenance": rt.tower_provenance(tick),
                    }
                except Exception:
                    t_runtime_kwargs = {}
            king_activated = (
                tower_kind == "king"
                and (
                    float(hp) < float(max_hp)
                    or active_princess_by_owner.get(t_owner, 0) < 2
                    or t_runtime_kwargs.get("visible_target") is not None
                )
            )
            towers.append(TowerStateV1(
                entity_id=entity_id, owner=t_owner, tower_kind=tower_kind,
                position=(x, y), hitpoints=float(hp), max_hitpoints=float(max_hp),
                active=float(hp) > 0,  # V4 parity: BattleEnvV1 tower_active = hp > 0
                shield=float(item.get("shield") or 0.0),
                status=(("activated",) if king_activated else ()),
                tower_troop_id=_live_tower_troop_id(tower_troop.get(t_owner, PRINCESS_TOWER_TROOP_ID), tower_kind),
                **t_runtime_kwargs,
            ))
            continue
        entity_kind = KIND_TO_ENTITY.get(str(item.get("kind")), "unknown")
        card_id = int(item.get("cardId", -1))
        vel = event_tracker.velocities.get(entity_id) if event_tracker is not None else None
        age_ms = (
            max(0, tick - event_tracker.birth_tick(entity_id, tick)) * TICK_MS
            if event_tracker is not None else 0
        )
        e_runtime_kwargs: dict[str, Any] = {}
        data_gid = _native_data_global_id(item)
        if rich_item is not None and project_runtime_fn is not None:
            if rich_item.data_global_id and int(rich_item.data_global_id) > 0:
                data_gid = int(rich_item.data_global_id)
            try:
                rt = project_runtime_fn(
                    rich_item,
                    canonical_ids=canonical_ids,
                    rich_objects=rich_snapshot.objects_by_key,
                    visible_keys=visible_keys,
                    observed_tick=tick,
                    effect_catalog=effect_catalog,
                    phase_runtime=rich_snapshot.phase_runtime,
                    phase_events=(),
                    card_spec=bundle.card_specs.get(card_id),
                    evolution_active=False,
                )
                e_runtime_kwargs = {
                    "visible_target": rt.target_entity,
                    "shield_state": rt.shield_state,
                    "effect_states": rt.effect_states,
                    "attack_state": rt.attack_state,
                    "movement_runtime": (rt.movement_runtime.to_mapping() if rt.movement_runtime is not None else None),
                    "deployment_runtime": (rt.deployment_runtime.to_mapping() if rt.deployment_runtime is not None else None),
                    "projectile_state": rt.projectile_state,
                    "visibility_state": rt.visibility_state,
                    "resource_states": rt.resource_states,
                    "periodic_attack_modifier": rt.periodic_attack_modifier,
                    "capture_runtime": rt.capture_runtime,
                    "threshold_relocation_runtime": rt.threshold_relocation_runtime,
                    "runtime_provenance": rt.entity_provenance(tick),
                }
            except Exception:
                e_runtime_kwargs = {}
        if e_runtime_kwargs.get("deployment_runtime") is None and (
            item.get("deploying") is not None or item.get("deployRemainingMs") is not None
        ):
            raw_rem = item.get("deployRemainingMs")
            raw_cfg = item.get("deployTimeMs")
            rem_ms = max(0, int(raw_rem)) if raw_rem is not None else None
            cfg_ms = max(0, int(raw_cfg)) if raw_cfg is not None else None
            is_deploying = bool(item.get("deploying")) or (rem_ms is not None and rem_ms > 0)
            e_runtime_kwargs["deployment_runtime"] = {
                "version": "deployment-runtime.v1",
                "phase": ("deploying" if is_deploying else "active"),
                "remaining_native_ms": rem_ms,
                "remaining_wall_ms": rem_ms,
                "configured_deploy_time_ms": cfg_ms,
                "observed_step_native_ms": TICK_MS,
                "observed_tick": tick,
                "complete": True,
            }
            existing_prov = e_runtime_kwargs.get("runtime_provenance")
            if isinstance(existing_prov, SemanticProvenanceV1):
                ev_map = dict(existing_prov.field_evidence)
                src_map = dict(existing_prov.source_fields)
            else:
                ev_map = {name: SemanticEvidenceLevel.UNKNOWN for name in ENTITY_RUNTIME_SEMANTIC_FIELDS}
                src_map = {}
            ev_map["deployment_runtime"] = SemanticEvidenceLevel.NATIVE_AUTHORITATIVE
            src_map["deployment_runtime"] = ("objects[].deployRemainingMs",)
            e_runtime_kwargs["runtime_provenance"] = SemanticProvenanceV1(
                field_evidence=ev_map,
                source_fields=src_map,
                observed_tick=tick,
            )
        entities.append(EntityStateV1(
            entity_id=entity_id,
            owner=item.get("owner"),
            card_id=card_id if card_id > 0 else None,
            entity_kind=entity_kind,
            position=(x, y),
            velocity=vel,
            hitpoints=(max(0.0, float(item["hp"])) if item.get("hp") is not None else None),
            max_hitpoints=(float(item["maxHp"]) if item.get("maxHp") and item["maxHp"] > 0 else None),
            shield=(max(0.0, float(item["shield"])) if item.get("shield") is not None else None),
            age_ms=age_ms,
            native_data_global_id=data_gid,
            **e_runtime_kwargs,
        ))

    if event_tracker is not None:
        events = event_tracker.update_rich(tick, towers, entities)

    players = []
    local_slots: list[bool] = [False] * 4
    local_masks: dict = {}
    local_ability_sources: list[int] = []
    for seat in (0, 1):
        try:
            data = _owner_of(raw, seat)
        except BridgeError:
            continue
        hand_ids, hand_costs, slots_ok, masks = [], [], [], {}
        hand_runtime: dict[str, dict] = {}
        deck_ids = tuple(int(c["cardId"]) for c in data.get("deck") or ())
        for entry in sorted(data.get("hand") or (), key=lambda h: int(h["handIndex"])):
            h_idx = int(entry["handIndex"])
            h_cid = int(entry["cardId"])
            h_cost = int(entry.get("cost") or 0)
            h_form = _hand_form_code(entry)
            hand_ids.append(h_cid)
            hand_costs.append(h_cost)
            hand_runtime[str(h_idx)] = {"form_code": h_form}
            spec = bundle.card_specs.get(h_cid)
            slot_blocked = pending_tracker is not None and pending_tracker.is_slot_blocked(h_idx)
            ok = (spec is not None and h_cost <= effective_elixir and not slot_blocked)
            if spec is not None:
                try:
                    enemy_towers = [t for t in towers if t.owner != seat]
                    if enemy_towers:
                        alive_enemy_lanes = {
                            "left" if t.tower_kind == "princess_left" else "right"
                            for t in enemy_towers
                            if t.tower_kind != "king" and t.hitpoints > 0
                        }
                        destroyed_enemy_lanes = tuple(sorted({"left", "right"} - alive_enemy_lanes))
                    else:
                        destroyed_enemy_lanes = ()
                    tower_sig = tuple(sorted((t.owner, t.tower_kind, int(t.hitpoints > 0)) for t in towers))
                    cache_key = (h_cid, seat, ruleset_id, destroyed_enemy_lanes, tower_sig)
                    mask = _PLACEMENT_MASK_CACHE.get(cache_key)
                    if mask is None:
                        mask = card_placement_mask(
                            spec, seat, ruleset_id=ruleset_id,
                            destroyed_enemy_princess_lanes=destroyed_enemy_lanes,
                            active_tower_footprints=BattleEnvV1._active_tower_footprints(towers),
                        )
                        if len(_PLACEMENT_MASK_CACHE) >= 256:
                            _PLACEMENT_MASK_CACHE.clear()
                        _PLACEMENT_MASK_CACHE[cache_key] = mask
                    rows = mask.rows
                    if pending_tracker is not None and pending_tracker.blocked_cells:
                        rows = tuple(
                            tuple(
                                bool(cell) and not pending_tracker.is_cell_blocked(c_idx, r_idx)
                                for c_idx, cell in enumerate(row_vals)
                            )
                            for r_idx, row_vals in enumerate(rows)
                        )
                    masks[str(h_idx)] = {
                        "card_id": h_cid, "shape": (32, 18), "row_major": rows,
                        "placement_rule": mask.rule.value, "accuracy": mask.accuracy.value,
                        "mask_id": mask.mask_id, "algorithm": mask.algorithm,
                        "collision_radius_units": mask.collision_radius_units,
                        "footprint_width_tiles": mask.footprint_width_tiles,
                        "footprint_height_tiles": mask.footprint_height_tiles,
                        "model_subcell_offset": mask.model_subcell_offset, "form": mask.form,
                        "reasons": mask.reasons, "visible_card_id": h_cid,
                        "effective_card_id": h_cid, "native_effective_card_id": h_cid,
                        "effective_cost": h_cost, "form_code": h_form, "native_form_code": h_form,
                    }
                    ok = ok and any(any(row) for row in rows)
                except Exception as error:
                    if MASK_DEBUG:
                        print(f"mask refused card {h_cid}: {type(error).__name__} {error}", flush=True)
                    ok = False
            slots_ok.append(bool(ok))
        while len(slots_ok) < 4:
            slots_ok.append(False)
        local = seat == owner and bool(data.get("hand"))
        p_runtime_kwargs: dict[str, Any] = {}
        if local and rich_snapshot is not None and project_player_runtime_fn is not None:
            rich_player = rich_snapshot.players.get(seat)
            if rich_player is not None:
                try:
                    prt = project_player_runtime_fn(
                        rich_player,
                        ordinary_deck=deck_ids,
                        card_specs=bundle.card_specs,
                        ability_specs=(ability_specs or {}),
                        canonical_ids=canonical_ids,
                        rich_objects=rich_snapshot.objects_by_key,
                        visible_keys=visible_keys,
                        observed_tick=tick,
                    )
                    p_runtime_kwargs = {
                        "ability_runtime_states": prt.ability_runtime_states,
                        "evolution_runtime_states": prt.evolution_runtime_states,
                        "runtime_provenance": prt.provenance(tick),
                    }
                except Exception:
                    p_runtime_kwargs = {}
        elapsed_now_ms = tick * TICK_MS
        bar_ms = _elixir_bar_ms(elapsed_now_ms)
        if local and raw_elixir < 10.0:
            next_int = min(10.0, float(int(raw_elixir) + 1))
            t_next_ms = int(round((next_int - raw_elixir) * (bar_ms / 10.0)))
            t_full_ms = int(round((10.0 - raw_elixir) * (bar_ms / 10.0)))
        else:
            t_next_ms = None
            t_full_ms = 0
        players.append(PlayerStateV1(
            owner=seat,
            crowns=min(3, int((crowns_raw[seat] if seat < len(crowns_raw) else 0) or 0)),
            tower_ids=tuple(t.entity_id for t in towers if t.owner == seat),
            elixir_exact=(raw_elixir if local else None),
            elixir_visible=float(data.get("elixir") or 0.0),
            hand=(tuple(hand_ids) if local else ()),
            next_card=(int(data["nextCard"]["cardId"]) if local and data.get("nextCard") else None),
            deck=(deck_ids if local else ()),
            cycle=(tuple(int(c["cardId"]) for c in data.get("cycle") or ()) if local else ()),
            revealed_cards=(revealed_tracker.cards(seat) if revealed_tracker is not None else ()),
            private_state_visible=local,
            metadata={
                "hand_slot_count": len(hand_ids), "hand_costs": tuple(hand_costs),
                "hand_slot_by_card": {str(card): slot for card, slot in
                                       zip(hand_ids, (int(e["handIndex"]) for e in data.get("hand") or ()))},
                "hand_runtime_by_slot": hand_runtime,
                "native_hand_capacity": 4,
                "near_elixir_overflow": (raw_elixir >= 9.0 if local else False),
                "time_to_next_elixir_ms": (t_next_ms if local else None),
                "time_to_full_elixir_ms": (t_full_ms if local else None),
            },
            **p_runtime_kwargs,
        ))
        if local:
            local_slots, local_masks = slots_ok, masks
            for ab in p_runtime_kwargs.get("ability_runtime_states") or ():
                if (
                    getattr(ab, "available", False)
                    and getattr(ab, "source_entity", None) is not None
                    and float(getattr(ab, "elixir_cost", 0) or 0) <= effective_elixir
                    and not (pending_tracker is not None
                             and pending_tracker.is_ability_blocked(int(ab.source_entity)))
                ):
                    local_ability_sources.append(int(ab.source_entity))

    ended = bool(raw.get("ended"))
    winner = raw.get("winner")
    result = (0.0, 0.0)
    if ended:
        if winner == 0:
            result = (1.0, -1.0)
        elif winner == 1:
            result = (-1.0, 1.0)

    elapsed = tick * TICK_MS
    pending_tuple = pending_tracker.to_contracts() if pending_tracker is not None else ()
    ability_sources_tuple = tuple(sorted(set(local_ability_sources)))
    mask = ActionMaskV1(
        kinds={
            "wait": True,
            "play_card": any(local_slots),
            "activate_ability": bool(ability_sources_tuple),
        },
        hand_slots=tuple(local_slots),
        placement_masks=local_masks,
        ability_sources=ability_sources_tuple,
        reasons={
            "decision_ready": decision_ready,
            "raw_elixir": raw_elixir,
            "reserved_elixir": reserved_elixir,
            "effective_elixir": effective_elixir,
            "pending_action_count": len(pending_tuple),
        },
    )
    opponent_belief = None
    if opponent_tracker is not None and opponent_tracker.observed:
        opponent_belief = OpponentBeliefV1(
            opponent_owner=1 - owner,
            deck_probabilities={str(cid): 1.0 for cid in opponent_tracker.observed},
            updated_tick=tick,
        )
    return ObservationV1(
        tier=ObservationTier.FAIR,
        tick=tick,
        owner=owner,
        time=TimeStateV1(elapsed_ms=elapsed, remaining_ms=max(0, GAMEPLAY_MS - elapsed),
                          server_time_ms=elapsed, tick_ms=TICK_MS,
                          elixir_multiplier=_elixir_multiplier(elapsed)),
        phase=_battle_phase(elapsed),
        players=tuple(players),
        towers=tuple(towers),
        entities=tuple(entities),
        events=events,
        opponent_belief=opponent_belief,
        action_mask=mask,
        pending_actions=pending_tuple,
        terminal=TerminalV1(ended=ended, winner=(winner if isinstance(winner, int) else None),
                            result_by_owner=result, reason=("match_ended" if ended else None),
                            terminal_tick=(tick if ended else None)),
        ruleset_id=ruleset_id,
        episode_id=episode_id,
        metadata={"map_id": "standard-1v1", "source": "supercell-160635013-x86_64"},
    )


# ---------------------------------------------------------------- confirmation de pose
def execute_async_play(
    *,
    touch: Touch,
    pending_tracker: PendingActionTracker,
    raw_before: dict,
    owner: int,
    hand_slot: int,
    col: int,
    row: int,
    pending_timeout_s: float = 2.2,
    offset: tuple[float, float] | None = None,
    execute_tick: int | None = None,
) -> dict:
    """Envoie un glisser-deposer (`input swipe`) et enregistre la pose en attente
    dans `pending_tracker` SANS bloquer la boucle de decision (0 ms d'attente).
    La confirmation est reconciliee automatiquement aux ticks suivants."""
    me_before = _owner_of(raw_before, owner)
    pre_elixir = float(me_before.get("elixir") or 0.0)
    card_id = -1
    cost = 0.0
    for h in me_before.get("hand") or ():
        if int(h.get("handIndex", -1)) == hand_slot:
            card_id = int(h.get("cardId", -1))
            cost = float(h.get("cost") or 0.0)
            break
    pre_ids = frozenset(
        int(o.get("nativeObjectId", 0))
        for o in raw_before.get("objects") or ()
        if int(o.get("owner", -1)) == owner and int(o.get("nativeObjectId", 0)) > 0
    )

    # Double-tap (sans decalage de doigt du drag&drop Clash Royale) pour une precision exacte a la case.
    touch_record = touch.play(owner, hand_slot, col, row, use_swipe=False, **({'offset': offset} if offset else {}))
    if touch.dry_run:
        touch_record["confirmed"] = None
        touch_record["retried"] = False
        return touch_record

    pending_tracker.register(
        owner=owner, hand_slot=hand_slot, card_id=card_id, cost=cost,
        col=col, row=row, tick=int(execute_tick if execute_tick is not None else (raw_before.get("tick") or 0)),
        pre_elixir=pre_elixir, pre_object_ids=pre_ids,
        timeout_s=pending_timeout_s, offset=offset,
    )
    touch_record["confirmed"] = "pending"
    touch_record["retried"] = False
    return touch_record


def execute_and_confirm_play(
    *,
    probe: Probe,
    touch: Touch,
    pending_tracker: PendingActionTracker,
    raw_before: dict,
    owner: int,
    hand_slot: int,
    col: int,
    row: int,
    confirm_window_ms: int = 1600,
    poll_step_ms: int = 50,
    offset: tuple[float, float] | None = None,
    execute_tick: int | None = None,
) -> tuple[dict, dict | None]:
    """Envoie le double-tap, verifie en <= 1600 ms via la sonde (delai serveur 1 s + RTT
    + ADB ~1350 ms : baisse d'elixir, changement de main ou nouvelle entite alliee),
    reessaie UNE fois en swipe si non confirme, puis bloque l'emplacement 1 s."""
    me_before = _owner_of(raw_before, owner)
    pre_elixir = float(me_before.get("elixir") or 0.0)
    card_id = -1
    cost = 0.0
    for h in me_before.get("hand") or ():
        if int(h.get("handIndex", -1)) == hand_slot:
            card_id = int(h.get("cardId", -1))
            cost = float(h.get("cost") or 0.0)
            break
    pre_ids = frozenset(
        int(o.get("nativeObjectId", 0))
        for o in raw_before.get("objects") or ()
        if int(o.get("owner", -1)) == owner and int(o.get("nativeObjectId", 0)) > 0
    )

    touch_record = touch.play(owner, hand_slot, col, row, **({'offset': offset} if offset else {}))
    if touch.dry_run:
        touch_record["confirmed"] = None
        touch_record["retried"] = False
        return touch_record, None

    entry = pending_tracker.register(
        owner=owner, hand_slot=hand_slot, card_id=card_id, cost=cost,
        col=col, row=row, tick=int(execute_tick if execute_tick is not None else (raw_before.get("tick") or 0)),
        pre_elixir=pre_elixir, pre_object_ids=pre_ids, offset=offset,
    )

    def _poll_confirm() -> tuple[bool, dict | None]:
        deadline = time.monotonic() + (confirm_window_ms / 1000.0)
        latest: dict | None = None
        while True:
            time.sleep(poll_step_ms / 1000.0)
            try:
                latest = probe.observe()
            except BridgeError:
                latest = None
            if latest is not None and pending_tracker.is_confirmed(entry, latest):
                pending_tracker.reconcile(latest)
                return True, latest
            if time.monotonic() >= deadline:
                return False, latest

    ok, latest_raw = _poll_confirm()
    retried = False
    if not ok:
        retried = True
        # Sur retry, un swipe evite de deselectionner une carte restee selectionnee au premier tap.
        touch.play(owner, hand_slot, col, row, use_swipe=True, **({'offset': offset} if offset else {}))
        ok, latest_raw = _poll_confirm()
    if not ok:
        pending_tracker.mark_failed(hand_slot, col, row)
        pending_tracker.pending = [p for p in pending_tracker.pending if p is not entry]

    touch_record["confirmed"] = ok
    touch_record["retried"] = retried
    return touch_record, latest_raw


# ---------------------------------------------------------------- automatisation UI
class MatchAutomator:
    """Enchaine ecran de resultat -> recompenses -> combat suivant avec garde gemmes."""

    def __init__(
        self,
        touch: Touch,
        geometry: Geometry,
        *,
        max_gem_restarts: int = 0,
        probe: Probe | None = None,
        loss_limit: int = 3,
    ) -> None:
        self.touch = touch
        self.geometry = geometry
        self.max_gem_restarts = max(0, int(max_gem_restarts))
        # 0 = ne jamais s'arreter sur une serie de defaites (option "Stop apres 3 defaites" de l'app).
        self.loss_limit = max(0, int(loss_limit))
        self.probe = probe
        self.gem_restarts_used = 0
        self.consecutive_losses = 0
        # Battle taps that did not lead to a match (reset as soon as a battle is detected).
        self.failed_battle_taps = 0
        self.still_searching = False      # the last recover_and_battle ended on "Searching for opponent"

    # After this many fruitless Battle taps, tap the bottom Trophy Road OK before tapping Battle again.
    TROPHY_OK_AFTER_FAILED_TAPS = 2

    def _trophy_ok_point(self) -> tuple[int, int]:
        """Blue OK at the very bottom centre of the Trophy Road screen (forced open after a milestone)."""
        return self.geometry.ui.get(
            "trophy_road_ok",
            (int(round(self.geometry.width * 0.50)), int(round(self.geometry.height * 0.972))),
        )

    def _tap_trophy_ok(self, reason: str) -> None:
        x, y = self._trophy_ok_point()
        print(f"[AUTO-UI] Trophy Road OK ({reason}): tapping at ({x}, {y})", flush=True)
        self.touch.raw_tap(x, y)
        time.sleep(2.0)

    def _tap_battle(self, x: int, y: int) -> None:
        self.touch.raw_tap(x, y)
        self.failed_battle_taps += 1

    def _battle_seen(self) -> bool:
        if self._in_battle():
            self.failed_battle_taps = 0
            return True
        return False

    def _in_battle(self) -> bool:
        """Vrai seulement pour un NOUVEAU combat en cours : joueurs presents, pas termine, et horloge qui avance
        (l'ecran de resultat de la partie precedente garde encore les joueurs, il ne doit pas compter)."""
        if self.probe is None:
            return False
        try:
            raw = self.probe.observe()
            if raw.get("ended") or not raw.get("players"):
                return False
            t0 = int(raw.get("tick") or 0)
            time.sleep(0.6)
            raw2 = self.probe.observe()
            return (not raw2.get("ended")) and bool(raw2.get("players")) and int(raw2.get("tick") or 0) > t0
        except Exception:
            return False

    def wait_new_battle(self, timeout_s: float) -> bool:
        if self.probe is None:
            return True
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._battle_seen():
                return True
            time.sleep(1.0)
        return False

    # ---- reconnaissance des boutons par la couleur (capture d'ecran ADB, lecture seule)
    def _screen(self):
        """Capture brute RGBA de l'ecran : (largeur, hauteur, octets) ou None."""
        try:
            r = subprocess.run([self.touch.adb, "-s", self.touch.serial, "exec-out", "screencap"],
                               capture_output=True, timeout=8,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            data = r.stdout
            if len(data) < 16:
                return None
            w = int.from_bytes(data[0:4], "little"); h = int.from_bytes(data[4:8], "little")
            for hdr in (16, 12):
                if len(data) - hdr >= w * h * 4:
                    return w, h, memoryview(data)[hdr:hdr + w * h * 4]
        except Exception:
            pass
        return None

    @staticmethod
    def _fraction(shot, box, test) -> float:
        """Part des pixels de la zone box=(x0,y0,x1,y1) en fractions d'ecran qui passent test(r,g,b)."""
        w, h, px = shot
        x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
        hit = tot = 0
        for y in range(y0, y1, 6):
            row = y * w * 4
            for x in range(x0, x1, 6):
                i = row + x * 4
                tot += 1
                hit += bool(test(px[i], px[i + 1], px[i + 2]))
        return hit / max(1, tot)

    # bouton OK bleu centre (fin de combat classique / defi / Null's Royale, sans Rejouer)
    OK_BOX = (0.40, 0.785, 0.60, 0.815)
    # gros bouton jaune Combat (ecran du mode de jeu / defi / accueil)
    COMBAT_BOX = (0.38, 0.79, 0.62, 0.835)
    # ecran de fin avec deux boutons : Rejouer jaune a gauche, OK bleu a droite (combat amical, Voie des trophees)
    REPLAY_BOX = (0.25, 0.815, 0.44, 0.845)
    RIGHT_OK_BOX = (0.56, 0.815, 0.75, 0.845)
    # Trophy Road (forced open after a milestone): blue OK at the very bottom centre, ~(0.50, 0.972)
    TROPHY_OK_BOX = (0.42, 0.960, 0.58, 0.985)
    # "Searching for opponent": red Cancel exactly where Battle was (~0.51, 0.80). Never tap or press Back here.
    CANCEL_BOX = (0.38, 0.770, 0.64, 0.830)
    # Lobby tab bar along the bottom edge (grey-blue ~(63,74,93)); dark when a popup dims the screen.
    TABS_BOX = (0.02, 0.988, 0.98, 0.998)
    BATTLE_TAB = (0.50, 0.962)

    def _screen_kind(self) -> str:
        shot = self._screen()
        if shot is None:
            return "?"
        is_blue = lambda r, g, b: b > 200 and r < 140 and 120 < g < 215  # noqa: E731
        blue = self._fraction(shot, self.OK_BOX, is_blue)
        yellow = self._fraction(shot, self.COMBAT_BOX, lambda r, g, b: r > 225 and 150 < g < 215 and b < 70)
        replay = self._fraction(shot, self.REPLAY_BOX, lambda r, g, b: r > 225 and 150 < g < 215 and b < 70)
        right_ok = self._fraction(shot, self.RIGHT_OK_BOX, is_blue)
        trophy_ok = self._fraction(shot, self.TROPHY_OK_BOX, is_blue)
        red = self._fraction(shot, self.CANCEL_BOX, lambda r, g, b: r > 200 and g < 120 and b < 120)
        if red >= 0.5:
            return "searching"
        if replay >= 0.2 and right_ok >= 0.5:
            return "result"
        if yellow >= 0.35:
            return "combat"            # the lobby's Battle button always wins over the bottom OK
        tabs = self._fraction(shot, self.TABS_BOX,
                              lambda r, g, b: 45 <= r <= 95 and 58 <= g <= 120 and 78 <= b <= 150 and b > r)
        if trophy_ok >= 0.35:
            return "trophy_ok"
        if blue >= 0.35:
            return "ok"
        if tabs >= 0.5:
            return "tabs"              # another lobby tab (Decks, Shop, Clan...): go to the Battle tab
        return "?"

    def _ok_then_combat(self, timeout_s: float = 30.0, play_again: tuple[int, int] | None = None) -> bool:
        """Sans bouton Rejouer : toucher OK, puis Combat sur l'ecran suivant. Ne touche rien d'autre,
        pour ne jamais annuler une recherche d'adversaire deja lancee."""
        w, h = self.geometry.width, self.geometry.height
        okx, oky = self.geometry.ui.get("result_ok_center", (w // 2, int(round(h * 0.80))))
        cx, cy = self.geometry.ui.get("home_combat", (w // 2, int(round(h * 0.811))))
        deadline = time.monotonic() + timeout_s
        last_play_again = time.monotonic() - 4.0     # start_next_match already waited 4 s after its tap
        retaps = 0
        while time.monotonic() < deadline:
            if self._battle_seen():
                return True
            kind = self._screen_kind()
            if kind == "ok":
                print(f"[AUTO-UI] OK button detected: tapping at ({okx}, {oky})", flush=True)
                self.touch.raw_tap(okx, oky)
                time.sleep(3.0)
            elif kind == "trophy_ok":
                self._tap_trophy_ok("Trophy Road screen detected")
            elif kind == "searching":
                print("[AUTO-UI] Searching for an opponent...", flush=True)
                return True       # Play Again already started a search: wait_new_battle takes over
            elif kind == "result":
                # A search started by Play Again shows the red Cancel screen ("searching"). The end screen still
                # up 6 s after the tap means the tap was lost (Dec 16: 2 of 3 lost, ~35 s wasted each): retap.
                if play_again is not None and retaps < 2 and time.monotonic() - last_play_again >= 6.0:
                    retaps += 1
                    print(f"[AUTO-UI] End screen still up: tapping Play Again again ({retaps}/2) "
                          f"at ({play_again[0]}, {play_again[1]})", flush=True)
                    self.touch.raw_tap(*play_again)
                    last_play_again = time.monotonic()
                time.sleep(1.5)
            elif kind == "combat":
                print(f"[AUTO-UI] Battle button detected: tapping at ({cx}, {cy})", flush=True)
                self._tap_battle(cx, cy)
                return True   # recherche d'adversaire lancee : wait_new_battle prend le relais
            else:
                time.sleep(1.5)
        return False

    def _back(self) -> None:
        """Android Back: closes a popup (Battle Log, profile, offer...) covering the lobby."""
        try:
            self.touch._adb_shell("input", "keyevent", "4")
        except Exception:
            pass

    def _focused_package(self) -> str | None:
        try:
            r = subprocess.run([self.touch.adb, "-s", self.touch.serial, "shell", "dumpsys", "window"],
                               capture_output=True, text=True, timeout=8,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for line in r.stdout.splitlines():
                if "mCurrentFocus" in line and "/" in line:
                    return line.split("/")[0].split()[-1]
        except Exception:
            pass
        return None

    def _ensure_game_foreground(self) -> None:
        """Remember the game package the first time it has focus; relaunch it if it is gone later."""
        pkg = self._focused_package()
        if pkg is None:
            return
        if getattr(self, "game_pkg", None) is None:
            if "royale" in pkg.lower() or "supercell" in pkg.lower():
                self.game_pkg = pkg
            return
        if pkg != self.game_pkg:
            print(f"[AUTO-UI] Game not in front ({pkg}): reopening {self.game_pkg}...", flush=True)
            try:
                self.touch._adb_shell("monkey", "-p", self.game_pkg, "-c", "android.intent.category.LAUNCHER", "1")
            except Exception:
                pass
            time.sleep(10.0)

    def recover_and_battle(self, timeout_s: float = 75.0) -> bool:
        """Get back to a clear lobby and start a battle. Reads the screen each time instead of tapping
        blind: OK / Trophy Road OK are tapped, an unknown screen (a popup over the lobby) is closed with
        Back, and Battle is tapped only when the yellow button is really visible. After a Battle tap it
        waits for matchmaking and never presses Back during the search (that would cancel it)."""
        w, h = self.geometry.width, self.geometry.height
        okx, oky = self.geometry.ui.get("result_ok_center", (w // 2, int(round(h * 0.80))))
        cx, cy = self.geometry.ui.get("home_combat", (w // 2, int(round(h * 0.811))))
        rox, roy = (int(round(w * 0.655)), int(round(h * 0.83)))      # right OK of the two-button end screen
        deadline = time.monotonic() + timeout_s
        hard_deadline = deadline + 300.0      # a long opponent search may extend the wait this far
        last_battle_tap = -1e9
        backs = 0
        unknown_in_row = 0
        said_searching = False
        self.still_searching = False
        btx, bty = int(round(w * self.BATTLE_TAB[0])), int(round(h * self.BATTLE_TAB[1]))
        self._ensure_game_foreground()
        while time.monotonic() < deadline:
            if self._battle_seen():
                return True
            kind = self._screen_kind()
            self.still_searching = kind == "searching"
            if kind != "?":
                unknown_in_row = 0
            since_tap = time.monotonic() - last_battle_tap
            if kind == "searching":
                if not said_searching:
                    print("[AUTO-UI] Searching for an opponent: waiting (not touching Cancel)...", flush=True)
                    said_searching = True
                deadline = min(hard_deadline, max(deadline, time.monotonic() + 20.0))
                last_battle_tap = time.monotonic()   # loading screen after the search: no Back for 25 s
                time.sleep(2.0)
                continue
            said_searching = False
            if kind == "combat":
                if since_tap < 12.0:
                    time.sleep(1.0)            # Battle tapped a moment ago: give the lobby time to react
                    continue
                print(f"[AUTO-UI] Lobby clear: tapping Battle at ({cx}, {cy})", flush=True)
                self._tap_battle(cx, cy)
                last_battle_tap = time.monotonic()
                time.sleep(2.0)
            elif kind == "trophy_ok":
                self._tap_trophy_ok("Trophy Road screen detected")
            elif kind == "tabs":
                print(f"[AUTO-UI] Another lobby tab is open: tapping the Battle tab at ({btx}, {bty})", flush=True)
                self.touch.raw_tap(btx, bty)
                time.sleep(1.5)
            elif kind == "ok":
                print(f"[AUTO-UI] OK button detected: tapping at ({okx}, {oky})", flush=True)
                self.touch.raw_tap(okx, oky)
                time.sleep(2.5)
            elif kind == "result":
                print(f"[AUTO-UI] End screen still open: tapping OK at ({rox}, {roy})", flush=True)
                self.touch.raw_tap(rox, roy)
                time.sleep(2.5)
            else:
                if since_tap < 25.0:
                    time.sleep(1.0)            # probably matchmaking: Back would cancel the search
                    continue
                unknown_in_row += 1
                if unknown_in_row % 4 == 0:
                    # Back did nothing three times: a reward / chest screen that wants a tap. Tap empty sky
                    # above the arena (not the arena itself, which opens other menus), then check the game.
                    print("[AUTO-UI] Screen still unknown after Back: tapping an empty spot to continue", flush=True)
                    self.touch.raw_tap(w // 2, int(round(h * 0.30)))
                    time.sleep(1.5)
                    self._ensure_game_foreground()
                    continue
                backs += 1
                print(f"[AUTO-UI] Unknown screen (popup over the lobby?): pressing Back ({backs})", flush=True)
                self._back()
                time.sleep(1.5)
        return False

    def ensure_battle(self, max_failures: int = 3) -> bool:
        """Wait for the next battle. A slow opponent search is not a failure: it is waited out for as long as it
        lasts (Dec 18: a 20 min search at 1:30 am in League 6 ended the whole run after 15 matches). Only
        tries in a row that end without a search running count towards max_failures."""
        if self.wait_new_battle(45.0):
            return True
        start, failures = time.monotonic(), 0
        while failures < max_failures:
            if failures or not self.still_searching:
                print(f"[AUTO-UI] No new battle, retry {failures + 1}/{max_failures}...", flush=True)
            if self.recover_and_battle(75.0):
                return True
            if self.still_searching:
                failures = 0
                print(f"[AUTO-UI] Still searching for an opponent after {(time.monotonic() - start) / 60:.0f} min: "
                      "waiting as long as it takes", flush=True)
            else:
                failures += 1
        return False

    def dismiss_result_screen(self, *, delay_s: float = 6.0) -> None:
        print(f"[AUTO-UI] Waiting {delay_s:.1f}s for end-of-match animation...", flush=True)
        time.sleep(delay_s)

    def start_next_match(self, *, last_won: bool | None) -> bool:
        if last_won is False:
            self.consecutive_losses += 1
        elif last_won is True:
            self.consecutive_losses = 0

        if self.loss_limit and self.consecutive_losses >= self.loss_limit:
            if self.gem_restarts_used >= self.max_gem_restarts:
                print(f"AUTO STOP: {self.loss_limit} losses in a row "
                      f"(stop option enabled, max_gem_restarts={self.max_gem_restarts})", flush=True)
                return False
            self.gem_restarts_used += 1
            self.consecutive_losses = 0

        px, py = self.geometry.ui.get(
            "play_again",
            (int(round(self.geometry.width * 0.344)), int(round(self.geometry.height * 0.826))),
        )
        rx, ry = self.geometry.ui.get(
            "reward_dismiss",
            (self.geometry.width // 2, int(round(self.geometry.height * 0.925))),
        )
        fx, fy = self.geometry.ui.get("home_focus", (self.geometry.width // 2, self.geometry.height // 2))
        cx, cy = self.geometry.ui.get(
            "home_combat",
            (self.geometry.width // 2, int(round(self.geometry.height * 0.811))),
        )

        # 1. Clic unique sur Rejouer une fois l'animation finie
        print(f"[AUTO-UI] Tapping Play Again once at ({px}, {py})...", flush=True)
        self.touch.raw_tap(px, py)
        if self.probe is None:
            return True

        time.sleep(4.0)
        if self._battle_seen():
            print("[AUTO-UI] Next match detected via probe!", flush=True)
            return True

        # 1b. Pas de Rejouer (combat classique, defi, Null's Royale) : OK puis Combat
        if self._ok_then_combat(play_again=(px, py)):
            return True

        # 2. Still not in a battle: read the screen, close popups with Back, tap Battle on a clear lobby.
        #    (The old blind taps -- rewards spot, arena centre, Play Again spot on the lobby -- could open the
        #    Battle Log over the Battle button and leave the AI stuck.)
        print("[AUTO-UI] Not in battle yet: recovering to the lobby...", flush=True)
        self.recover_and_battle(45.0)
        return True


# ---------------------------------------------------------------- boucle
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=26789)
    parser.add_argument("--adb", default=DEFAULT_ADB)
    parser.add_argument("--serial", default=DEFAULT_SERIAL)
    parser.add_argument("--probe", default=str(EXPECTED_PROBE_PATH))
    parser.add_argument("--libg-build-id", default=EXPECTED_LIBG_BUILD_ID)
    parser.add_argument("--ruleset-id", default=RULESET_ID)
    parser.add_argument("--geometry-profile", type=Path, default=DEFAULT_GEOMETRY_PROFILES)
    parser.add_argument("--resolution", default=None)
    parser.add_argument("--device", default="auto", help="auto (CUDA si dispo sinon CPU), cuda ou cpu.")
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--hybrid", action="store_true",
                        help="Mode hybride recommande (gate reactif + placements quasi-deterministes + anti-fuite 10).")
    parser.add_argument("--gate-temp", type=float, default=0.8, help="Temperature du gate en mode hybride.")
    parser.add_argument("--action-temp", type=float, default=0.2, help="Temperature carte/case en mode hybride.")
    parser.add_argument("--stochastic", action="store_true", help="Active l'echantillonnage stochastique au lieu du meilleur coup.")
    parser.add_argument("--observe-only", action="store_true")
    parser.add_argument("--mirror-x", action="store_true")
    parser.add_argument("--min-play-interval-ms", type=int, default=250)
    parser.add_argument("--confirm-window-ms", type=int, default=1600)
    parser.add_argument("--sync-confirm", action="store_true", help="Attente bloquante de confirmation au lieu du suivi asynchrone.")
    parser.add_argument("--no-rich", action="store_true", help="Desactive observe-atomic (telemetrie riche).")
    parser.add_argument("--max-decisions", type=int, default=0)
    parser.add_argument("--loop-matches", type=int, default=1)
    parser.add_argument("--auto-ui", action="store_true")
    parser.add_argument("--max-gem-restarts", type=int, default=0)
    parser.add_argument("--stop-after-losses", type=int, default=3,
                        help="Arret apres N defaites consecutives (0 = jamais, joue toutes les parties demandees).")
    parser.add_argument("--allow-unknown-semantics", action="store_true")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--no-strict-gate", action="store_true")
    parser.add_argument("--emotes", default="off",
                        help="Emote mode: off, nice_low, nice_medium, cheeky_low, cheeky_medium, cheeky_max.")
    parser.add_argument("--emote-button", default="",
                        help="X,Y of the button that opens the emote menu (device pixels). Emotes stay off without it.")
    parser.add_argument("--defend-assist", choices=("off", "on", "ab"), default="off",
                        help="Make the model answer a tower attack it ignores (it still picks card and tile). "
                             "Set by the app's Defense assist switch. ab = on in odd matches, off in even ones "
                             "(experiment only, never the default). FirstLight V4 models only.")
    parser.add_argument("--defend-every-attack", choices=("off", "on"), default="off",
                        help="Stronger, separate defense (defend_every_attack.py): answer every real attack on our "
                             "towers, not only fast tower damage. Replaces --defend-assist when on. FirstLight V4 only.")
    parser.add_argument("--preselect", action="store_true",
                        help="Keep the hand card with the highest play %% selected in the game (no placement).")
    parser.add_argument("--preselect-mode", choices=("on", "ab"), default="on",   # follows the app switch
                        help="With --preselect: on = every match; ab = on, on, off, off... so its effect can be measured "
                             "(the pattern crosses the defense assist's odd/even one: every mix gets a quarter of the matches).")
    parser.add_argument("--preselect-threshold", type=float, default=0.33,
                        help="Only pre-select a card whose play probability is above this (0..1).")
    parser.add_argument("--play-again-delay", type=float, nargs=2, metavar=("MIN_S", "MAX_S"), default=None,
                        help="Wait a random MIN..MAX seconds on the end screen before Play Again (default: 6 s).")
    return parser.parse_args(argv)


def wait_for_battle(probe: Probe, gate: Gate, timeout: float = 3600.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            status = probe.request("live-status", tries=1)
            gate.verify_tick(status, require_active=False)
            raw = probe.observe()
        except BridgeError:
            time.sleep(0.4)
            continue
        if raw.get("ended") or not raw.get("players"):
            time.sleep(0.4)
            continue
        if sorted(int(p["owner"]) for p in raw["players"]) == [0, 1] and any(p.get("hand") for p in raw["players"]):
            fresh, last_tick = True, int(raw.get("tick") or 0)
            for _ in range(4):
                time.sleep(0.3)
                try:
                    raw = probe.observe()
                except BridgeError:
                    fresh = False
                    break
                tick_now = int(raw.get("tick") or 0)
                if raw.get("ended") or not raw.get("players") or tick_now <= last_tick:
                    fresh = False
                    break
                last_tick = tick_now
            if not fresh:
                time.sleep(0.4)
                continue
            try:
                gate.verify_tick(probe.request("live-status", tries=1), require_active=True)
            except BridgeError as error:
                if "refusing" in str(error):
                    raise  # securite : une sonde qui refuse des commandes arrete tout
                # gestionnaire en cours de revalidation au tout debut du combat : on reessaie
                print(f"[probe] battle not confirmed yet ({error}), retrying...", flush=True)
                time.sleep(0.5)
                continue
            return raw
        time.sleep(0.4)
    raise BridgeError("no readable battle before timeout")


OVERLAY_FLAG = HERE / "overlay.flag"          # cree par l'appli (interrupteur "Show unit names")
OVERLAY_BOARD = HERE / "overlay_board.json"   # lu par board_overlay.py
LINES_FLAG = HERE / "overlay_lines.flag"      # cree par l'appli (interrupteur "Show play lines")
OVERLAY_PLAY = HERE / "overlay_play.json"     # derniere pose (carte -> case), lue par board_overlay.py


def _write_play_line(card: tuple[int, int], arena: tuple[int, int], geometry: Any, label: dict | None = None) -> None:
    """Display only: where the last card went, so the overlay can draw a line card -> tile."""
    if not LINES_FLAG.exists():
        return
    try:
        tmp = OVERLAY_PLAY.with_suffix(".tmp")
        tmp.write_text(json.dumps({"t": time.time(), "card": list(card), "arena": list(arena),
                                   "w": geometry.width, "h": geometry.height, **(label or {})}), "utf-8")
        os.replace(tmp, OVERLAY_PLAY)
    except Exception:
        pass  # l'affichage ne doit jamais gener l'IA


_AB_MEMO: dict = {"tick": -1, "slots": {}}


# ---------------------------------------------------------------- camp de l'IA (Null's Royale)
# Sur Clash Royale, la sonde place toujours le joueur local en premier. Sur Null's Royale, elle donne
# les deux joueurs (0 puis 1) avec leurs deux mains : le premier n'est pas forcement nous. On retient
# donc le compte du joueur local (appris automatiquement a la premiere pose) dans local_account.json.
LOCAL_ACCOUNT_FILE = HERE / "local_account.json"
SIDE_SWITCH = "SIDE_SWITCH"


def _known_accounts() -> set[int]:
    try:
        return {int(a) for a in json.loads(LOCAL_ACCOUNT_FILE.read_text("utf-8")).get("account_ids", [])}
    except Exception:
        return set()


def _remember_account(account_id: int) -> None:
    ids = _known_accounts() | {int(account_id)}
    try:
        LOCAL_ACCOUNT_FILE.write_text(json.dumps({"account_ids": sorted(ids)}), "utf-8")
    except Exception:
        pass


def _both_hands_visible(raw: dict) -> bool:
    pls = raw.get("players") or ()
    return len(pls) == 2 and all(p.get("hand") for p in pls)


def _choose_owner(raw: dict) -> tuple[int, str]:
    """(camp de l'IA, comment il a ete choisi)."""
    pls = raw.get("players") or ()
    # Compte connecte lu dans le profil du jeu (lecteur Null's) : fiable pour tout compte et tout deck.
    game_acc = raw.get("localAccountId")
    if isinstance(game_acc, int) and game_acc > 0:
        mine = [int(p["owner"]) for p in pls if p.get("accountId") is not None and int(p["accountId"]) == game_acc]
        if len(mine) == 1:
            return mine[0], "game account"
    if _both_hands_visible(raw):
        known = _known_accounts()
        mine = [int(p["owner"]) for p in pls if p.get("accountId") is not None and int(p["accountId"]) in known]
        if len(mine) == 1:
            return mine[0], "known account"
        return int(pls[0]["owner"]), "first player, will be checked at the first card"
    return int(pls[0]["owner"]), "probe order"


def _player(raw: dict, owner: int) -> dict:
    return next((p for p in raw.get("players") or () if int(p.get("owner", -1)) == int(owner)), {})


def _hand_card(pl: dict, slot: int) -> int | None:
    for h in pl.get("hand") or ():
        if int(h.get("handIndex", -1)) == int(slot):
            return int(h.get("cardId", 0))
    return None


def _side_evidence(before: dict, after: dict, owner: int, slot: int) -> int:
    """+1 si la pose vient bien de notre camp, -1 si elle vient de l'autre, 0 si on ne sait pas."""
    def played(o: int) -> bool:
        b, a = _player(before, o), _player(after, o)
        cb, ca = _hand_card(b, slot), _hand_card(a, slot)
        try:
            dropped = float(a.get("elixir") or 0) < float(b.get("elixir") or 0) - 0.9
        except (TypeError, ValueError):
            dropped = False
        return cb is not None and ca is not None and cb != ca and dropped
    me, other = played(owner), played(1 - owner)
    if me and not other:
        return 1
    if other and not me:
        return -1
    return 0


def _screen_elixir(touch) -> float | None:
    """Elixir affiche par la barre rose en bas de l'ecran (celle du joueur local)."""
    try:
        r = subprocess.run([touch.adb, "-s", touch.serial, "exec-out", "screencap"], capture_output=True,
                           timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = r.stdout
        w = int.from_bytes(data[0:4], "little"); h = int.from_bytes(data[4:8], "little")
        hdr = next((k for k in (16, 12) if len(data) - k >= w * h * 4), None)
        if hdr is None or w <= 0 or h <= 0:
            return None
        px = memoryview(data)[hdr:hdr + w * h * 4]
        # calibre sur 900x2000 : barre a y=1960, 0 elixir a x=244, 10 elixir a x=867
        y = int(0.98 * h)
        right = None
        for x in range(int(240 / 900 * w), w):
            i = (y * w + x) * 4
            if px[i] > 180 and px[i + 2] > 150 and px[i + 1] < 120:
                right = x
        if right is None:
            return 0.0
        return max(0.0, min(10.0, (right * 900.0 / w - 244.0) / 62.3))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Champion abilities of card forms Light's NR16.635 catalog does not know (e.g. the evolved Archer Queen):
# the strict join needs the exact ability name, cooldown, charges and champion card id, so the
# ability was silently dropped and the AI never used it. Tie it back to the champion card of the deck.
# ---------------------------------------------------------------------------
_ABILITY_LOGGED: set = set()
# Real elixir cost of abilities the catalog does not have (it borrows another champion's spec).
_REAL_ABILITY_COST = {"BarbarianKing_Ability": 3.0}


def _norm_name(text) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def _ability_spec_for(raw, ability_specs: dict, deck: set, taken: frozenset = frozenset()):
    """The deck's ability spec this runtime ability belongs to, or None when it is ambiguous."""
    spec = ability_specs.get(raw.action_data_name)
    if spec is not None and spec.source_card_id in deck:
        return spec
    in_deck = [a for a in ability_specs.values() if a.source_card_id in deck]
    if not in_deck:
        return None
    n = _norm_name(raw.action_data_name)
    try:
        import name_maps
        card_of = lambda cid: _norm_name(name_maps.card_name(cid) or "")  # noqa: E731
    except Exception:
        card_of = lambda cid: ""  # noqa: E731
    hits = [a for a in in_deck
            if n and (n.startswith(_norm_name(a.ability_id)) or _norm_name(a.ability_id).startswith(n)
                      or (card_of(a.source_card_id) and n.startswith(card_of(a.source_card_id))))]
    if len(hits) == 1:
        return hits[0]
    if hits:
        return None
    # No name match (a card newer than the catalog, e.g. Barbarian King played as Skeleton King): a hero
    # ability goes to the deck's only hero card, a champion ability to the deck's champion (one per deck).
    hero = "hero" in n
    pool = [a for a in in_deck if ("hero" in a.ability_id.lower()) == hero and a.ability_id not in taken]
    return pool[0] if len(pool) == 1 else None


def _tolerant_player_runtime(project):
    from dataclasses import replace

    from native_runner.rich_telemetry_adapter import normalized_ability_cooldown_ms

    def run(player, *, ordinary_deck, card_specs, ability_specs, canonical_ids, rich_objects, visible_keys,
            observed_tick):
        raws = tuple(getattr(player, "ability_runtime", None) or ())
        real_cost: dict = {}
        if raws and ability_specs:
            deck = {int(c) for c in ordinary_deck}
            # 1st pass by name; a deck can hold two champions (challenges), e.g. ArcherQueen_EV1_Ability +
            # BarbarianKing_Ability: once the Queen is matched by name, the King gets the remaining champion.
            first = {}
            for raw in raws:
                sp = ability_specs.get(raw.action_data_name)
                sp = sp if sp is not None and sp.source_card_id in deck else _ability_spec_for(raw, ability_specs, deck)
                if sp is not None:
                    first[id(raw)] = sp
            taken = frozenset(sp.ability_id for sp in first.values())
            new_raws, objects, real_cost = [], None, {}
            for raw in raws:
                spec = first.get(id(raw)) or _ability_spec_for(raw, ability_specs, deck, taken)
                if spec is None:
                    if raw.action_data_name not in _ABILITY_LOGGED:
                        _ABILITY_LOGGED.add(raw.action_data_name)
                        print(f"[ABILITY] unknown ability '{raw.action_data_name}' (gid {raw.action_data_global_id}, "
                              f"cooldown {raw.configured_cooldown_ms} ms, charges {raw.max_charges}): not usable", flush=True)
                    new_raws.append(raw)
                    continue
                cd = normalized_ability_cooldown_ms(spec)
                charges = spec.charges if spec.charges is not None else 0
                keys = raw.champion_entity_keys
                obj = rich_objects.get(keys[0]) if len(keys) == 1 else None
                fixed = (raw.action_data_name != spec.ability_id or raw.configured_cooldown_ms != cd
                         or raw.max_charges != charges
                         or (obj is not None and obj.card_id != spec.source_card_id))
                if not fixed:
                    new_raws.append(raw)
                    continue
                if raw.action_data_name not in _ABILITY_LOGGED:
                    _ABILITY_LOGGED.add(raw.action_data_name)
                    print(f"[ABILITY] '{raw.action_data_name}' (cooldown {raw.configured_cooldown_ms} ms, charges "
                          f"{raw.max_charges}, champion card {getattr(obj, 'card_id', None)}) used as {spec.ability_id} "
                          f"of card {spec.source_card_id}", flush=True)
                if raw.action_data_name in _REAL_ABILITY_COST:
                    real_cost[spec.ability_id] = _REAL_ABILITY_COST[raw.action_data_name]
                new_raws.append(replace(raw, action_data_name=spec.ability_id, configured_cooldown_ms=cd,
                                        max_charges=charges))
                if obj is not None and obj.card_id != spec.source_card_id:
                    objects = dict(rich_objects) if objects is None else objects
                    objects[keys[0]] = replace(obj, card_id=spec.source_card_id)
            player = replace(player, ability_runtime=tuple(new_raws))
            if objects is not None:
                rich_objects = objects
        out = project(player, ordinary_deck=ordinary_deck, card_specs=card_specs, ability_specs=ability_specs,
                      canonical_ids=canonical_ids, rich_objects=rich_objects, visible_keys=visible_keys,
                      observed_tick=observed_tick)
        if real_cost:
            # the borrowed spec keeps the other champion's elixir cost: put back the real one
            states = []
            for st in out.ability_runtime_states:
                cost = real_cost.get(st.ability_id)
                states.append(replace(st, elixir_cost=cost) if cost is not None and st.elixir_cost != cost else st)
            out = replace(out, ability_runtime_states=tuple(states))
        return out

    return run


def _ability_buttons_visible(touch) -> tuple[bool, bool] | None:
    """(bouton gauche visible, bouton droit visible) d'apres le badge d'elixir rose de chaque bouton."""
    try:
        r = subprocess.run([touch.adb, "-s", touch.serial, "exec-out", "screencap"], capture_output=True,
                           timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = r.stdout
        w = int.from_bytes(data[0:4], "little"); h = int.from_bytes(data[4:8], "little")
        hdr = next((k for k in (16, 12) if len(data) - k >= w * h * 4), None)
        if hdr is None or w <= 0 or h <= 0:
            return None
        px = memoryview(data)[hdr:hdr + w * h * 4]

        def pink(fx0, fy0, fx1, fy1) -> float:
            n = m = 0
            for y in range(int(fy0 * h), int(fy1 * h), 2):
                for x in range(int(fx0 * w), int(fx1 * w), 2):
                    i = (y * w + x) * 4
                    rr, gg, bb = px[i], px[i + 1], px[i + 2]
                    n += 1
                    if rr > 170 and bb > 140 and gg < 110:
                        m += 1
            return m / max(1, n)
        # badges calibres sur 900x2000 : gauche (20..80, 1530..1600), droite (730..790, 1530..1600)
        return (pink(20 / 900, 0.765, 80 / 900, 0.80) > 0.08, pink(730 / 900, 0.765, 790 / 900, 0.80) > 0.08)
    except Exception:
        return None


def _deck_ability_cards(raw: dict | None, owner: int, ability_specs: dict) -> list[int]:
    """Cartes a capacite du deck, dans l'ordre du deck, lues par la sonde.

    cardParameter & 0xF = forme de la carte (0 normale, 1 evolution, 2 heros). Les champions
    (capacite qui n'est pas une capacite de heros) ont toujours leur bouton.
    """
    if not isinstance(raw, dict):
        return []
    hero_ab = {}
    for aid, spec in (ability_specs or {}).items():
        cid = getattr(spec, "source_card_id", None)
        if cid is not None:
            hero_ab[int(cid)] = "hero" in str(aid).lower()
    out: list[int] = []
    for pl in raw.get("players") or ():
        if int(pl.get("owner", -1)) != int(owner):
            continue
        for e in sorted(pl.get("deck") or (), key=lambda d: int(d.get("deckSlot", 0))):
            cid = int(e.get("cardId", 0))
            if cid not in hero_ab:
                continue
            form = int(e.get("cardParameter") or 0) & 0xF
            if (hero_ab[cid] and form == 2) or not hero_ab[cid]:
                out.append(cid)
    return out


def _ability_button(obs, owner: int, source_entity, ability_specs: dict | None = None,
                    touch=None, raw: dict | None = None) -> tuple[int, list]:
    """Bouton a taper pour une capacite, d'apres l'ecran du jeu (et non l'ordre du modele).

    Observe en jeu : le heros qui vient en premier dans le deck est TOUJOURS a gauche (2), meme seul ;
    le second a droite (1) ; un deck a un seul heros l'a a droite. Deux capacites sur le terrain :
    ordre du deck. Une seule, bouton pas encore connu : on regarde l'ecran (badge d'elixir) une fois.
    Chaque carte garde ensuite son bouton jusqu'a la fin du match.
    """
    tick = int(getattr(obs, "tick", 0) or 0)
    if tick < _AB_MEMO["tick"]:            # nouveau match
        _AB_MEMO["slots"] = {}
    _AB_MEMO["tick"] = tick
    slots: dict = _AB_MEMO["slots"]
    specs = ability_specs or {}
    found: list[tuple[int, int | None]] = []   # (source, carte)
    deck: tuple = ()
    try:
        me = next(pl for pl in obs.players if int(pl.owner) == int(owner))
        deck = tuple(int(c) for c in (getattr(me, "deck", ()) or ()))
        for ab in getattr(me, "ability_runtime_states", ()) or ():
            sid = getattr(ab, "source_entity", None)
            if sid is None or any(f[0] == int(sid) for f in found):
                continue
            spec = specs.get(getattr(ab, "ability_id", None))
            card = getattr(spec, "source_card_id", None)
            if card is None:
                ent = next((e for e in getattr(obs, "entities", ()) or () if int(e.entity_id) == int(sid)), None)
                card = getattr(ent, "card_id", None)
            found.append((int(sid), int(card) if card is not None else None))
    except Exception:
        pass
    info = [f"{sid}:{card}" for sid, card in found]
    src_card = next((c for sid, c in found if source_entity is not None and sid == int(source_entity)), None)
    # 1) La sonde connait les heros du deck : 1er du deck -> gauche (2), 2e -> droite (1), seul -> droite.
    deck_ab = _deck_ability_cards(raw, owner, specs)
    if src_card is not None and src_card in deck_ab:
        info.append("deck:" + ",".join(str(c) for c in deck_ab))
        if len(deck_ab) >= 2:
            return (2 if deck_ab.index(src_card) == 0 else 1), info
        return 1, info
    if len(found) >= 2:
        def deck_pos(item):
            sid, card = item
            return (deck.index(card) if card in deck else 99, sid)
        ordered = sorted(found, key=deck_pos)
        for i, (sid, card) in enumerate(ordered[:2]):
            slots[card if card is not None else ("e", sid)] = 2 if i == 0 else 1   # 1er du deck -> gauche
    if source_entity is None:
        return 1, info
    key = src_card if src_card is not None else ("e", int(source_entity))
    if key not in slots and len(found) == 1 and touch is not None and not getattr(touch, "dry_run", False):
        vis = _ability_buttons_visible(touch)
        if vis is not None and vis[0] != vis[1]:
            slots[key] = 2 if vis[0] else 1
            info.append("screen:" + ("left" if vis[0] else "right"))
    return int(slots.get(key, 1)), info


# Cartes sorties apres la version des modeles : nom affiche dans l'overlay (le modele, lui, voit la carte proche).
NEW_CARD_NAMES = {26000108: "BarbarianKing"}
_UNNAMED_SEEN: set = set()


def _write_overlay(obs: Any, owner: int, unknown_card_map: dict | None = None, raw: dict | None = None) -> None:
    """Pour l'affichage des noms sur le terrain : unites visibles (nom, camp, position, PV).
    Lecture seule, ecrit seulement si l'interrupteur est active."""
    if not OVERLAY_FLAG.exists():
        return
    try:
        import name_maps
        # Nom interne lu par la sonde dans les donnees du jeu (ex. une evolution sortie apres nos tables) :
        # sert quand nos tables ne connaissent pas l'unite.
        game_names = {}
        for item in (raw or {}).get("objects") or ():
            if isinstance(item, dict) and item.get("name"):
                game_names[int(item.get("nativeObjectId", 0) or 0)] = str(item["name"])
        units = []
        for e in obs.entities:
            kind = str(e.entity_kind or "").lower()
            if "tower" in kind or "king" in kind or "projectile" in kind:
                continue
            if e.hitpoints is not None and e.hitpoints <= 0:
                continue
            x, y = e.position
            name = (name_maps.entity_unit_name(e) or name_maps.entity_card_name(e)
                    or game_names.get(int(e.entity_id)))  # None = cadre sans nom
            if not name:
                key = (getattr(e, "native_data_global_id", None), e.card_id)
                if key not in _UNNAMED_SEEN:
                    _UNNAMED_SEEN.add(key)
                    print(f"[NAME?] unit without name: dataGlobalId={key[0]} cardId={key[1]} "
                          f"kind={getattr(e, 'entity_kind', None)} enemy={e.owner is not None and int(e.owner) != owner}", flush=True)
            if unknown_card_map and e.card_id is not None:
                orig = next((k for k, v in unknown_card_map.items() if v == int(e.card_id)), None)
                if orig is not None:
                    name = NEW_CARD_NAMES.get(orig, name)
            units.append({"id": int(e.entity_id), "name": name,
                          "enemy": e.owner is not None and int(e.owner) != owner,
                          "x": round(float(x)), "y": round(float(y)),
                          "hp": e.hitpoints, "mhp": e.max_hitpoints})
        tmp = OVERLAY_BOARD.with_suffix(".tmp")
        tmp.write_text(json.dumps({"t": time.time(), "tick": int(obs.tick), "tick_ms": TICK_MS,
                                   "owner": owner, "units": units}), "utf-8")
        os.replace(tmp, OVERLAY_BOARD)
    except Exception:
        pass  # l'affichage ne doit jamais gener l'IA


def _defense_snapshot(obs: Any, owner: int) -> dict:
    """Pour le rapport de defense : troupes ennemies dans ma moitie (et pres de mes tours), PV de mes tours."""
    try:
        def mine(y: float) -> bool:
            return y < 16000 if owner == 0 else y > 16000
        threats, near = 0, 0
        lanes = [0, 0]
        my_towers = [t for t in obs.towers if int(t.owner) == owner]
        for e in obs.entities:
            if e.owner is None or int(e.owner) == owner:
                continue
            if str(e.entity_kind) not in ("troop", "building") and "troop" not in str(e.entity_kind):
                continue
            if e.hitpoints is not None and e.hitpoints <= 0:
                continue
            x, y = e.position
            if not mine(y):
                continue
            threats += 1
            left = x < 9000 if owner == 0 else x >= 9000  # gauche/droite vues depuis MON ecran
            lanes[0 if left else 1] += 1
            if any(abs(x - t.position[0]) < 7000 and abs(y - t.position[1]) < 7000 for t in my_towers):
                near += 1
        hp = {}
        for t in my_towers:
            t_left = t.position[0] < 9000 if owner == 0 else t.position[0] >= 9000
            key = "king" if t.tower_kind == "king" else ("left" if t_left else "right")
            hp[key] = round(float(t.hitpoints or 0.0))
        return {"threats": threats, "threats_near": near, "threat_lanes": lanes, "tower_hp": hp}
    except Exception:
        return {}


def _diag(out: Path, message: str) -> None:
    """Affiche une ligne de diagnostic ET la garde dans <dossier de la partie>/diagnostic.log."""
    print(message, flush=True)
    try:
        with (out / "diagnostic.log").open("a", encoding="utf-8") as fp:
            fp.write(time.strftime("%H:%M:%S") + " " + message + "\n")
    except Exception:
        pass



# Mode de partie : le lecteur CR liste les donnees du jeu pointees par la bataille (commande battle-info,
# lecture seule). Le mode (Ladder, tournoi, ...) en fait partie ; on garde la liste brute dans result.json
# pour affiner, et on retient le premier nom qui ressemble a un mode.
_MODE_WORDS = ("ladder", "tournament", "challenge", "friendly", "pathof", "legend", "ranked", "trophy",
               "kingspath", "kings_path", "kingpath", "draft", "2v2", "touchdown", "event", "clanwar", "riverrace",
               "boat", "duel", "party", "classic", "grand", "training", "practice", "mode")


def _read_battle_info(probe: "Probe") -> dict:
    try:
        info = probe.request("battle-info", tries=1)
    except Exception as err:  # lecteur plus ancien ou Null's : pas de commande battle-info
        return {"error": str(err)[:120]}
    if not isinstance(info, dict) or not info.get("ok"):
        return {"error": str((info or {}).get("error", "no answer"))[:120]}
    try:
        import name_maps
        cards = set(name_maps._tables()["card_name"].values()) | set(name_maps._tables()["gid_name"].values())
    except Exception:
        cards = set()
    refs = [r for r in info.get("refs") or () if isinstance(r, dict) and r.get("name")]
    # L'arene du match est la donnee fiable (verifie sur 4 parties etiquetees : Arena_L2/L3 en Trophy Road,
    # Arena_Legendary en Classic Challenge) ; les autres noms trouves au hasard ne disent rien du mode.
    mode = arena_of_refs(refs)
    return {"mode_name": mode, "refs": refs[:300]}


def arena_of_refs(refs) -> str | None:
    for r in refs or ():
        if (isinstance(r, dict) and r.get("root") == "manager" and r.get("off") == 168
                and str(r.get("name", "")).startswith("Arena_")):
            return str(r["name"])
    return None


def _emote_step(engine: Any, button: tuple[int, int], touch: "Touch", obs: Any, raw: dict, owner: int,
                viz: Any, tracker: "PendingActionTracker", record: dict) -> None:
    """Feed the emote engine this step's match state; tap the emote it returns, if any."""
    import emotes as _emotes
    crowns = raw.get("crownsRaw") or (0, 0)

    def hp(side_mine: bool) -> dict:
        out_hp = {}
        for t in obs.towers:
            if (int(t.owner) == owner) != side_mine:
                continue
            left = t.position[0] < 9000 if owner == 0 else t.position[0] >= 9000
            out_hp["king" if t.tower_kind == "king" else ("left" if left else "right")] = float(t.hitpoints or 0.0)
        return out_hp
    elapsed_s = int(obs.tick) * TICK_MS / 1000.0
    state = _emotes.StepState(
        t_s=elapsed_s, crowns_me=int(crowns[owner]), crowns_foe=int(crowns[1 - owner]),
        my_hp=hp(True), foe_hp=hp(False), threats_near=int(record.get("threats_near") or 0),
        act_prob=float((viz or {}).get("act_prob") or 0.0) if isinstance(viz, dict) else 0.0,
        pending_plays=len(obs.pending_actions), since_play_s=time.monotonic() - touch.last_play,
        failed_plays=tracker.expired_count, in_overtime=_battle_phase(int(obs.tick) * TICK_MS) in ("overtime", "tiebreak"),
    )
    key = engine.step(state)
    if key:
        touch.emote_begin(key, button)
        record["emote"] = key
        print(f"[EMOTE] {_emotes.LABEL.get(key, key)} ({engine.last_reason}, {engine.count}/{engine.target})", flush=True)


PRESELECT_SWITCH_MARGIN = 0.10   # a new card must beat the selected one by 10 points...
PRESELECT_HOLD_S = 0.30          # ...for this long, so two close cards don't flip the selection every frame
PRESELECT_AFTER_PLAY_S = 0.35    # leave the placement gesture alone for this long


def _preselect_step(touch: "Touch", tracker: "PendingActionTracker", st: dict, viz: Any, raw: dict,
                    owner: int, threshold: float, played: bool) -> None:
    """Keep the hand card with the highest play % selected in the game. Only selects: never places."""
    if tracker.expired_count != st["expired"]:
        # a play did not land: the game's selection is unknown now, so forget ours
        st["expired"] = tracker.expired_count
        touch.clear_selection()
    hand = {int(h.get("handIndex", -1)): int(h.get("cardId", -1))
            for h in (_owner_of(raw, owner).get("hand") or ())}
    if touch.selected_slot is not None and hand.get(touch.selected_slot) != touch.selected_card:
        touch.clear_selection()          # the selected slot cycled to another card
    if played or not isinstance(viz, dict):
        st["cand"] = None
        return
    now = time.monotonic()
    if now - touch.last_play < PRESELECT_AFTER_PLAY_S:
        return
    probs = {int(s.get("slot", -1)): float(s.get("prob", 0.0)) for s in viz.get("slots") or ()}
    probs = {k: v for k, v in probs.items() if k in hand and 0 <= k <= 3}
    if not probs:
        return
    top = max(probs, key=probs.get)
    if probs[top] <= threshold or top == touch.selected_slot:
        st["cand"] = None
        return
    cur = touch.selected_slot
    if cur is not None and probs[top] < probs.get(cur, 0.0) + PRESELECT_SWITCH_MARGIN:
        st["cand"] = None
        return
    if st["cand"] != top:
        st["cand"], st["since"] = top, now
        if cur is not None:
            return                       # switching: wait until the lead has held for a moment
    if cur is not None and now - st["since"] < PRESELECT_HOLD_S:
        return
    if now - touch.last_select < PRESELECT_HOLD_S:
        return                           # one selection tap per 0.3 s at most
    touch.select(top, hand.get(top))
    st["cand"] = None
    print(f"[SELECT] slot {top + 1} selected ({probs[top]:.0%})", flush=True)


# Matches played from this revision on form the clean A/B test (ab_report.py counts only these).
# 2026-12-15b: play confirmed only by this card, board re-read after the post-play wait, pre-select A/B.
BRIDGE_REV = "2026-12-16b"   # c: opponent's deck with forms (opponent_deck); d: both sides' tower troops;
                             # e: deck forms = static evo/hero slots (not "charged now"), raw params saved;
                             #    Royal Chef labelled on the King tower like training
                             # 2026-12-16a: Play Again retap when the end screen stays up; Null's libg ID expected
                             #    (no false warning); [TOWERS] line in diagnostic.log (tower troops unreadable so far)
                             # 2026-12-16b: pre-select / defense assist follow the app switches (no A/B);
                             #    --defend-every-attack (defend_every_attack.py), separate and off by default


TOWER_TROOP_KEYS = {159000000: "tower-princess", 159000001: "cannoneer", 159000002: "dagger-duchess",
                    159000004: "royal-chef"}


def _note_tower_troops(raw: dict, found: dict) -> None:
    """Remember each side's tower troop (Princess, Cannoneer, Dagger Duchess, Royal Chef) from the board objects."""
    for item in raw.get("objects") or ():
        key = TOWER_TROOP_KEYS.get(int(item.get("cardId", 0) or 0))
        if key is not None:
            found.setdefault(int(item.get("owner", -1)), key)


def presel_on_for_match(args: argparse.Namespace) -> bool:
    """Pre-select this match? ab mode: matches 1, 2 on, 3, 4 off, 5, 6 on..."""
    if not getattr(args, "preselect", False):
        return False
    if getattr(args, "preselect_mode", "on") != "ab":
        return True
    return ((int(getattr(args, "_match_no", 1)) - 1) // 2) % 2 == 0


def run_single_match(
    args: argparse.Namespace,
    *,
    probe: Probe,
    gate: Gate,
    identity: dict,
    loaded,
    bundle,
    geometry: Geometry,
    touch: Touch,
    out: Path,
) -> dict:
    from native_runner.contracts import ActionKind, EpisodeConfigV1
    from native_runner.training.v4.factory import build_episode_tensorizer_v4
    from native_runner.training.v4.policy_session import PolicySessionV4

    out.mkdir(parents=True, exist_ok=True)
    print("waiting for a battle...", flush=True)
    raw = wait_for_battle(probe, gate)
    _fill_missing_kinds(raw)
    battle_info = _read_battle_info(probe)
    if battle_info.get("mode_name"):
        print(f"[MODE] {battle_info['mode_name']}", flush=True)

    unknown_card_map: dict[int, int] = {}
    _sanitize_raw_cards(raw, bundle, unknown_card_map)

    owner, owner_how = _choose_owner(raw)
    # Verification toujours active quand les deux mains sont visibles (Null's), meme avec un compte connu :
    # si l'adversaire est un compte deja retenu (launcher partage, ami), la barre d'elixir tranche.
    side_check = {"open": _both_hands_visible(raw), "pending": []}
    opponent_tracker = OpponentDeckTracker(1 - owner)
    opponent_tracker.update(raw)

    placeholder = tuple(range(26000000, 26000008))
    decks = [placeholder, placeholder]
    deck_forms = [(0,) * 8, (0,) * 8]
    for player in raw["players"]:
        deck_list = player.get("deck") or ()
        cards = tuple(int(c["cardId"]) for c in deck_list)
        if len(cards) == 8:
            seat = int(player["owner"])
            decks[seat] = cards
            safe_forms = []
            for c in deck_list:
                fc = _deck_slot_form(c)
                spec = bundle.card_specs.get(int(c["cardId"]))
                if spec is not None:
                    if fc == 2 and len(spec.ability_ids) != 1:
                        fc = 0
                    elif fc == 1 and spec.evolution is None:
                        fc = 0
                else:
                    fc = 0
                safe_forms.append(fc)
            deck_forms[seat] = tuple(safe_forms)
    # The opponent's full deck as the game shows it at the start (Null's shows both decks), with each card's form
    # (0 normal, 1 evolution, 2 hero): saved in result.json to build training opponents from real losses.
    opp_raw = _player(raw, 1 - owner).get("deck") or ()
    own_deck_params = [c.get("cardParameter") for c in (_player(raw, owner).get("deck") or ())]
    opponent_deck = ({"cards": [int(c["cardId"]) for c in opp_raw], "forms": [_deck_slot_form(c) for c in opp_raw],
                      "params": [c.get("cardParameter") for c in opp_raw]}
                     if len(opp_raw) == 8 else None)
    decks[1 - owner] = opponent_tracker.deck

    episode = EpisodeConfigV1(
        ruleset_id=args.ruleset_id, deck0=decks[0], deck1=decks[1], seed=0,
        decision_hz=20.0 / DECISION_TICKS, event_driven_decisions=False,
        tags={"deck0_form_availability": deck_forms[0], "deck1_form_availability": deck_forms[1]},
    )
    use_hybrid = bool(getattr(args, "hybrid", False))
    use_stochastic = bool(getattr(args, "stochastic", False))
    use_sample = use_hybrid or use_stochastic
    mode_name = "Hybrid" if use_hybrid else "Stochastic" if use_stochastic else "Deterministic"
    if getattr(loaded, "is_royalefish", False):
        from royalefish_adapter import RoyaleFishSession
        session = RoyaleFishSession(loaded, owner=owner, mode=mode_name)
    elif getattr(loaded, "is_golemsmash", False):
        from golemsmash_adapter import GolemSmashSession
        # Hybrid = the author's bot.py (temperature 0.25), Stochastic = temperature 1, Deterministic = no dice.
        session = GolemSmashSession(loaded, owner=owner, temperature=1.0 if use_stochastic else 0.25, sample=use_sample)
        # ce que le modele recoit a chaque decision (en-tete par nom + lignes d'entites), pour verification
        # (environ 4 Mo par match : seulement si KYLMARO_GS_OBS=1)
        if os.environ.get("KYLMARO_GS_OBS") == "1":
            session.dump_path = Path(out) / "golemsmash_obs.jsonl"
    elif getattr(loaded, "is_kata", False):
        from kata_adapter import KataSession
        session = KataSession(loaded, owner=owner, deck_forms=deck_forms[owner], mode=mode_name)   # Hybrid = the author's sampler
    elif getattr(loaded, "is_planc", False):
        from planc_adapter import PlanCSession
        mode_name = "its own timing (the Mode switch does not apply)"
        session = PlanCSession(loaded, owner=owner)   # timing sampled as the author asks, best card + tile
    elif getattr(loaded, "is_cr_rl", False):
        from cr_rl_adapter import CrRlSession
        temp = float(getattr(args, "action_temp", 0.2)) if use_hybrid else 1.0
        session = CrRlSession(loaded, owner=owner, sample=use_sample, temperature=temp)
    else:
        tensorizer = build_episode_tensorizer_v4(episode, actor_owner=owner)
        tensorizer.reject_unknown_public_semantics = False
        if use_hybrid:
            loaded.model.set_ppo_gate_temperature(float(getattr(args, "gate_temp", 0.8)))
            loaded.model.set_ppo_action_temperature(float(getattr(args, "action_temp", 0.2)))
            loaded.model.set_ppo_rollout_sampling(True)
        elif use_stochastic:
            loaded.model.set_ppo_gate_temperature(1.0)
            loaded.model.set_ppo_action_temperature(1.0)
            loaded.model.set_ppo_rollout_sampling(True)
        session = PolicySessionV4(loaded.model, tensorizer, device=args.device,
                                  sample=use_sample)

    print(f"[MODE] {Path(args.checkpoint).name} plays with: {mode_name}", flush=True)
    pending_tracker = PendingActionTracker(block_duration_s=1.0)
    touch.clear_selection()
    touch.emote_key = None
    emote_engine, emote_button = None, None
    if getattr(args, "emotes", "off") != "off" and not args.observe_only:
        try:
            import emotes as _emotes
            bx, by = (int(float(v)) for v in str(args.emote_button).split(","))
            emote_engine, emote_button = _emotes.EmoteEngine(args.emotes), (bx, by)
            print(f"[EMOTE] mode {args.emotes}: ~{emote_engine.target} emotes this match", flush=True)
        except Exception as emote_err:
            print(f"[EMOTE] off: {emote_err} (set the emote button position in Setup)", flush=True)
    presel = {"cand": None, "since": 0.0, "expired": 0}   # pre-select: candidate slot, since when
    _presel_on = presel_on_for_match(args)
    if getattr(args, "preselect", False) and not args.observe_only:
        print(f"[SELECT] pre-select {'ON' if _presel_on else 'OFF'} this match"
              + (" (A/B test: on, on, off, off...)" if getattr(args, "preselect_mode", "on") == "ab" else ""), flush=True)
    step_slots: dict = {}                                   # this step's slots (name, play %) for the line label
    event_tracker = EventTracker()
    revealed_tracker = RevealedCardTracker(bundle.card_specs)

    effect_catalog = None
    ability_specs: dict = {}
    use_rich = not bool(getattr(args, "no_rich", False))
    if use_rich:
        try:
            from native_runner.card_specs import build_card_catalog
            from native_runner.rich_telemetry_adapter import load_default_effect_catalog
            effect_catalog = load_default_effect_catalog()
            ability_specs = {a.ability_id: a for a in build_card_catalog().abilities}
        except Exception:
            use_rich = False

    rich_frames = 0
    total_frames = 0

    timing = {"obs_ms": 0.0, "obs_fail": 0}
    # Null's Royale : la lecture riche renvoie a chaque fois tout l'historique d'evenements de la sonde
    # (~7-8 Mo de JSON, 0,5-1 s). On la fait au plus une fois par seconde ; entre deux, lecture normale
    # (~6 Ko, ~20 ms) pour que l'IA decide aussi vite que sur Clash Royale.
    rich_every_s = 0.0
    if "nulls_reader" in str(getattr(args, "probe", "") or "") and use_rich:
        # Lecteur externe Null's : la vue riche ne contient pas l'historique d'evenements (quelques Ko),
        # on la lit donc a chaque decision, comme cr_reader sur Clash Royale.
        rich_every_s = 0.0
        print("[NULLS] reader: rich view every frame (abilities, evolutions)", flush=True)
    elif _is_nulls_probe(args) and use_rich:
        # La lecture riche sert surtout aux boutons de capacite (heros / champions). Sans carte a
        # capacite dans le deck, on s'en passe completement ; sinon une fois toutes les 3 s.
        rich_every_s = 3.0 if _deck_ability_cards(raw, owner, ability_specs) else float("inf")
        print("[NULLS] heavy probe read: " + ("every 3 s (ability card in deck)" if rich_every_s == 3.0
              else "off (no ability card in deck)"), flush=True)
    rich_clock = {"last": 0.0}

    def observe():
        nonlocal rich_frames, total_frames
        total_frames += 1
        _t_obs = time.monotonic()
        try:
            return _observe_inner()
        finally:
            timing["obs_ms"] = (time.monotonic() - _t_obs) * 1000.0

    def _observe_inner():
        nonlocal rich_frames, total_frames
        rich_clock["heavy"] = False
        probe.last_rich = None
        if use_rich and (rich_every_s <= 0 or time.monotonic() - rich_clock["last"] >= rich_every_s):
            payload, snap = probe.observe_atomic()
            rich_clock["last"] = time.monotonic()  # compte a partir de la FIN de la lecture
            rich_clock["heavy"] = rich_every_s > 0
            if snap is not None:
                rich_frames += 1
        else:
            payload, snap = probe.observe(), None
        _fill_missing_kinds(payload)
        _sanitize_raw_cards(payload, bundle, unknown_card_map)
        if snap is not None:
            _sanitize_raw_cards(snap, bundle, unknown_card_map)
        return payload, build_observation(
            payload, owner, bundle, args.ruleset_id,
            pending_tracker=pending_tracker,
            event_tracker=event_tracker,
            opponent_tracker=opponent_tracker,
            rich_snapshot=snap,
            effect_catalog=effect_catalog,
            ability_specs=ability_specs,
            revealed_tracker=revealed_tracker,
        )

    first_raw, first = observe()
    tower_troops: dict = {}
    _note_tower_troops(first_raw, tower_troops)
    # The Null's reader gives towers cardId -1, so tower troops are never seen above (Dec 16: null in every match,
    # the model is told every tower is a Princess). Record what the reader does give, to map it from live data.
    try:
        towers_seen = sorted({(int(i.get("owner", -1)), str(i.get("kind")), i.get("dataGlobalId"), i.get("name"),
                               i.get("maxHp"), int(i.get("x", 0)), int(i.get("y", 0)))
                              for i in first_raw.get("objects") or () if _tower_kind(i) is not None}, key=str)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "diagnostic.log").open("a", encoding="utf-8") as fp:
            fp.write(time.strftime("%H:%M:%S") + " [TOWERS] (owner, kind, dataGlobalId, name, maxHp, x, y) "
                     + json.dumps(towers_seen) + "\n")
    except Exception:
        pass
    local_player = next(p for p in first.players if p.owner == owner)
    start_elixir = float(local_player.elixir_exact or 0.0)
    session.start_episode(first, initial_elixir={owner: start_elixir,
                                                 1 - owner: start_elixir})
    (out / "identity.json").write_text(json.dumps({
        "mode": "observe-only" if args.observe_only else "touch", "owner": owner,
        "checkpoint_sha256": loaded.checkpoint_sha256, "geometry": geometry.to_dict(),
        "decks": decks, "start_tick": first.tick, "gate": identity,
        "strict_semantics": not args.allow_unknown_semantics,
        "rich_telemetry": use_rich,
        "async_play": not bool(getattr(args, "sync_confirm", False)),
        "deterministic": not use_sample,
    }, indent=2), "utf-8")
    mode_tag = "observe only" if args.observe_only else ("async tap" if not getattr(args, "sync_confirm", False) else "sync confirm")
    print(f"AI side = {owner} ({mode_tag}, rich={'ON' if rich_frames else 'OFF'}; {owner_how})", flush=True)
    print(f"DECK_ACTIVE = {json.dumps(list(decks[owner]))}", flush=True)
    live = None                               # affichage seulement (fenetre compacte), jamais donne au modele
    try:
        from live_view import LiveView, pretty
        live = LiveView(owner, bundle.card_specs, _elixir_bar_ms)
        live.enemy.start(first.tick, start_elixir)
    except Exception as live_err:
        _diag(out, f"[LIVE] view unavailable: {live_err}")

    decisions = plays = confirmed_plays = failed_plays = 0
    elixir_sum = 0.0
    full_elixir_since: float | None = None
    from defense_assist import DefenseAssist
    _da_mode = getattr(args, "defend_assist", "off")
    _da_v4 = isinstance(session, PolicySessionV4) and not getattr(args, "observe_only", False)
    _da_on = _da_v4 and (_da_mode == "on" or (_da_mode == "ab" and int(getattr(args, "_match_no", 1)) % 2 == 1))
    assist = DefenseAssist(owner) if _da_on else None
    _dea_on = _da_v4 and getattr(args, "defend_every_attack", "off") == "on"
    if _dea_on:
        from defend_every_attack import EveryAttackDefense
        assist, _da_on = EveryAttackDefense(owner), False
        print("[DEFEND] defend every attack ON this match (the normal defense assist is replaced)", flush=True)
    # control matches: same check, never acted on, to count how often it would have stepped in
    assist_shadow = DefenseAssist(owner) if (_da_v4 and not _da_on and not _dea_on) else None
    if assist is None and _da_mode != "ab":
        print("[DEFEND] Defense Assist OFF: the model decides every defense itself"
              + ("" if _da_v4 or _da_mode == "off" else " (this model never uses it)"), flush=True)
    elif _da_v4 and not _dea_on:
        print(f"[DEFEND] defense assist {'ON' if _da_on else 'OFF'} this match"
              + (" (A/B test: on in odd matches, off in even ones)" if _da_mode == "ab" else ""), flush=True)
    last_decided_tick = -1
    first_decision_tick = 90
    foe_tower_diag = {"logged": False}
    ended = False
    end_streak = 0
    crowns = (0, 0)
    last_winner: int | None = None
    sync_confirm = bool(getattr(args, "sync_confirm", False))
    # SF-Net choisit lui-meme ses ticks de decision : il faut lui montrer des trames plus souvent
    target_step_s = getattr(session, "decision_ticks", DECISION_TICKS) * TICK_MS / 1000.0
    pacer = ReadPacer(target_step_s) if hasattr(session, "decision_ticks") else None
    decide_errors: dict[str, int] = {}
    inactive_since: float | None = None  # sonde inactive depuis (tolerance de revalidation)
    with RotatingJsonlWriter(out / "decisions.jsonl") as log:
        while not ended:
            loop_t0 = time.monotonic()
            # Garde-fous de coherence avant le LSTM : horloge monotone, tick >= 90, au moins un Roi present.
            has_king = any(t.tower_kind == "king" for t in first.towers)
            # V4 parity: FirstLight steps its recurrent policy exactly every DECISION_TICKS native ticks.
            # Wall-clock pacing alone landed ~26% of steps one tick late (overlay/screencap run after the sleep).
            tick_locked_early = (
                pacer is None and last_decided_tick >= 0
                and first.tick < last_decided_tick + DECISION_TICKS
            )
            if (
                first.tick < first_decision_tick
                or first.tick <= last_decided_tick
                or tick_locked_early
                or not has_king
            ):
                # lecture a chaque tick : si le tick n'a pas encore change, on relit vite pour ne pas le rater
                time.sleep(0.01 if (tick_locked_early or (pacer is not None and first.tick == last_decided_tick))
                           else 0.05)
                try:
                    first_raw, first = observe()
                except BridgeError:
                    time.sleep(0.15)
                    continue
                ended = bool(first_raw.get("ended"))
                if ended and isinstance(first_raw.get("winner"), int):
                    last_winner = int(first_raw["winner"])
                end_streak = end_streak + 1 if ended else 0
                crowns = first_raw.get("crownsRaw") or (0, 0)
                ended = end_streak >= 3 and (max(crowns) >= 3 or end_streak >= 10)
                continue
            # Verifie live-status toutes les 10 frames pour diviser par 2 les allers-retours TCP.
            _t_ls = time.monotonic()
            if decisions % 10 == 0:
                try:
                    gate.verify_tick(probe.request("live-status"))
                    inactive_since = None
                except BridgeError as error:
                    if "refusing" in str(error):
                        raise  # securite : une sonde qui refuse des commandes arrete tout
                    # sonde qui revalide sa partie (quelques secondes) : on ne coupe qu'apres 20 s
                    if inactive_since is None:
                        inactive_since = time.monotonic()
                        _diag(out, f"[probe] inactive during battle ({error}): waiting")
                    elif time.monotonic() - inactive_since > 20.0:
                        raise
            live_ms = (time.monotonic() - _t_ls) * 1000.0
            record: dict[str, Any] = {"tick": first.tick, "t": time.time(),
                                      "obs_ms": round(timing["obs_ms"], 1)}
            if live_ms >= 50:
                record["live_ms"] = round(live_ms, 1)
            if timing["obs_fail"]:
                record["obs_fail"] = timing["obs_fail"]
                timing["obs_fail"] = 0
            if args.max_decisions and decisions >= args.max_decisions:
                break
            # SF-Net choisit ses ticks : le faire attendre ici le ferait decider sur une trame deja vieille.
            # Le geste precedent est fini (touch.play attend), 20 ms entre deux gestes suffisent.
            gap_ms = 20 if pacer is not None else args.min_play_interval_ms
            wait_ms = gap_ms - (time.monotonic() - touch.last_play) * 1000
            if wait_ms > 0:
                time.sleep(wait_ms / 1000.0)
                # The frame was read before this wait: right after a play (5% of decisions, the follow-up card
                # of a combo) the model decided on a board 50-100 ms old. Decide on the board as it is now.
                try:
                    first_raw, first = observe()
                    record["tick"], record["reread_ms"] = first.tick, round(wait_ms)
                except BridgeError:
                    pass
            me_now = next(p for p in first.players if p.owner == owner)
            if live is not None:
                try:
                    live.update(first_raw)
                except Exception as live_err:
                    _diag(out, f"[LIVE] view stopped: {live_err}")
                    live = None
            elixir_sum += float(me_now.elixir_exact or 0.0)
            eff_el = float(first.action_mask.reasons.get("effective_elixir", 0.0))
            now_mono = time.monotonic()
            if eff_el >= 9.8 and len(first.pending_actions) == 0 and any(first.action_mask.hand_slots):
                if full_elixir_since is None:
                    full_elixir_since = now_mono
            else:
                full_elixir_since = None
            force_act = (
                (not use_stochastic)
                and full_elixir_since is not None
                and (now_mono - full_elixir_since) >= 1.0
            )
            obs_for_model = first
            try:
                if assist is not None:
                    _a = assist.check(first)
                    if _a is not None and not force_act:
                        obs_for_model, force_act = _a.observation, True
                        record["defend_assist"] = _a.describe()
                        print(f"[DEFEND] {_a.describe()}: making the model answer it", flush=True)
                elif assist_shadow is not None:
                    _a = assist_shadow.check(first)
                    if _a is not None:
                        record["defend_would"] = _a.describe()
            except Exception as _da_err:          # the assist must never stop a match
                _diag(out, f"[DEFEND] assist off for this match: {type(_da_err).__name__}: {_da_err}")
                assist = assist_shadow = None
                obs_for_model = first
            try:
                if hasattr(session, "raw"):
                    session.raw = first_raw   # GolemSmash : trame brute (main, deck, parametres de carte)
                if hasattr(session, "rich"):
                    session.rich = getattr(probe, "last_rich", None)
                decision = session.decide(obs_for_model, force_act=force_act)
            except Exception as decide_err:
                msg = f"{type(decide_err).__name__}: {decide_err}"
                _diag(out, f"[WARN] tick {first.tick}: decision skipped ({msg})")
                if decide_errors.get(msg, 0) < 2:
                    import traceback
                    _diag(out, traceback.format_exc(limit=6))
                decide_errors[msg] = decide_errors.get(msg, 0) + 1
                log.write_record({"tick": first.tick, "t": time.time(), "error": msg[:300]})
                last_decided_tick = first.tick
                time.sleep(target_step_s)
                continue
            last_decided_tick = first.tick
            viz_payload = getattr(decision, "viz", None)
            step_slots = {}
            if isinstance(viz_payload, dict):
                try:
                    slots_out = []
                    for s in viz_payload.get("slots", []):
                        cname = s.get("card")
                        if not cname:
                            cid = s.get("card_id")
                            spec = bundle.card_specs.get(int(cid)) if cid else None
                            cname = spec.name if spec is not None else f"Slot {int(s.get('slot', 0)) + 1}"
                        slots_out.append({
                            "slot": int(s.get("slot", 0)),
                            "card": pretty(cname) if live is not None else str(cname),
                            "prob": round(float(s.get("prob", 0.0)), 3),
                            "playable": bool(s.get("playable", False)),
                        })
                    viz_out = {
                        "act_prob": round(float(viz_payload.get("act_prob", 0.0)), 3),
                        "chosen_slot": viz_payload.get("chosen_slot"),
                        "elixir": round(float(me_now.elixir_exact or 0.0), 1),
                        "slots": slots_out,
                    }
                    if live is not None:
                        try:
                            viz_out["live"] = live.snapshot(first_raw, first, timing["obs_ms"] + decision.inference_ms)
                        except Exception as live_err:
                            _diag(out, f"[LIVE] view stopped: {live_err}")
                            live = None
                    print(f"AI_VIZ = {json.dumps(viz_out)}", flush=True)
                    step_slots = {s_["slot"]: s_ for s_ in slots_out}
                except Exception:
                    pass
            if force_act:
                record["force_act"] = True
                full_elixir_since = None
            decisions += 1
            record["inference_ms"] = round(decision.inference_ms, 1)
            record["elixir"] = round(float(me_now.elixir_exact or 0.0), 2)
            record["effective_elixir"] = round(float(first.action_mask.reasons.get("effective_elixir", 0.0)), 2)
            record["pending"] = len(first.pending_actions)
            record.update(_defense_snapshot(first, owner))
            foe_towers = sum(1 for t in first.towers if t.owner != owner)
            record["foe_towers"] = foe_towers
            if foe_towers == 0 and not foe_tower_diag["logged"]:
                # Diagnostic: the model is seeing no enemy tower at all.  Dump every enemy object that
                # could be one (no card id, or tower-like kind/position) with the fields the classifiers use.
                foe_tower_diag["logged"] = True
                cands = [
                    {k: o.get(k) for k in ("kind", "cardId", "objectIndex", "dataGlobalId", "x", "y", "hp",
                                           "maxHp", "owner", "nativeObjectId")}
                    for o in first_raw.get("objects") or ()
                    if int(o.get("owner", -1)) != owner
                    and (int(o.get("cardId", 0) or 0) == -1 or str(o.get("kind", "")).startswith("tower")
                         or (o.get("maxHp") or 0) >= 2000)
                ]
                _diag(out, f"[TOWERS] tick {first.tick}: observation has NO enemy tower; "
                           f"enemy tower-like raw objects: {json.dumps(cands)[:3000]}")
            try:
                _viz = getattr(decision, "viz", None) or {}
                if _viz.get("act_prob") is not None:
                    record["p_play"] = round(float(_viz["act_prob"]), 3)
                if _viz.get("ability_prob") is not None:
                    record["p_ability"] = round(float(_viz["ability_prob"]), 3)
                if _viz.get("ability_prob_native") is not None:
                    record["p_ability_native"] = round(float(_viz["ability_prob_native"]), 4)
                for _k in ("ab_seen", "ab_legal", "ab_sources"):
                    if _viz.get(_k) is not None:
                        record[_k] = int(_viz[_k])
            except Exception:
                pass
            record["actions"] = []
            played_in_step = 0
            _t_touch = time.monotonic()
            touch.emote_finish()                 # an emote menu opened last step: send it before any play
            for action in decision.decoded.actions:
                entry: dict[str, Any] = {"kind": str(action.kind)}
                if action.hand_slot is not None:
                    entry["hand_slot"] = int(action.hand_slot)
                if action.target_grid is not None:
                    entry["cell"] = [int(action.target_grid[0]), int(action.target_grid[1])]
                if action.kind == ActionKind.PLAY_CARD and action.hand_slot is not None \
                        and action.target_grid is not None:
                    # The model times each command: execute_offset_ticks (0..4 = 0..200 ms after this frame,
                    # e.g. "when the elixir is there"). Tap then, not as soon as inference returns.
                    _offs = max(0, min(8, int(getattr(action, "execute_offset_ticks", 0) or 0)))
                    _wait = loop_t0 + _offs * TICK_MS / 1000.0 - time.monotonic()
                    if played_in_step > 0:
                        _wait = max(_wait, 0.06)     # two taps never on top of each other
                    if _wait > 0:
                        time.sleep(_wait)
                    entry["execute_offset_ms"] = _offs * TICK_MS
                    _sub = getattr(action, "subcell_offset", None)
                    _exec_tick = int(first.tick) + _offs
                    col, row = action.target_grid
                    _sl = step_slots.get(int(action.hand_slot))
                    _gname = str(_sl["card"]) if _sl and _sl.get("card") else f"card in slot {int(action.hand_slot) + 1}"
                    if not _tile_is_legal(first, int(action.hand_slot), int(col), int(row)):
                        # The game would refuse it (e.g. a troop past the river with both enemy towers up):
                        # the card would only be dragged there and snap back. Skip the tap.
                        print(f"[GUARD] not played: {_gname} -> tile ({int(col)}, {int(row)}) is not a legal tile "
                              "for this card right now", flush=True)
                        entry["blocked"] = "illegal_tile"
                        record["actions"].append(entry)
                        continue
                    touch.play_label = ({"name": str(_sl["card"]), "prob": float(_sl["prob"])}
                                        if _sl and LINES_FLAG.exists() else None)
                    if sync_confirm:
                        t_rec, _ = execute_and_confirm_play(
                            probe=probe, touch=touch, pending_tracker=pending_tracker,
                            raw_before=first_raw, owner=owner,
                            hand_slot=int(action.hand_slot), col=int(col), row=int(row),
                            confirm_window_ms=args.confirm_window_ms, offset=_sub, execute_tick=_exec_tick,
                        )
                        if t_rec.get("confirmed") is True:
                            confirmed_plays += 1
                        elif t_rec.get("confirmed") is False:
                            failed_plays += 1
                    else:
                        t_rec = execute_async_play(
                            touch=touch, pending_tracker=pending_tracker,
                            raw_before=first_raw, owner=owner,
                            hand_slot=int(action.hand_slot), col=int(col), row=int(row),
                            offset=_sub, execute_tick=_exec_tick,
                        )
                    entry["touches"] = t_rec
                    plays += 1
                    played_in_step += 1
                    _cname = str(_sl["card"]) if _sl and _sl.get("card") else f"card in slot {int(action.hand_slot) + 1}"
                    _sub_txt = (f" {float(_sub[0]):+.2f}/{float(_sub[1]):+.2f}" if _sub is not None
                                and hasattr(_sub, "__len__") and len(_sub) == 2 else "")
                    print(f"Played {_cname} (slot {int(action.hand_slot) + 1}) -> tile ({int(col)}, {int(row)}){_sub_txt}"
                          f" at +{_offs * TICK_MS} ms", flush=True)
                    if side_check["open"]:
                        side_check["pending"].append((time.monotonic(), first_raw, int(action.hand_slot)))
                elif action.kind == ActionKind.ACTIVATE_ABILITY:
                    _offs = max(0, min(8, int(getattr(action, "execute_offset_ticks", 0) or 0)))
                    _wait = loop_t0 + _offs * TICK_MS / 1000.0 - time.monotonic()
                    if played_in_step > 0:
                        _wait = max(_wait, 0.06)
                    if _wait > 0:
                        time.sleep(_wait)
                    ab_slot, ab_srcs = _ability_button(first, owner, action.source_entity, ability_specs, touch, first_raw)
                    t_rec = touch.activate_ability(source_entity=action.source_entity,
                                                   slot=max(1, min(2, ab_slot)))
                    if action.source_entity is not None:
                        pending_tracker.block_ability(int(action.source_entity))
                    _diag(out, f"ABILITY used: source {action.source_entity} -> button {ab_slot} "
                               f"({'right' if ab_slot == 1 else 'left'}) tapped at {t_rec.get('ability')} | abilities on board (source:card) {ab_srcs}")
                    entry["touches"] = t_rec
                    plays += 1
                    played_in_step += 1
                record["actions"].append(entry)
            if _presel_on and not args.observe_only:
                try:
                    _preselect_step(touch, pending_tracker, presel, viz_payload, first_raw, owner,
                                    float(getattr(args, "preselect_threshold", 0.33)), played_in_step > 0)
                except Exception as presel_err:
                    _diag(out, f"[SELECT] skipped: {presel_err}")
            if emote_engine is not None and not played_in_step:
                try:
                    _emote_step(emote_engine, emote_button, touch, first, first_raw, owner, viz_payload,
                                pending_tracker, record)
                except Exception as emote_err:
                    _diag(out, f"[EMOTE] skipped: {emote_err}")
            if played_in_step:
                record["touch_ms"] = round((time.monotonic() - _t_touch) * 1000.0, 1)
            step_s = time.monotonic() - loop_t0
            if step_s >= 1.0:
                _diag(out, f"[SLOW] step {step_s:.1f}s | probe read {record['obs_ms']:.0f} ms | "
                      f"live-status {live_ms:.0f} ms | decision {decision.inference_ms:.0f} ms | "
                      f"touches {record.get('touch_ms', 0):.0f} ms")
            log.write_record(record)
            if pacer is not None:
                rem_s = pacer.wait_s(time.monotonic())
            else:
                # wake ~1 tick early; the tick lock above then re-reads every 10 ms until last + DECISION_TICKS
                rem_s = target_step_s - (time.monotonic() - loop_t0) - TICK_MS / 1000.0
            if rem_s > 0:
                time.sleep(rem_s)
            try:
                first_raw, first = observe()
            except BridgeError as obs_err:
                timing["obs_fail"] += 1
                _diag(out, f"[SLOW] probe read failed after {timing['obs_ms']:.0f} ms: {obs_err}")
                time.sleep(0.2)
                continue
            # Null's : la lecture riche planifiee (toutes les 3 s, deck avec heros/champion) est lente par
            # nature (7-8 Mo) ; on ne la signale que si elle depasse 1,6 s.
            slow_limit = 1600 if rich_clock.get("heavy") else 1000
            if timing["obs_ms"] >= slow_limit:
                detail = list(getattr(probe, "atomic_attempts", []) or [])
                if not use_rich or detail != getattr(probe, "attempts", []):
                    detail += list(getattr(probe, "attempts", []) or [])
                _diag(out, f"[SLOW] probe read {timing['obs_ms']:.0f} ms (tick {first.tick}): {' | '.join(detail)}")
            _write_overlay(first, owner, unknown_card_map, first_raw)
            if len(tower_troops) < 2:
                _note_tower_troops(first_raw, tower_troops)
            if side_check["open"] and not args.observe_only                     and time.monotonic() - side_check.get("last_screen", 0.0) > 1.0:
                side_check["last_screen"] = time.monotonic()
                shown = _screen_elixir(touch)
                el = {int(p_["owner"]): float(p_.get("elixir") or 0.0) for p_ in first_raw.get("players") or ()}
                if shown is not None and len(el) == 2 and abs(el[0] - el[1]) >= 1.5:
                    # la barre avance par elixir entier : on compare a la partie entiere
                    guess = 0 if abs(shown - int(el[0])) < abs(shown - int(el[1])) else 1
                    votes = side_check.setdefault("votes", [])
                    votes.append(guess)
                    if len(votes) >= 2 and votes[-1] == votes[-2]:
                        acc = _player(first_raw, guess).get("accountId")
                        if acc is not None:
                            _remember_account(int(acc))
                        if guess == owner:
                            side_check["open"] = False
                            _diag(out, f"[SIDE] confirmed by the elixir bar: the AI is side {owner} (account remembered)")
                        else:
                            _diag(out, f"[SIDE] wrong side: the elixir bar shows {shown:.1f}, side {guess} has "
                                       f"{el[guess]:.1f}. Switching the AI to side {guess} (account remembered).")
                            raise BridgeError(SIDE_SWITCH)
            if side_check["open"] and side_check["pending"]:
                now = time.monotonic()
                keep = []
                for (t_play, raw_before, slot) in side_check["pending"]:
                    if now - t_play < 0.6:
                        keep.append((t_play, raw_before, slot))
                        continue
                    ev = _side_evidence(raw_before, first_raw, owner, slot) if now - t_play < 4.0 else 0
                    if ev > 0:
                        acc = _player(first_raw, owner).get("accountId")
                        if acc is not None:
                            _remember_account(int(acc))
                        side_check["open"] = False
                        _diag(out, f"[SIDE] confirmed: the AI is side {owner} (account remembered)")
                        break
                    if ev < 0:
                        # One sign is not enough: the opponent can play from the same hand slot number before
                        # our own card registers (3 false switches in 150 matches, each confirmed side 0 seconds
                        # later). Switch on the second sign only; the elixir bar check needs two reads as well.
                        side_check["strikes"] = side_check.get("strikes", 0) + 1
                        if side_check["strikes"] < 2:
                            _diag(out, f"[SIDE] doubtful: a card left side {1 - owner}'s slot {slot}, not ours. "
                                       f"Waiting for a second sign before switching.")
                            continue
                        acc = _player(first_raw, 1 - owner).get("accountId")
                        if acc is not None:
                            _remember_account(int(acc))
                        _diag(out, f"[SIDE] wrong side: cards came from side {1 - owner} twice. "
                                   f"Switching the AI to side {1 - owner} (account remembered).")
                        raise BridgeError(SIDE_SWITCH)
                    if now - t_play < 4.0:
                        keep.append((t_play, raw_before, slot))
                side_check["pending"] = keep
            ended = bool(first_raw.get("ended"))
            if ended and isinstance(first_raw.get("winner"), int):
                last_winner = int(first_raw["winner"])
            end_streak = end_streak + 1 if ended else 0
            crowns = first_raw.get("crownsRaw") or (0, 0)
            ended = end_streak >= 3 and (max(crowns) >= 3 or end_streak >= 10)

    session.end_episode()
    _pl = pending_tracker.place_log
    if _pl:
        try:                                   # a measurement must never stop a match
            import statistics as _st
            _dx = [abs(r["dx_tiles"]) for r in _pl]
            _dy = [abs(r["dy_tiles"]) for r in _pl]
            _lt = [int(r["late_ticks"]) for r in _pl]
            _off = sum(1 for a, b in zip(_dx, _dy) if a >= 0.5 or b >= 0.5)
            _diag(out, f"[PLACE] {len(_pl)} landings: median miss {_st.median(_dx):.2f} x / {_st.median(_dy):.2f} y tiles, "
                       f"{_off} landed half a tile or more off; landing vs due: median {_st.median(_lt):+.1f} ticks "
                       f"(min {min(_lt):+d}, max {max(_lt):+d}; 1 tick = 50 ms)")
            (out / "placements.json").write_text(json.dumps(_pl), "utf-8")
        except Exception as place_err:
            _diag(out, f"[PLACE] summary skipped: {place_err}")
    if not sync_confirm:
        confirmed_plays = pending_tracker.confirmed_count
        failed_plays = pending_tracker.expired_count
    won = (last_winner == owner) if last_winner is not None else None
    result = {
        "terminated": ended, "won": won, "winner": last_winner, "owner": owner,
        "checkpoint": Path(args.checkpoint).name,
        "checkpoint_sha256": loaded.checkpoint_sha256,
        "deck": list(decks[owner]),
        "deck_forms": list(deck_forms[owner]),
        "deck_params": own_deck_params,
        "game": "nulls" if _is_nulls_probe(args) else "cr",
        "mode": battle_info.get("mode_name"),
        "battle_refs": battle_info.get("refs") or battle_info.get("error"),
        "decisions": decisions, "plays": plays,
        "confirmed_plays": confirmed_plays, "failed_plays": failed_plays,
        "avg_elixir": round(elixir_sum / max(1, decisions), 2),
        "rich_frames": rich_frames, "total_frames": total_frames,
        "opponent_cards_observed": list(opponent_tracker.observed),
        "opponent_deck": opponent_deck,
        "tower_troop": tower_troops.get(owner), "opponent_tower_troop": tower_troops.get(1 - owner),
        "final_tick": first.tick, "touches": len(touch.log),
        "crowns": [int(crowns[owner]), int(crowns[1 - owner])],
        "attestation_digest": identity["attestation"].get("attestation_digest"),
        "bridge_rev": BRIDGE_REV,
        "preselect": bool(_presel_on),
        "defend_assist": bool(_da_on), "defend_every_attack": bool(_dea_on),
        "defend_forced": assist.forced if assist is not None else 0,
        "defend_would_have": assist_shadow.forced if assist_shadow is not None else None,
        "defend_skipped": (assist or assist_shadow).skipped if (assist or assist_shadow) is not None else {},
        "emote_mode": getattr(args, "emotes", "off"),
        "emotes_sent": (len(emote_engine.sent) if emote_engine is not None else 0),
    }
    if _pl and all(isinstance(r.get("late_ticks"), int) for r in _pl):
        result["placement"] = {"landings": len(_pl),
                               "off_half_tile": sum(1 for r in _pl if abs(r["dx_tiles"]) >= 0.5 or abs(r["dy_tiles"]) >= 0.5),
                               "late_median_ticks": int(sorted(r["late_ticks"] for r in _pl)[len(_pl) // 2])}
    (out / "result.json").write_text(json.dumps(result, indent=2), "utf-8")
    try:
        from defense_report import write_report
        text = write_report(out)
        if text:
            _diag(out, text)
    except Exception as error:
        print(f"[MATCH REPORT] failed: {error}", flush=True)
    print(json.dumps(result), flush=True)
    return result


def run(args: argparse.Namespace) -> dict:
    import torch
    from native_runner.training.v4.factory import production_semantic_bundle
    from native_runner.training.v4.policy_session import load_policy_v4

    if str(args.device).lower() == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    elif str(args.device).lower().startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but PyTorch has no CUDA support -> falling back to cpu", flush=True)
        args.device = "cpu"

    probe = Probe(args.host, args.port)
    if _is_nulls_probe(args) and args.libg_build_id == EXPECTED_LIBG_BUILD_ID:
        args.libg_build_id = NULLS_LIBG_BUILD_ID    # was compared with 15.535's ID: a false warning every start
    gate = Gate(probe, Path(args.probe), args.libg_build_id, strict=not args.no_strict_gate)
    identity = gate.verify_start()
    print(f"probe attested: {identity['attestation'].get('libg_build_id')} (device={args.device})", flush=True)

    from cr_rl_adapter import is_cr_rl_checkpoint, load_cr_rl_checkpoint
    from golemsmash_adapter import is_golemsmash_checkpoint, load_golemsmash
    from royalefish_adapter import FRIENDLY_ONLY_NOTE, is_royalefish_checkpoint, load_royalefish
    from kata_adapter import is_kata_checkpoint, load_kata
    from planc_adapter import is_planc_checkpoint, load_planc
    if is_kata_checkpoint(args.checkpoint):      # .npz: read without pickle, hash checked
        loaded = load_kata(args.checkpoint, device="cpu")
        print(f"[MODEL] CR-Kata-v2 gate_sharp, sha256 {loaded.checkpoint_sha256[:12]}: mirrors the match in its own "
              "simulator to decide (runs on CPU)", flush=True)
    elif is_planc_checkpoint(args.checkpoint):   # first: tensor-only load, before any other format check
        loaded = load_planc(args.checkpoint, device=args.device)
        print(f"[MODEL] Plan C (Entity V2, step {loaded.step:,}) sha256 {loaded.checkpoint_sha256[:12]}: plays when its "
              "own play chance says so (the author's timing), then its best card and the game's best legal tile "
              "(the Mode switch does not apply)", flush=True)
    elif is_royalefish_checkpoint(args.checkpoint):
        loaded = load_royalefish(args.checkpoint, device=args.device)
        # The RoyaleFish author forbids ladder / ranked / online use: never start a battle with this model.
        args.auto_ui = False
        print(f"[ROYALEFISH] {FRIENDLY_ONLY_NOTE} Battle / Play Again taps are off: start each friendly battle "
              "yourself, the AI plays it.", flush=True)
    elif is_golemsmash_checkpoint(args.checkpoint):
        loaded = load_golemsmash(args.checkpoint, device=args.device)
    elif is_cr_rl_checkpoint(args.checkpoint):
        loaded = load_cr_rl_checkpoint(args.checkpoint, device=args.device)
    else:
        loaded = load_policy_v4(args.checkpoint, device=args.device)
        _m = getattr(loaded, "model", None)
        if _m is not None and getattr(_m, "_inference_delay_offset_max_ms", 0) is None \
                and getattr(_m, "delay_policy", "") == "sample":
            # Fine-tuned exports (e.g. Phase D) can lose the checkpoint's inference settings: use the ones the
            # Everlight base ships with (play at the first affordable 0-200 ms bin).
            _m.set_inference_delay_offset_max_ms(200)
            _m.set_delay_policy("earliest")
            print("[MODEL] no inference timing in checkpoint: using Everlight's (earliest, max 200 ms)", flush=True)
    bundle = production_semantic_bundle()
    resolution = args.resolution or (None if args.observe_only else detect_resolution(args.adb, args.serial))
    geometry = Geometry.from_profile(args.geometry_profile, resolution, mirror_x=args.mirror_x)
    if resolution and resolution != f"{geometry.width}x{geometry.height}":
        print(f"WARNING screen is {resolution} but Kylmaro AI is calibrated for {geometry.width}x{geometry.height}: "
              "taps will miss. Set MuMu to 900x2000, 1080x2400 or 720x1600.", flush=True)
    if _is_nulls_probe(args):
        # Null's Royale : la derniere ligne (derriere le Roi) est plus haute a l'ecran ; a -35 px le toucher
        # tombait sur la cloture / le badge de niveau et la carte n'etait jamais posee (capture 900x2000).
        # Left/right stay on the measured tap edges (16..884 px on 900x2000): the arena_left/right fallback
        # (40..860) squeezed the outer columns half a tile inwards, onto the tile border.
        # row_shift -1: measured over 43 matches (1,161 landings), every troop landed exactly one tile nearer
        # its own King than asked, on both sides, except on the back row where the game cannot go further.
        # One row up puts the back row at y=1431 on 900x2000, the value proven to work above.
        geometry = dataclasses.replace(geometry, bottom_margin=70.0 * geometry.height / 2000.0,
                                       tap_top=None, tap_bottom=None, row_shift=-1.0)
    touch = Touch(args.adb, args.serial, geometry, dry_run=args.observe_only)
    automator = MatchAutomator(touch, geometry, max_gem_restarts=args.max_gem_restarts, probe=probe,
                               loss_limit=getattr(args, "stop_after_losses", 3))

    results: list[dict] = []
    total_matches = max(1, int(args.loop_matches))
    base_dir = args.artifact_dir or (HERE / "runs" / time.strftime("%Y-%m-%d_%Hh%Mm%Ss"))
    _tee_stdout(Path(base_dir) / "bridge.log")
    failures = 0
    if args.auto_ui and not args.observe_only and total_matches > 1 and not automator._in_battle()             and automator._screen_kind() == "result":
        # Light lance pendant que l'ecran de fin (Rejouer / OK) est affiche : rien ne demarrerait sinon.
        print("[AUTO-UI] End screen at start: tapping Play Again", flush=True)
        automator.start_next_match(last_won=None)
    elif args.auto_ui and not args.observe_only and not automator._in_battle():
        print("[AUTO-UI] Not in a battle at start: going to Battle...", flush=True)
        automator.recover_and_battle(90.0)
    try:
        for match_idx in range(total_matches):
            match_dir = base_dir if total_matches == 1 else (base_dir / f"match_{match_idx + 1:02d}")
            print(f"MATCH {match_idx + 1}/{total_matches}", flush=True)
            args._match_no = match_idx + 1
            try:
                res = None
                for _side_try in range(2):
                    try:
                        res = run_single_match(
                            args, probe=probe, gate=gate, identity=identity,
                            loaded=loaded, bundle=bundle, geometry=geometry, touch=touch, out=match_dir,
                        )
                        break
                    except BridgeError as side_err:
                        if str(side_err) != SIDE_SWITCH or _side_try == 1:
                            raise
                        print("[SIDE] restarting this match on the other side...", flush=True)
                failures = 0
            except BridgeError as error:
                # Une partie illisible (sonde coupee, ecran inattendu) ne doit pas arreter toute la serie.
                failures += 1
                print(f"MATCH {match_idx + 1} interrupted: {error}", flush=True)
                if failures >= 3 or total_matches == 1:
                    raise
                res = {"terminated": False, "won": None, "error": str(error)}
            results.append(res)
            if match_idx + 1 < total_matches and args.auto_ui and not args.observe_only:
                pad = getattr(args, "play_again_delay", None)
                if pad:
                    import random
                    lo, hi = sorted((max(0.0, float(pad[0])), max(0.0, float(pad[1]))))
                    automator.dismiss_result_screen(delay_s=random.uniform(lo, hi))
                else:
                    automator.dismiss_result_screen()
                if not automator.start_next_match(last_won=res.get("won")):
                    break
                # Rejouer peut ne pas prendre (popup, animation, ami qui n'a pas encore accepte) : on retente.
                if not automator.ensure_battle():
                    print("AUTO STOP: could not start a new battle after 4 tries "
                          f"({match_idx + 1}/{total_matches} matches played)", flush=True)
                    break
    finally:
        touch.close()

    return results[-1] if len(results) == 1 else {"matches": results}


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except BridgeError as error:
        print("STOP:", error, file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        return 130
    except BaseException as error:              # any crash: write it where the run's log will keep it
        if isinstance(error, SystemExit):
            raise
        import traceback
        print("CRASH: the bridge stopped on an error\n" + traceback.format_exc(), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
