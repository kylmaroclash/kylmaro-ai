"""Kylmaro AI: shared helpers. Finds MuMu and the game, starts the read-only game reader, and knows every model
(its best deck, how good it is, and who made it).

Based on Light Probe by axiomgitt (MIT, see licenses/Light-Probe-MIT.txt).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

try:
    import winsound
    _HAS_WINSOUND = True
except Exception:
    _HAS_WINSOUND = False

VERSION = "1.0.0"
AGENT_DIR = Path(__file__).resolve().parent
APP_ROOT = AGENT_DIR.parent
MODELS_DIR = APP_ROOT / "models"
RUNS_DIR = AGENT_DIR / "runs"
BRIDGE_SCRIPT = AGENT_DIR / "kylmaro_bridge.py"
PREFS_PATH = AGENT_DIR / "launcher_prefs.json"
PYTHON_ROOT = str(APP_ROOT)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def _find_python() -> Path:
    """The Python the AI runs on: the one the installer put in python/, a .venv made by install.bat, or this one."""
    for p in (APP_ROOT / "python" / "python.exe", APP_ROOT / ".venv" / "Scripts" / "python.exe"):
        if p.is_file():
            return p
    return Path(sys.executable)


PYTHON_EXE = _find_python()


def _find_mumu() -> Path | None:
    """MuMu's program folder (the one with adb.exe), wherever it was installed. KYLMARO_ADB overrides it."""
    roots: list[Path] = []
    try:
        import winreg
        base = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
        for hive, view in ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY), (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY),
                           (winreg.HKEY_CURRENT_USER, 0)):
            try:
                with winreg.OpenKey(hive, base, 0, winreg.KEY_READ | view) as k:
                    for i in range(winreg.QueryInfoKey(k)[0]):
                        name = winreg.EnumKey(k, i)
                        if "mumu" not in name.lower():
                            continue
                        with winreg.OpenKey(k, name) as sub:
                            try:
                                roots.append(Path(str(winreg.QueryValueEx(sub, "InstallLocation")[0]).strip('"')))
                            except OSError:
                                pass
            except OSError:
                continue
    except ImportError:
        pass
    for env in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        if os.environ.get(env):
            roots += [Path(os.environ[env]) / "Netease" / n for n in ("MuMuPlayer", "MuMuPlayerGlobal-12.0", "MuMuPlayer-12.0", "MuMu Player 12")]
    for r in roots:
        for d in (r / "nx_main", r / "shell", r):
            if (d / "adb.exe").is_file():
                return d
    return None


MUMU_DIR = _find_mumu()
ADB_EXE = Path(os.environ.get("KYLMARO_ADB") or (MUMU_DIR or Path(r"C:\Program Files\Netease\MuMuPlayer\nx_main")) / "adb.exe")
os.environ.setdefault("KYLMARO_ADB", str(ADB_EXE))      # the bridge uses the same one
DEFAULT_ADB_SERIAL = "127.0.0.1:16384"                  # MuMu's first instance
PROBE_HOST = "127.0.0.1"
DEFAULT_PROBE_PORT = 26789


def running_instances() -> list[tuple[str, str]]:
    """[(name, "127.0.0.1:port")] of the MuMu instances that are running now (asks MuMu's own manager, changes nothing)."""
    exe = ADB_EXE.with_name("MuMuManager.exe")
    if not exe.is_file():
        return []
    try:
        r = subprocess.run([str(exe), "info", "-v", "all"], capture_output=True, timeout=8, creationflags=CREATE_NO_WINDOW)
        return parse_instances(r.stdout.decode("utf-8", "replace"))
    except Exception:
        return []


def parse_instances(text: str) -> list[tuple[str, str]]:
    data = json.loads(text)
    items = [data] if "index" in data else list(data.values())
    return [(str(i.get("name") or i.get("index")), f"{i.get('adb_host_ip') or '127.0.0.1'}:{int(i['adb_port'])}")
            for i in items if isinstance(i, dict) and i.get("is_android_started") and i.get("adb_port")]


BRIDGE_ALL = "All bridges"
BRIDGE_LIGHT_V4 = "FirstLight V4 (PolicySessionV4)"
BRIDGE_CR_RL = "cr-rl-public (Net)"
BRIDGE_PLANC = "Plan C Entity V2 (PlanCSession)"
BRIDGE_GOLEMSMASH = "GolemSmash (ONNX)"
BRIDGE_ROYALEFISH = "RoyaleFish 12M (friendly only)"
BRIDGE_KATA = "CR-Kata-v2 (KataSession)"

GAME_CR = "Clash Royale"
GAME_NULLS = "Null's Royale"
NULLS_PACKAGE = "nullsroyale.rel.free"
NULLS_READER_PATH = APP_ROOT / "probe" / "out" / "nulls_reader"
NULLS_READER_DEVICE_PORT = 26791

DECK_AUTO = "Auto (match model)"
DECK_GRAVEYARD = "Graveyard"
DECK_ANY = "Any / Custom"
GRAVEYARD_CID = 28000010


def detect_checkpoint_bridge(path: Path) -> str:
    """Which kind of model a file is (reads only its header, < 5 ms)."""
    if Path(path).suffix.lower() == ".onnx":
        return BRIDGE_GOLEMSMASH
    if Path(path).suffix.lower() == ".npz":
        return BRIDGE_KATA
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                if name.endswith("data.pkl"):
                    blob = zf.read(name)
                    if b"net.mem_slot.weight" in blob and b"tau" in blob and b"net.cls" in blob:
                        return BRIDGE_ROYALEFISH
                    if b"ent_uid.weight" in blob and b"dynamic_combat" in blob:
                        return BRIDGE_PLANC
                    if b"noop_bias" in blob and b"unit_emb.weight" in blob:
                        return BRIDGE_CR_RL
                    break
    except Exception:
        pass
    return BRIDGE_LIGHT_V4


def bridge_meta(bridge: str) -> tuple[str, str, str]:
    """Return (short_tag, session class, color) for a bridge."""
    return {
        BRIDGE_PLANC: ("Plan C", "PlanCSession", "#8b6cff"),
        BRIDGE_CR_RL: ("cr-rl", "CrRlSession", "#8b6cff"),
        BRIDGE_GOLEMSMASH: ("GolemSmash", "GolemSmashSession", "#fbbf24"),
        BRIDGE_ROYALEFISH: ("RoyaleFish", "RoyaleFishSession", "#ff8ba0"),
        BRIDGE_KATA: ("CR-Kata", "KataSession", "#3ee08f"),
    }.get(bridge, ("FirstLight V4", "PolicySessionV4", "#3fe0ff"))


def expected_deck_for_model(name: str, bridge: str) -> tuple[str, set[int]]:
    """Return (archetype label, required card_ids) for a model checkpoint."""
    low = name.lower()
    if "kylmaro-planc" in low:
        return "Evo Furnace / Hero E-Wiz", set()
    if "graveyard" in low:
        return "Graveyard", {GRAVEYARD_CID}
    if bridge == BRIDGE_CR_RL:
        return "General / Meta", set()
    if bridge == BRIDGE_GOLEMSMASH:
        return "Golem (any deck)", set()
    if bridge == BRIDGE_ROYALEFISH:
        return "Minion Giant 2.8 Lightning", set()
    return "General", set()


# What each model is best at (shown in its own box in the app). Part of the file name, lower case -> text.
BEST_DECKS = (
    ("v15-general-migrated", "Good at all decks, but really good at bridge spam decks"),
    ("kylmaro-planc", "Evo Furnace / Hero E-Wiz (its trained deck)"),
    ("planc-entityv2", "Graveyard Poison (its author's main deck)"),
    ("golemsmash", "Golem decks"),
)


# The exact 8 cards shown under it: ((card id, form), ...), form 1 = evo, 2 = hero.
_FURNACE = ((27000010, 1), (26000042, 2), (26000036, 1), (26000046, 0), (26000035, 0), (28000001, 0), (28000016, 0), (26000020, 0))
BEST_DECK_CARDS = (
    ("v15-general-migrated", _FURNACE),        # its most played deck on Null's
    ("kylmaro-planc", _FURNACE),               # trained on it
    ("planc-entityv2", ((28000010, 0), (26000015, 1), (26000000, 1), (27000009, 2), (26000023, 0), (28000009, 0),
                        (28000012, 0), (28000015, 0))),                     # cr_ai/configs/deck_graveyard.yaml
    ("golemsmash", ((26000009, 0), (26000048, 0), (26000013, 0), (26000018, 2), (26000035, 0), (26000043, 0),
                    (28000001, 0), (28000008, 0))),                         # v2: 10-0 live with it
    ("minion-giant-28", ((27000000, 1), (26000049, 1), (26000023, 2), (26000000, 0), (26000107, 0), (28000015, 0),
                         (28000007, 0), (26000010, 0))),                    # its .deck.json
)


# How good each model is, in Kylmaro's own experience. Part of the file name, lower case -> text.
MODEL_NOTES = (
    ("minion-giant-28", "Worse model by far. I might have set something wrong on this model."),
    ("v15-general-migrated", "1st / 2nd best model. Really close with Kylmaro-PlanC-u280: same skill, play both."),
    ("kylmaro-planc", "Tends to defend better, slightly better than FirstLight (v15). Got top 10 on Null's Royale, probably top 1k "
                      "or slightly better on real Clash Royale. Does the little things that matter."),
    ("planc-entityv2", "3rd best model. Really good with the Graveyard deck, but that deck isn't really meta."),
    ("golemsmash", "Good for mid-ladder and the ranked steps. Not that good into UC, though."),
    ("cr-kata", "Use Deterministic: 12 wins of 20 vs v15 offline (Hybrid: 7 of 20). Won its only 2 live matches."),
)


# Who made each model. Shown in the app next to how good it is, and in CREDITS.md. Keep these when you share the models.
_PLANC = ("Superbaaaaber", "https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need", "MIT")
MODEL_CREATORS = (
    ("v15-general", "Jaasssoooonnnnn and the FirstLight CR contributors", "https://github.com/Jaasssoooonnnnn/FirstLight_CR", "Apache-2.0",
     "Card data moved to game version 16.635 for Kylmaro AI."),
    ("kylmaro-planc", *_PLANC, "Trained further by Kylmaro on the Furnace deck."),
    ("planc-entityv2", *_PLANC, ""),
    ("golemsmash", "willyy5", "https://huggingface.co/willyy5/GolemSmash", "MIT", ""),
    ("minion-giant-28", "fabiospalla9-tech and the RoyaleFish contributors", "https://github.com/fabiospalla9-tech/RoyaleFish", "Apache-2.0", ""),
    ("cr-kata", "chen-006", "https://github.com/chen-006/CR-Kata-v2", "MIT", ""),
)


def model_creator(name: str) -> dict:
    """{"by", "url", "license", "extra"} of a model's original creator ("" values for a model we don't know)."""
    low = name.lower()
    for part, by, url, lic, extra in MODEL_CREATORS:
        if part in low:
            return {"by": by, "url": url, "license": lic, "extra": extra}
    return {"by": "", "url": "", "license": "", "extra": ""}


def model_note(name: str) -> str:
    low = name.lower()
    return next((text for part, text in MODEL_NOTES if part in low), "")


def mode_note(bridge: str) -> str:
    """What the Mode buttons do for this model (shown under them)."""
    if bridge == BRIDGE_PLANC:
        return ("This model: the Mode buttons do nothing. Its timing is always partly random (its author's setting); "
                "the card and the tile are always its best ones.")
    if bridge == BRIDGE_GOLEMSMASH:
        return ("This model: pick Hybrid, its author's setting (how it won its live matches). Deterministic = no dice, "
                "not tested in real matches yet.")
    if bridge in (BRIDGE_KATA, BRIDGE_ROYALEFISH):
        return ("This model: all three work. Deterministic = no dice. Hybrid = its author's setting, how it always played "
                "before. Stochastic = more random.")
    return "This model: all three work. Deterministic = no dice."


def best_deck_cards(name: str) -> tuple:
    low = name.lower()
    return next((cards for part, cards in BEST_DECK_CARDS if part in low), ())


def best_deck_for_model(name: str, trained_deck: str | None = None) -> str:
    """The model's best deck. A model nothing specific is known about is a general one."""
    low = name.lower()
    for part, text in BEST_DECKS:
        if part in low:
            return text
    return trained_deck or "Decent at all decks"


def _probe_cmd_json(port: int, cmd: str, timeout: float = 1.5) -> dict | None:
    try:
        with socket.create_connection((PROBE_HOST, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall((cmd + "\n").encode("utf-8"))
            data = b""
            while b"\n" not in data:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        if not data:
            return None
        return json.loads(data.decode("utf-8", errors="replace").splitlines()[0])
    except Exception:
        return None


def probe_attest_ok(
    port: int = DEFAULT_PROBE_PORT, timeout: float = 1.5, target_game: str = GAME_CR,
) -> tuple[bool, str]:
    """Query probe attestation on localhost:<port> for Clash Royale or Null's Royale."""
    payload = _probe_cmd_json(port, "attest", timeout=timeout)
    if not payload:
        return False, "offline"
    att = payload.get("attestation") if isinstance(payload.get("attestation"), dict) else payload
    if not (payload.get("ok") and att.get("libg_build_id")):
        return False, "unattested"
    if target_game == GAME_NULLS:
        ls = _probe_cmd_json(port, "live-status", timeout=timeout)
        if ls and ls.get("ok") and ls.get("mode") == "live-observer" and ls.get("readOnly") is True:
            return True, att["libg_build_id"][:12]
        return False, "wrong-target"
    if att.get("package_name") == NULLS_PACKAGE:
        return False, "wrong-target"
    if att.get("mode") == "out-of-process" and att.get("hook_install_ok", True):
        return True, att["libg_build_id"][:12]
    return False, "wrong-target"


def _result_files() -> list:
    """runs/<session>/[match_NN/]result.json (a shallow search: rglob walked every frame folder)."""
    if not RUNS_DIR.is_dir():
        return []
    return list(RUNS_DIR.glob("*/*/result.json")) + list(RUNS_DIR.glob("*/result.json"))


def _reader_outdated(port: int) -> bool:
    """True when the cr_reader running on MuMu is not the probe/out/cr_reader shipped with Kylmaro AI."""
    try:
        local = APP_ROOT / "probe" / "out" / "cr_reader"
        payload = _probe_cmd_json(port, "attest", timeout=1.5) or {}
        running = (payload.get("attestation") or {}).get("probe_sha256")
        return bool(running) and local.is_file() and running != hashlib.sha256(local.read_bytes()).hexdigest()
    except Exception:
        return False


def _reader_older_than_game(serial: str) -> bool:
    """True when cr_reader started before the running Clash Royale process (it then reads a dead process)."""
    cmd = ("su 0 sh -c 'r=$(pidof cr_reader | cut -d\" \" -f1); g=$(pidof com.supercell.clashroyale | cut -d\" \" -f1); "
           "[ -n \"$r\" ] && [ -n \"$g\" ] && stat -c %Y /proc/$r /proc/$g'")
    try:
        r = subprocess.run([str(ADB_EXE), "-s", serial, "shell", cmd], capture_output=True, text=True, timeout=6,
                           creationflags=CREATE_NO_WINDOW)
        t = [int(x) for x in r.stdout.split()]
        return len(t) == 2 and t[0] < t[1]
    except Exception:
        return False


def adb_connected(serial: str = DEFAULT_ADB_SERIAL) -> bool:
    if not ADB_EXE.is_file():
        return False
    try:
        r = subprocess.run(
            [str(ADB_EXE), "devices"],
            capture_output=True, text=True, timeout=3, creationflags=CREATE_NO_WINDOW,
        )
        for line in r.stdout.splitlines():
            if serial in line and "\tdevice" in line:
                return True
        subprocess.run(
            [str(ADB_EXE), "connect", serial],
            capture_output=True, text=True, timeout=3, creationflags=CREATE_NO_WINDOW,
        )
        r2 = subprocess.run(
            [str(ADB_EXE), "devices"],
            capture_output=True, text=True, timeout=3, creationflags=CREATE_NO_WINDOW,
        )
        return any(serial in ln and "\tdevice" in ln for ln in r2.stdout.splitlines())
    except Exception:
        return False


class ReaderMixin:
    """Starts the read-only game reader on MuMu and reads match results. Mixed into the app's API class, which supplies
    `_log` and the small `_..._var` settings."""

    def _cleanup_other_probe(self, target: str, serial: str, port: int) -> None:
        """Stop the opposing mode's probe so port 26789 is never held by the wrong game."""
        if not adb_connected(serial):
            return
        if target == GAME_NULLS:
            subprocess.run(
                [str(ADB_EXE), "-s", serial, "shell",
                 "su 0 sh -c 'killall -9 cr_reader 2>/dev/null || true' || su -c 'killall -9 cr_reader 2>/dev/null || true'"],
                capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
            )
            # Also stop any offline com.supercell.clashroyale APK if it is holding port 26789
            att_p = _probe_cmd_json(port, "attest", timeout=0.8)
            ls_p = _probe_cmd_json(port, "live-status", timeout=0.8)
            if att_p and not (ls_p and ls_p.get("mode") == "live-observer"):
                subprocess.run(
                    [str(ADB_EXE), "-s", serial, "shell", "am", "force-stop", "com.supercell.clashroyale"],
                    capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
                )
        else:
            subprocess.run(
                [str(ADB_EXE), "-s", serial, "shell",
                 "su 0 sh -c 'killall -9 nulls_reader 2>/dev/null || true' "
                 "|| su -c 'killall -9 nulls_reader 2>/dev/null || true'"],
                capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
            )
            nulls_up, _ = probe_attest_ok(port=port, timeout=0.8, target_game=GAME_NULLS)
            if nulls_up:
                subprocess.run(
                    [str(ADB_EXE), "-s", serial, "shell", "am", "force-stop", NULLS_PACKAGE],
                    capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
                )

    def _ensure_probe_ready(self) -> bool:
        serial = self._adb_serial_var.get().strip() or DEFAULT_ADB_SERIAL
        try:
            port = int(self._probe_port_var.get())
        except Exception:
            port = DEFAULT_PROBE_PORT

        if not adb_connected(serial):
            self._log(f"MuMu not detected on {serial}. Launch MuMu emulator first.", "err")
            return False

        target = self._game_target_var.get()
        if target == GAME_NULLS:
            return self._ensure_nulls_probe_ready(serial, port)
        fwd_remote = 26789 if target == GAME_NULLS else port
        subprocess.run(
            [str(ADB_EXE), "-s", serial, "forward", f"tcp:{port}", f"tcp:{fwd_remote}"],
            capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
        )
        ok, info = probe_attest_ok(port=port, timeout=1.5, target_game=target)
        if ok and _reader_older_than_game(serial):
            # The game was restarted after cr_reader started: the reader still answers, but it reads the old
            # (dead) game process, so no battle is ever seen ("waiting for a battle" forever).
            self._log("Clash Royale was restarted after the reader started: restarting cr_reader...", "warn")
            ok = False
        elif ok and _reader_outdated(port):
            self._log("A newer cr_reader comes with Kylmaro AI: restarting the reader on MuMu...", "warn")
            ok = False
        if ok:
            self._log(f"Probe attested read-only · port {port} ({info})", "ok")
            return True
        if not self._verify_attest_var.get():
            # Used to log "attested" here although nothing was checked (the switch only skips the check).
            self._log(f"Attestation check is off: starting without verifying the probe on port {port}", "warn")
            return True

        if not self._prepare_on_start_var.get():
            self._log("Probe offline and 'Prepare probe on start' is disabled.", "err")
            return False

        if target == GAME_NULLS:
            return self._ensure_nulls_probe_ready(serial, port)

        self._cleanup_other_probe(GAME_CR, serial, port)
        self._log("Probe not running — auto-starting cr_reader on MuMu...", "warn")
        subprocess.run(
            [str(ADB_EXE), "-s", serial, "shell",
             "su 0 sh -c 'killall -9 cr_reader 2>/dev/null || true' || su -c 'killall -9 cr_reader 2>/dev/null || true'"],
            capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
        )
        local_reader = APP_ROOT / "probe" / "out" / "cr_reader"
        if local_reader.is_file():
            subprocess.run(
                [str(ADB_EXE), "-s", serial, "push", str(local_reader), "/data/local/tmp/cr_reader.tmp"],
                capture_output=True, timeout=15, creationflags=CREATE_NO_WINDOW,
            )
            subprocess.run(
                [str(ADB_EXE), "-s", serial, "shell",
                 "mv -f /data/local/tmp/cr_reader.tmp /data/local/tmp/cr_reader && chmod 755 /data/local/tmp/cr_reader"],
                capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
            )

        launch_cmd = (
            "killall -9 cr_reader 2>/dev/null || true; "
            f"nohup /data/local/tmp/cr_reader --port {port} --probe /data/local/tmp/cr_reader "
            f">/data/local/tmp/cr_reader_{port}.log 2>&1 </dev/null &"
        )
        for attempt in range(1, 4):
            self._log(f"Launching cr_reader (attempt {attempt}/3)...", "info")
            r = subprocess.run(
                [str(ADB_EXE), "-s", serial, "shell", f"su 0 sh -c '{launch_cmd}'"],
                capture_output=True, text=True, timeout=15, creationflags=CREATE_NO_WINDOW,
            )
            if r.returncode != 0:
                subprocess.run(
                    [str(ADB_EXE), "-s", serial, "shell", f"su -c '{launch_cmd}'"],
                    capture_output=True, text=True, timeout=15, creationflags=CREATE_NO_WINDOW,
                )
            subprocess.run(
                [str(ADB_EXE), "-s", serial, "forward", f"tcp:{port}", f"tcp:{port}"],
                capture_output=True, timeout=5, creationflags=CREATE_NO_WINDOW,
            )
            for _ in range(8):
                time.sleep(0.5)
                ok, info = probe_attest_ok(port=port, timeout=1.5)
                if ok:
                    self._log(f"Probe attested read-only · port {port} ({info})", "ok")
                    return True
            self._log(f"Attempt {attempt}/3 not ready, retrying...", "warn")

        diag = subprocess.run(
            [str(ADB_EXE), "-s", serial, "shell",
             f"echo pid=$(pidof com.supercell.clashroyale); tail -n 5 /data/local/tmp/cr_reader_{port}.log 2>/dev/null"],
            capture_output=True, text=True, timeout=5, creationflags=CREATE_NO_WINDOW,
        )
        detail = (diag.stdout or diag.stderr or "").strip()
        self._log(f"Failed to attest cr_reader after 3 attempts. {detail}", "err")
        return False

    def _ensure_nulls_probe_ready(self, serial: str, port: int) -> bool:
        """Null's Royale: starts the out-of-process reader (read-only, nothing injected)."""
        def _adb(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
            return subprocess.run(
                [str(ADB_EXE), "-s", serial, *args],
                capture_output=True, text=True, timeout=timeout, creationflags=CREATE_NO_WINDOW,
            )

        def _su(cmd: str, timeout: float = 20.0) -> str:
            r = _adb("shell", f"su 0 sh -c '{cmd}'", timeout=timeout)
            if r.returncode != 0:
                r = _adb("shell", f"su -c '{cmd}'", timeout=timeout)
            return (r.stdout or "").strip()

        pm = _adb("shell", "pm", "path", NULLS_PACKAGE, timeout=10)
        if "base.apk" not in (pm.stdout or ""):
            self._log(f"{NULLS_PACKAGE} is not installed on MuMu ({serial}).", "err")
            return False

        # Ensure cr_reader or offline Clash Royale is not occupying port 26789
        self._cleanup_other_probe(GAME_NULLS, serial, port)

        # Out-of-process reader: reads the game's memory from outside, read-only. Nothing is injected into the game.
        self._nulls_backend = ""
        if NULLS_READER_PATH.is_file() and self._start_nulls_reader(serial, port, _adb, _su):
            self._nulls_backend = "reader"
            return True
        pid_now = (_adb("shell", "pidof", NULLS_PACKAGE, timeout=5).stdout or "").strip()
        self._log("Null's reader did not answer. Check that Null's Royale is open on MuMu "
                  f"({'running' if pid_now else 'not running'}), that MuMu has root enabled, "
                  "and that the game version is 16.635.", "err")
        return False

    def _start_nulls_reader(self, serial: str, port: int, _adb, _su) -> bool:
        """Lance probe/out/nulls_reader sur MuMu (root, lecture seule) et le relie au port local."""
        dev_port = NULLS_READER_DEVICE_PORT
        _adb("forward", f"tcp:{port}", f"tcp:{dev_port}", timeout=5)
        ok, info = probe_attest_ok(port=port, timeout=1.5, target_game=GAME_NULLS)
        att = (_probe_cmd_json(port, "attest", timeout=1.5) or {}).get("attestation") or {}
        pid_txt = (_adb("shell", "pidof", NULLS_PACKAGE, timeout=5).stdout or "").strip()
        local_sha = hashlib.sha256(NULLS_READER_PATH.read_bytes()).hexdigest()
        # Deja lance, attache au processus actuel du jeu ET a jour (sinon : on redemarre le lecteur)
        if (ok and att.get("reader") == "nulls_reader" and pid_txt and str(att.get("pid")) == pid_txt.split()[0]
                and att.get("probe_sha256") == local_sha):
            self._log(f"Null's reader attested read-only · port {port} ({info})", "ok")
            return True
        # Le jeu doit tourner : le lecteur s'attache a son processus au demarrage.
        if not pid_txt:
            self._log("Launching Null's Royale on MuMu (waiting 45s for the game to load)...", "info")
            _adb("shell", "monkey", "-p", NULLS_PACKAGE, "-c", "android.intent.category.LAUNCHER", "1", timeout=10)
            for _ in range(45):
                time.sleep(1.0)
            pid_txt = (_adb("shell", "pidof", NULLS_PACKAGE, timeout=5).stdout or "").strip()
        if not pid_txt:
            return False
        remote = "/data/local/tmp/nulls_reader"
        if (_su(f"sha256sum {remote} 2>/dev/null").split() or [""])[0] != local_sha:
            self._log("Pushing nulls_reader to MuMu...", "info")
            _adb("push", str(NULLS_READER_PATH), remote + ".tmp", timeout=30)
            _su(f"mv -f {remote}.tmp {remote} && chmod 755 {remote}")
        self._log("Starting the Null's reader (read-only)...", "info")
        _su(f"killall -9 nulls_reader 2>/dev/null; nohup {remote} --port {dev_port} --probe {remote} "
            f">/data/local/tmp/nulls_reader.log 2>&1 </dev/null &")
        _adb("forward", f"tcp:{port}", f"tcp:{dev_port}", timeout=5)
        for _ in range(16):
            time.sleep(0.5)
            ok, info = probe_attest_ok(port=port, timeout=1.5, target_game=GAME_NULLS)
            if ok:
                self._log(f"Null's reader attested read-only · port {port} ({info})", "ok")
                return True
        return False

    def _compute_model_stats(self) -> dict[str, dict]:
        sha_to_name = {m["sha256"]: m["name"] for m in self._all_models if m.get("sha256")}
        stats: dict[str, dict] = {}
        if not RUNS_DIR.is_dir():
            return stats
        for rp in _result_files():
            try:
                d = json.loads(rp.read_text("utf-8"))
                won = d.get("won")
                if won is None:
                    continue
                mname = d.get("checkpoint")
                if not mname:
                    sha = d.get("checkpoint_sha256")
                    if not sha and (rp.parent / "identity.json").is_file():
                        sha = json.loads((rp.parent / "identity.json").read_text("utf-8")).get("checkpoint_sha256")
                    mname = sha_to_name.get(sha, "older / unknown")
                rec = stats.setdefault(mname, {"wins": 0, "losses": 0, "games": 0, "elixir_sum": 0.0})
                rec["games"] += 1
                if won is True:
                    rec["wins"] += 1
                else:
                    rec["losses"] += 1
                rec["elixir_sum"] += float(d.get("avg_elixir") or 0.0)
            except Exception:
                pass
        return stats
