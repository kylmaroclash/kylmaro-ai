"""Check setup: everything Kylmaro AI needs, each with a plain fix.

Read-only. It asks Windows, MuMu and Android questions and changes nothing. The app shows the result on the Setup page
(`run`) and PLAY uses the short version (`before_play`).
"""
from __future__ import annotations

import ctypes
import hashlib
import platform
import re
import shutil
import subprocess
import sys

import kylmaro_core as L

SIZES = ("900x2000", "1080x2400", "720x1600")          # agent/geometry_profiles.json
PACKAGES = {L.GAME_NULLS: L.NULLS_PACKAGE, L.GAME_CR: "com.supercell.clashroyale"}
# The kind of game file each reader looks for (probe/nulls_reader.c, probe/cr_reader.c).
ABI = {L.GAME_NULLS: "arm64-v8a", L.GAME_CR: "x86_64"}
# Null's Royale 16.635: fingerprint of the game library in every match played with this reader (477 up to 2026-12-18).
NULLS_BUILD_ID = "179ac4bd38c205bc5041d372a79f1c2f929b1c30"
TAP_SHA256 = "18d81a8aac52cb955767d37c65a4b51669d4fb2e5935e7c69c5444b4f3bb1cc3"
MUMU_PAGE = "mumuplayer.com"


def item(group: str, name: str, ok: bool | None, detail: str, fix: str = "", **extra) -> dict:
    """ok: True = fine, False = must be fixed, None = could not be confirmed."""
    return {"group": group, "name": name, "ok": ok, "detail": detail, "fix": "" if ok else fix, **extra}


# ------------------------------------------------------------------ questions to Android
def adb(serial: str, command: str, timeout: float = 8.0) -> tuple[int, str] | None:
    """(exit code, text) of one command on the emulator, None when it did not answer."""
    try:
        r = subprocess.run([str(L.ADB_EXE), "-s", serial, "shell", command], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout, creationflags=L.CREATE_NO_WINDOW)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception:
        return None


def phone_state(serial: str, package: str, ask=adb) -> dict | None:
    """Screen, game version, kind and process in one question. None when the emulator did not answer."""
    r = ask(serial, f"wm size; echo @@; pm path {package}; echo @@; "
                    f"dumpsys package {package} | grep -E 'versionName=|versionCode=|primaryCpuAbi='; echo @@; pidof {package}; echo @@; "
                    "getprop ro.build.version.release")
    if r is None or r[1].count("@@") != 4:
        return None
    size, path, info, pid, android = r[1].split("@@")
    sizes = re.findall(r"(\d+)x(\d+)", size)                          # "Override size" comes last and wins

    def first(pattern: str) -> str:
        m = re.search(pattern, info)
        return m.group(1) if m else ""
    return {"size": f"{sizes[-1][0]}x{sizes[-1][1]}" if sizes else "", "installed": "package:" in path,
            "version": first(r"versionName=(\S+)"), "code": first(r"versionCode=(\d+)"), "abi": first(r"primaryCpuAbi=(\S+)"),
            "running": bool(re.search(r"\d", pid)), "android": android.strip()}


def has_root(serial: str, ask=adb) -> bool | None:
    """The game reader must run as root. None = no answer (MuMu may be showing a question)."""
    silent = False
    for command in ("su 0 id -u", "su -c 'id -u'"):
        r = ask(serial, command)
        if r is None:
            silent = True
        elif r[0] == 0 and re.search(r"(?m)^0\s*$", r[1]):
            return True
    return None if silent else False


def has_game(serial: str, package: str, ask=adb) -> bool:
    r = ask(serial, f"pm path {package}")
    return bool(r and "package:" in r[1])


def instance_with_game(found: list[tuple[str, str]], world: str, connect=L.adb_connected, ask=adb) -> tuple[str, str] | None:
    """The one running MuMu instance that has the game; None when there is none or more than one."""
    hits = [i for i in found if connect(i[1]) and has_game(i[1], PACKAGES[world], ask)]
    return hits[0] if len(hits) == 1 else None


# ------------------------------------------------------------------ one rule each
def root_item(root: bool | None) -> dict:
    return item("MuMu", "Root", root, {True: "on", False: "off", None: "MuMu did not answer"}[root],
                "In MuMu's settings open developer mode and turn on Enable root, then restart MuMu." if root is False else
                "Look at MuMu: if it asks to allow root (superuser), choose Allow. Then check again.")


def size_item(size: str) -> dict:
    ok = True if size == SIZES[0] else None if size in SIZES or not size else False      # the other two have a profile, but are not tested
    return item("MuMu", "Screen size", ok, f"{size or 'unknown'} (it has to be {SIZES[0]})",
                "In MuMu's settings under Display, choose Custom, width 900 and height 2000, then restart MuMu. With another size the taps can miss.")


def android_item(version: str) -> dict:
    return item("MuMu", "Android version", version.split(".")[0] == "12" if version else None, version or "unknown",
                "It has to be Android 12. In MuMu's Multi-instance window create a new Android 12 device and install the game there.")


def version_item(world: str, s: dict, build_id: str = "") -> dict:
    shown = s["version"] or "unknown"
    if s["abi"] and s["abi"] != ABI[world]:
        return item("Game", "Game version", False, f"{shown}, {s['abi']} kind", f"The reader needs the {ABI[world]} kind of {world}. Install that one.")
    if world == L.GAME_NULLS:
        if build_id:                                                  # the reader is running: exact answer
            return item("Game", "Game version", build_id == NULLS_BUILD_ID, f"{shown} ({'the supported one' if build_id == NULLS_BUILD_ID else 'a different build'})",
                        "Kylmaro AI works with Null's Royale 16.635. Install that version, or look for a newer Kylmaro AI.")
        m = re.search(r"\d+\.\d+", s["version"])
        return item("Game", "Game version", m.group(0) == "16.635" if m else None, shown,
                    "Kylmaro AI works with Null's Royale 16.635. Install that version, or look for a newer Kylmaro AI.")
    ok = True if s["code"] == "160635013" else None
    return item("Game", "Game version", ok, f"{shown} (build {s['code'] or 'unknown'})",
                "The Clash Royale reader was made for build 160635013. Another build may not work: try one friendly battle first.")


def cpu_has_avx2() -> bool:
    try:
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))      # PF_AVX2_INSTRUCTIONS_AVAILABLE
    except Exception:
        return True


def known_hashes() -> dict[str, str]:
    try:
        rows = (line.split() for line in (L.MODELS_DIR / "SHA256SUMS.txt").read_text("utf-8").splitlines())
        return {r[1].lstrip("*"): r[0].lower() for r in rows if len(r) == 2}
    except OSError:
        return {}


def pc_items(model: dict | None) -> list[dict]:
    win10 = sys.platform == "win32" and sys.getwindowsversion().major >= 10
    x64 = platform.machine().lower() in ("amd64", "x86_64")
    out = [item("This PC", "Windows", win10 and x64, f"{platform.system()} {platform.release()}, {platform.machine()}",
                "Kylmaro AI needs 64-bit Windows 10 or 11 on an Intel or AMD processor.")]
    if not cpu_has_avx2():
        kata = bool(model and model["bridge"] == L.BRIDGE_KATA)
        out.append(item("This PC", "Processor", False if kata else None, "no AVX2",
                        "CR-Kata cannot run on this processor. Pick another model." if kata else "All models except CR-Kata can run."))
    free = shutil.disk_usage(L.APP_ROOT).free / 2**30
    out.append(item("This PC", "Free disk space", free >= 1, f"{free:.0f} GB", "Free at least 1 GB: match history and MuMu need room."))
    return out


def app_items(model: dict | None) -> list[dict]:
    need = {L.NULLS_READER_PATH: None, L.APP_ROOT / "probe" / "out" / "cr_reader": None, L.APP_ROOT / "tools" / "fast_tap" / "fast_tap": TAP_SHA256}
    bad = [p.name for p, sha in need.items() if not p.is_file() or (sha and hashlib.sha256(p.read_bytes()).hexdigest() != sha)]
    out = [item("Kylmaro AI", "App files", not bad, "complete" if not bad else "missing or damaged: " + ", ".join(bad),
                "Install Kylmaro AI again. If it happens again, your antivirus may have removed the file.")]
    if not model or not model["path"].is_file():
        return out + [item("Kylmaro AI", "AI model", False, "no model selected", "Pick a model on the Play page, or import one on Models & Bridges.")]
    want = known_hashes().get(model["name"])
    out.append(item("Kylmaro AI", "AI model", want in (None, model.get("sha256")), f"{model['name']} ({model['mb']:.0f} MB)" + (
        "" if want is None else ", complete" if want == model.get("sha256") else ", damaged or changed"),
        "Download this model file again: it is not the one that came with Kylmaro AI."))
    return out


def report(items: list[dict], world: str) -> str:
    """The result as text to paste when asking for help. No names: not the MuMu instance, not your own models, not your Windows user."""
    lines = [f"Kylmaro AI {L.VERSION}, {world}"]
    for i in items:
        detail = i["detail"]
        if i["name"] == "MuMu instance":
            detail = "found" if i["ok"] else "wrong one, or not running"
        elif i["name"] == "AI model" and detail.split(" (")[0] not in known_hashes():
            detail = "no model selected" if detail == "no model selected" else "a model of my own"
        detail = re.sub(r"(?i)([a-z]:[\\/]+users[\\/]+)[^\\/\"']+", r"\1...", detail)
        lines.append(f"[{'OK' if i['ok'] else '?' if i['ok'] is None else 'PROBLEM'}] {i['name']}: {detail}")
    return "\n".join(lines)


# ------------------------------------------------------------------ the full check
def run(serial: str, world: str, port: int, model: dict | None, ask=adb, connect=L.adb_connected, instances=L.running_instances,
        attest=L.probe_attest_ok, command=L._probe_cmd_json) -> list[dict]:
    out = pc_items(model)
    if not L.ADB_EXE.is_file():
        out.append(item("MuMu", "MuMu Player", False, "not found on this PC", f"Install MuMu Player from {MUMU_PAGE}, then open Kylmaro AI again."))
        return out + app_items(model)
    found = instances()
    name = next((n for n, s in found if s == serial), "")
    if not connect(serial):
        others = [f"{n} ({s})" for n, s in found]
        hit = instance_with_game(found, world, connect, ask)
        use = hit or (found[0] if len(found) == 1 else None)
        out.append(item("MuMu", "MuMu instance", False, f"{serial} is not running" + (f"; running now: {', '.join(others)}" if others else ""),
                        f"Use {use[0]} at {use[1]}." if use else "Type the address of the one with the game above." if others else
                        "Start MuMu and open the game. If MuMu will not start, turn on virtualization (Intel VT-x or AMD SVM) in your PC's BIOS.",
                        **({"use": use[1]} if use else {})))
        return out + app_items(model)
    s = phone_state(serial, PACKAGES[world], ask)
    if s is None:
        out.append(item("MuMu", "MuMu instance", False, f"{name or serial} does not answer", "Wait until MuMu has finished starting, then check again."))
        return out + app_items(model)
    hit = None if s["installed"] else instance_with_game([i for i in found if i[1] != serial], world, connect, ask)
    out.append(item("MuMu", "MuMu instance", hit is None, f"{name or 'connected'} at {serial}" + (f", but {world} is on {hit[0]}" if hit else ""),
                    f"Use {hit[0]} at {hit[1]}." if hit else "", **({"use": hit[1]} if hit else {})))
    out += [android_item(s["android"]), root_item(has_root(serial, ask)), size_item(s["size"])]
    out.append(item("Game", "Game installed", s["installed"], f"{world}: {'installed' if s['installed'] else 'not in this MuMu instance'}",
                    f"Install {world} in this MuMu instance, or pick the other game on the left."))
    if s["installed"]:
        up = attest(port=port, timeout=2.0, target_game=world)[0] if s["running"] else False
        build = ""
        if up:
            answer = command(port, "attest", timeout=2.0) or {}
            build = str((answer.get("attestation") or answer).get("libg_build_id") or "")
        out.append(version_item(world, s, build))
        out.append(item("Game", "Game open", s["running"], "yes" if s["running"] else "no", f"Open {world} in MuMu and wait for the main screen."))
        # PLAY starts the reader by itself, so "not started yet" is not a problem
        out.append(item("Game", "Game reader", True if up else None, "reading the game, read-only" if up else "not started yet",
                        "PLAY starts it by itself. To test it now, open the game and click Prepare probe."))
    return out + app_items(model)


def before_play(serial: str, world: str, ask=adb) -> tuple[list[dict], list[dict]]:
    """(stops, warnings) right before a session. Only what can never work stops it; the rest is a warning."""
    s = phone_state(serial, PACKAGES[world], ask)
    if s is None:
        return [], []                                                  # not connected: the reader start explains that
    if not s["installed"]:
        return [item("Game", "Game installed", False, f"{world} is not in this MuMu instance",
                     f"Install {world} there, pick the other game on the left, or use Check setup to find the right instance.")], []
    root = root_item(has_root(serial, ask))
    rest = [i for i in (root, android_item(s["android"]), size_item(s["size"]), version_item(world, s)) if i["ok"] is not True]
    return [i for i in rest if i is root and i["ok"] is False], [i for i in rest if not (i is root and i["ok"] is False)]
