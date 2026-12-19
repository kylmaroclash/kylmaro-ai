"""Kylmaro AI — desktop launcher (pywebview front-end).

The window shows agent/ui/index.html (Edge WebView2). All game / probe / bridge logic
is reused from kylmaro_core.py; this file only exposes it to the page through a small
JS API. The page polls `poll()` a few times per second (paused while minimised), so the
UI never blocks the AI process and costs almost nothing when idle.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import functools
import json
import os
import shutil
import re
import subprocess
import sys
import threading
import time
import traceback
from ctypes import wintypes
from pathlib import Path

# pythonw.exe has no console: give Python somewhere to write, and keep a crash log.
_CRASH_LOG = None


def _setup_crash_log(agent_dir: Path) -> None:
    global _CRASH_LOG
    try:
        _CRASH_LOG = open(agent_dir / "kylmaro_app.log", "a", encoding="utf-8", buffering=1)
    except Exception:
        _CRASH_LOG = open(os.devnull, "w")
    if sys.stdout is None:
        sys.stdout = _CRASH_LOG
    if sys.stderr is None:
        sys.stderr = _CRASH_LOG

    def _hook(exc_type, exc, tb):
        _crash_write("".join(traceback.format_exception(exc_type, exc, tb)))
    sys.excepthook = _hook
    threading.excepthook = lambda a: _hook(a.exc_type, a.exc_value, a.exc_traceback)


def _crash_write(text: str) -> None:
    try:
        if _CRASH_LOG is not None:
            _CRASH_LOG.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text.rstrip()}\n")
    except Exception:
        pass


import kylmaro_core as L  # noqa: E402
import session_rules as SR  # noqa: E402
import emotes as EM  # noqa: E402
import setup_check as SC  # noqa: E402


AGENT_DIR = L.AGENT_DIR
_setup_crash_log(AGENT_DIR)
UI_DIR = AGENT_DIR / "ui"

# ---------------------------------------------------------------------------
# Match history: deck of each result (with evolutions / heroes) and game mode
# ---------------------------------------------------------------------------
_FORM_PREFIX = {1: "Evo ", 2: "Hero "}


@functools.lru_cache(maxsize=None)
def _card_label(card_id: int) -> str:
    try:
        import live_view
        import name_maps
        data = Path(L.APP_ROOT) / "native_runner" / "data" / "competitive"  # exe : dossier du projet
        if name_maps.DATA != data:
            name_maps.DATA = data
            name_maps._tables.cache_clear()
        return live_view.pretty(name_maps.card_name(card_id) or card_id)
    except Exception:
        return str(card_id)


def _deck_cards(ids, forms) -> list[dict]:
    """[{id, name, form}] for a result's deck. Results older than the deck forms keep form 0."""
    out = []
    for i, cid in enumerate(ids or ()):
        try:
            cid = int(cid)
        except (TypeError, ValueError):
            continue
        form = 0
        if forms and i < len(forms):
            try:
                form = int(forms[i] or 0)
            except (TypeError, ValueError):
                form = 0
        out.append({"id": cid, "form": form, "name": _FORM_PREFIX.get(form, "") + _card_label(cid)})
    return out


def _my_crowns(raw, owner):
    """result.json "crowns" = [crowns[owner], crowns[1-owner]] with the game's crowns array seen from the
    local player (index 0 = mine). So owner 0 stores [mine, theirs] and owner 1 stores [theirs, mine]
    (checked against "won" on 163 results). Returns [mine, theirs]."""
    try:
        a, b = int(raw[0]), int(raw[1])
    except (TypeError, ValueError, IndexError):
        return None
    return [b, a] if owner == 1 else [a, b]


_MODE_NAMES = {"ladder": "Trophy Road", "pathoflegend": "Path of Legends", "ranked": "Path of Legends",
               "kingspath": "King's Path", "kings_path": "King's Path", "kingpath": "King's Path",
               "tournament": "Tournament", "classic": "Classic Challenge", "grand": "Grand Challenge",
               "friendly": "Friendly", "training": "Training", "2v2": "2v2", "clanwar": "Clan War",
               "riverrace": "River Race", "boat": "Boat Battle", "duel": "Duel", "draft": "Draft",
               "touchdown": "Touchdown", "party": "Party"}


def _mode_label(d: dict) -> str:
    """Game mode of a result. The bridge reads the match's arena (battle_refs, manager+0xa8 -> +0xd0):
    Arena_L<n> = Trophy Road, Arena_Legendary = Classic Challenge (seen on labelled games).
    Other arenas are shown as read until they are identified."""
    import re
    arena = None
    for r in d.get("battle_refs") or ():
        if (isinstance(r, dict) and r.get("root") == "manager" and r.get("off") == 168
                and str(r.get("name", "")).startswith("Arena_")):
            arena = str(r["name"]); break
    if arena is None:
        return "Unknown"
    if re.fullmatch(r"Arena_L\d+", arena):
        return "Trophy Road"
    if arena == "Arena_Legendary":
        return "Classic Challenge"
    return arena.replace("_", " ")


# ---------------------------------------------------------------------------
# Deck copy: RoyaleAPI "Copy Deck" link -> the game's own copy-deck screen on MuMu
# (the official clashroyale://copyDeck link, opened by ADB; the player confirms in the game)
# ---------------------------------------------------------------------------
ROYALEAPI_URL = "https://royaleapi.com/decks/popular"
GAME_PACKAGES = {"cr": "com.supercell.clashroyale", "nr": "nullsroyale.rel.free"}
COPIED_DECKS_PATH = lambda: L.RUNS_DIR / "copied_decks.json"  # noqa: E731


CARD_KEYS_PATH = lambda: L.RUNS_DIR / "royaleapi_cards.json"  # noqa: E731
_FORM_OF_SUFFIX = (("-ev1", 1), ("-ev2", 1), ("-hero", 2))


def _split_key(key: str) -> tuple[str, int]:
    for suf, form in _FORM_OF_SUFFIX:
        if key.endswith(suf):
            return key[: -len(suf)], form
    return key, 0


@functools.lru_cache(maxsize=1)
def _slug_keys() -> dict:
    """RoyaleAPI-style key -> card id, from the card names Kylmaro AI knows ("Mini P.E.K.K.A" -> mini-pekka)."""
    import re
    out = {}
    try:
        import name_maps
        _card_label(26000000)  # points name_maps at the project data
        for cid in name_maps._tables()["card_name"]:
            try:
                cid = int(cid)
            except (TypeError, ValueError):
                continue
            if 26_000_000 <= cid < 29_000_000:
                name = _card_label(cid)
                out.setdefault(re.sub(r"[^a-z0-9]+", "-", name.lower().replace(".", "").replace("'", "")).strip("-"), cid)
    except Exception:
        pass
    return out


def _card_keys() -> dict:
    keys = dict(_slug_keys())
    try:
        keys.update({k: int(v) for k, v in json.loads(CARD_KEYS_PATH().read_text(encoding="utf-8")).items()})
    except Exception:
        pass
    return keys


def _learn_card_keys(pairs) -> None:
    """key -> id seen on RoyaleAPI pages (the copy link and the card images are in the same order)."""
    try:
        known = json.loads(CARD_KEYS_PATH().read_text(encoding="utf-8"))
    except Exception:
        known = {}
    new = {k: v for k, v in pairs if known.get(k) != v}
    if new:
        known.update(new)
        try:
            CARD_KEYS_PATH().write_text(json.dumps(known, indent=0, sort_keys=True), encoding="utf-8")
        except Exception:
            pass


def _deck_from_keys(s: str) -> tuple[list, list] | None:
    """8 cards from a RoyaleAPI link or text: /decks/stats/a,b,c… or inc=a&inc=b… (evo -ev1, hero -hero)."""
    import re
    m = re.search(r"/decks/stats/([a-z0-9,-]+)", s)
    toks = m.group(1).split(",") if m else re.findall(r"[?&]inc=([a-z0-9-]+)", s)
    if not toks:
        toks = [t for t in re.split(r"[\s,;|]+", s.strip().lower()) if t]
    toks = [t for t in toks if t][:8]
    if len(toks) != 8:
        return None
    keys, cards = _card_keys(), []
    for t in toks:
        base, form = _split_key(t)
        cid = keys.get(base)
        if cid is None:
            return None
        cards.append((form, cid))
    # evolutions / heroes go to the first slots, as in RoyaleAPI's own copy links
    cards.sort(key=lambda c: (0 if c[0] else 1))
    return [c[1] for c in cards], [c[0] for c in cards]


def _parse_deck_link(text) -> dict | None:
    """8 card ids (+ tower troop) from a Copy Deck link or a RoyaleAPI deck link.
    Only digits go into the link sent to ADB."""
    import re
    from urllib.parse import unquote
    s = unquote(str(text or ""))
    m = re.search(r"copyDeck\?deck=((?:\d{8};){7}\d{8})", s)
    forms = [0] * 8
    if m:
        ids = [int(x) for x in m.group(1).split(";")]
    else:
        got = _deck_from_keys(s)
        if not got:
            return None
        ids, forms = got
    if len(set(ids)) != 8 or not all(26_000_000 <= i < 29_000_000 for i in ids):
        return None
    tt = re.search(r"[?&]tt=(\d{6,10})(?!\d)", s)
    url = "clashroyale://copyDeck?deck=" + ";".join(map(str, ids)) + (f"&tt={tt.group(1)}" if tt else "") + "&l=Royals"
    return {"ids": ids, "url": url,
            "cards": [{"id": i, "form": f, "name": _FORM_PREFIX.get(f, "") + _card_label(i)} for i, f in zip(ids, forms)]}


_RAPI_JS = r"""(()=>{if(window.__lightDeck)return;window.__lightDeck=1;
function note(r){let e=document.getElementById('__light_note');if(!e){e=document.createElement('div');e.id='__light_note';
 e.style.cssText='position:fixed;z-index:2147483647;left:50%;bottom:26px;transform:translateX(-50%);max-width:80vw;background:#12161d;color:#fff;font:600 14px Segoe UI,sans-serif;padding:12px 18px;border-radius:10px;border:1px solid #ffb020;box-shadow:0 8px 30px rgba(0,0,0,.55)';document.body.appendChild(e)}
 e.style.borderColor=r&&r.ok?'#ffb020':'#ff5470';
 e.textContent=r&&r.msg?'Kylmaro AI: '+r.msg:r&&r.ok?'Kylmaro AI: deck sent to MuMu ('+r.names+'). Tap "Copy to deck" in the game.':'Kylmaro AI: '+((r&&r.error)||'copy failed');
 clearTimeout(e._t);e._t=setTimeout(()=>e.remove(),7000)}
const ready=()=>window.pywebview&&window.pywebview.api;
function send(h){if(!ready())return note({ok:false,error:'not ready yet, try again'});
 note({ok:true,msg:'sending…'});window.pywebview.api.copy(String(h)).then(note,()=>note({ok:false}))}
/* RoyaleAPI's own blue "Copy deck" button: copies the link to the clipboard (paste it in Kylmaro AI) */
document.addEventListener('click',ev=>{const a=ev.target.closest&&ev.target.closest('a[href*="copyDeck"]');if(!a)return;
 ev.preventDefault();ev.stopImmediatePropagation();clip(a.href)},true);
const wo=window.open;window.open=function(u,...r){if(u&&String(u).includes('copyDeck')){clip(u);return null}return wo.call(window,u,...r)};
/* every deck shown on the page -> Kylmaro AI's Deck copy page */
function harvest(){const out=[];for(const s of document.querySelectorAll('.deck_segment')){const a=s.querySelector('a[href*="copyDeck"]');if(!a)continue;
  const t=s.innerText.replace(/\s+/g,' ');const m=t.match(/Losses (\d+) ([\d.]+)% ([\d.]+)% ([\d.]+)% ([\d.]+)% ([\d,]+)/);
  const nm=t.match(/^\s*[\d.]+% \d+ (.*?) Avg Elixir/),el=t.match(/Avg Elixir ([\d.]+)/);
  out.push({link:a.href,name:nm?nm[1]:'',elixir:el?+el[1]:null,rating:m?+m[1]:null,usage:m?+m[2]:null,win:m?+m[3]:null,games:m?+m[6].replace(/,/g,''):null,
    forms:[...s.querySelectorAll('img.deck_card')].map(i=>/Evolution/.test(i.alt)?1:/^Hero /.test(i.alt)?2:0),
    keys:[...s.querySelectorAll('img.deck_card')].map(i=>(i.src.match(/\/([a-z0-9-]+)\.png/)||[])[1]||'')})}return out}
function buttons(){for(const s of document.querySelectorAll('.deck_segment')){if(s.querySelector('.__light_bar'))continue;const a=s.querySelector('a[href*="copyDeck"]');if(!a)continue;
  const bar=document.createElement('div');bar.className='__light_bar';bar.style.cssText='display:flex;justify-content:flex-end;gap:8px;margin:0 0 10px';
  const mk=(txt,css,fn)=>{const b=document.createElement('button');b.type='button';b.textContent=txt;b.style.cssText='padding:9px 16px;border-radius:8px;font:800 14px Segoe UI,sans-serif;cursor:pointer;'+css;
    b.addEventListener('click',ev=>{ev.preventDefault();ev.stopPropagation();fn()});bar.appendChild(b)};
  mk('📋 Copy link','border:1px solid #c9ced8;background:#fff;color:#22262e',()=>clip(a.href));
  mk('▶ Copy to MuMu (Kylmaro AI)','border:0;background:linear-gradient(180deg,#ffc845,#ff9f1a);color:#1a1205;box-shadow:0 3px 0 #b86e00',()=>send(a.href));
  s.insertBefore(bar,s.firstChild)}}
function clip(h){const done=ok=>note(ok?{ok:true,msg:'deck link copied: paste it in Kylmaro AI (Deck copy) with Ctrl+V.'}:{ok:false,error:'could not copy the link'});
  if(ready())window.pywebview.api.clip(String(h)).then(r=>done(r&&r.ok),()=>done(false));
  else if(navigator.clipboard)navigator.clipboard.writeText(String(h)).then(()=>done(true),()=>done(false));else done(false)}
let last='',tm=0;function push(){buttons();if(!ready())return;const d=harvest();if(!d.length)return;const k=d.map(x=>x.link).join('|');if(k===last)return;last=k;
  const h=(document.querySelector('h1')||{}).innerText||document.title;window.pywebview.api.decks(location.href,String(h).trim(),d)}
push();new MutationObserver(()=>{clearTimeout(tm);tm=setTimeout(push,800)}).observe(document.body,{childList:true,subtree:true});
window.addEventListener('pywebviewready',push);setInterval(push,3000);
})()"""


class _DeckBridge:
    """js_api of the RoyaleAPI window: copy(link) to MuMu, clip(link) to the clipboard, decks(...) to Kylmaro AI.
    Every link is re-checked in Python."""

    def __init__(self, api) -> None:
        self._api = api

    def copy(self, link: str) -> dict:
        return self._api.copy_deck(link)

    def decks(self, page: str, title: str, items: list) -> dict:
        return self._api._set_rapi_decks(page, title, items)

    def clip(self, link: str) -> dict:
        """Put a deck's link in the Windows clipboard (no address bar / right-click in this window)."""
        d = _parse_deck_link(link)
        if not d:
            return {"ok": False}
        text = "https://link.clashroyale.com/en?" + d["url"]  # only digits and fixed words: safe for clip.exe
        try:
            r = subprocess.run(["clip"], input=text.encode("ascii"), timeout=5, creationflags=L.CREATE_NO_WINDOW)
            return {"ok": r.returncode == 0, "link": text}
        except Exception:
            return {"ok": False}


WORLD_KEYS = {"cr": L.GAME_CR, "nr": L.GAME_NULLS}
KEY_OF = {v: k for k, v in WORLD_KEYS.items()}
WORLD_MAP_PATH = lambda: L.RUNS_DIR / "worlds.json"  # noqa: E731
BRIDGES = (L.BRIDGE_ALL, L.BRIDGE_LIGHT_V4, L.BRIDGE_PLANC, L.BRIDGE_GOLEMSMASH, L.BRIDGE_ROYALEFISH, L.BRIDGE_KATA)
DECKS = (L.DECK_AUTO, L.DECK_GRAVEYARD, L.DECK_ANY)

DEFAULT_CFG = {
    "world": "cr", "bridge": L.BRIDGE_ALL, "deck": L.DECK_AUTO,
    "adb": L.DEFAULT_ADB_SERIAL, "adb_auto": True, "port": L.DEFAULT_PROBE_PORT,
    "attest": True, "prep": True, "rich": True, "safe": True,
    "dev": "auto", "mode": "Deterministic",  # best move every time; Hybrid samples and overrides v15's gate temperature
    "auto": True, "matches": 10,
    "stop3": False, "top": False, "sound": True,
    "overlay": False, "compact": False,
    "emotes": "off", "emote_btn": "86,1770",  # emote mode; "x,y" of the speech-bubble button (Null's 900x2000)
    "preselect": True, "defend": False, "defend_all": False, "lines": True,         # keep the top card (> 33 %) selected in game; draw card -> tile lines
    # Session stop rules (0 = off). The ladder says what the end screen's +/- number means.
    "ladder": "trophies", "drop_from": "peak",
    "tr_down": 0, "tr_up": 0, "md_down": 0, "md_up": 0, "st_down": 0, "st_up": 0,
    "floor_on": False, "tr_cur": 0, "tr_floor": 0, "tr_target": 0, "md_cur": 0, "md_floor": 0, "md_target": 0,
    "st_cur": 0, "st_floor": 0, "st_target": 0,
    "pa_min": 6, "pa_max": 6,                 # seconds on the end screen before Play Again (6 = as before)
    "stop_conn": True, "timeout_s": 330, "fail_limit": 3,
    "notify": True,                           # Windows notification when a stop rule / brake ends the session
    "accent": "ice",                          # "ice" = Kylmaro logo colours, "world" = each world's own accent
    "theme": "frost",                         # "frost" = light theme, "midnight" = the original dark theme
}
_RULE_INTS = {"tr_down", "tr_up", "md_down", "md_up", "st_down", "st_up", "tr_cur", "tr_floor", "tr_target",
              "md_cur", "md_floor", "md_target", "st_cur", "st_floor", "st_target", "fail_limit"}
STUCK_AFTER_S = 45.0                          # in a match with no decision for this long = stuck scene
FULL_MIN, COMPACT_MIN, COMPACT_SIZE = (1024, 640), (380, 680), (400, 760)


# ---------------------------------------------------------------------------
# Win32 helpers. pywebview changes some window properties from the calling
# thread (e.g. on_top), which crashes WinForms; plain Win32 calls are thread-safe.
# ---------------------------------------------------------------------------
_user32 = ctypes.WinDLL("user32", use_last_error=True) if sys.platform == "win32" else None


def _find_own_hwnd() -> int:
    if _user32 is None:
        return 0
    pid = os.getpid()
    found = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lp):
        wpid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value == pid and _user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(256)
            _user32.GetWindowTextW(hwnd, buf, 256)
            if buf.value.startswith("Kylmaro AI"):
                found.append(hwnd)
                return False
        return True
    _user32.EnumWindows(proc(_cb), 0)
    return int(found[0]) if found else 0


def _set_topmost(on: bool) -> bool:
    hwnd = _find_own_hwnd()
    if not hwnd:
        return False
    HWND_TOPMOST, HWND_NOTOPMOST = -1, -2
    SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x1, 0x2, 0x10
    _user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, wintypes.UINT]
    return bool(_user32.SetWindowPos(hwnd, HWND_TOPMOST if on else HWND_NOTOPMOST, 0, 0, 0, 0,
                                     SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE))


def _window_geometry() -> dict:
    """Window rect in logical pixels, read with Win32 (no cross-thread WinForms access)."""
    hwnd = _find_own_hwnd()
    if not hwnd or _user32.IsIconic(hwnd) or _user32.IsZoomed(hwnd):
        raise RuntimeError("no restorable window")
    r = wintypes.RECT()
    _user32.GetWindowRect(hwnd, ctypes.byref(r))
    try:
        scale = (_user32.GetDpiForWindow(hwnd) or 96) / 96.0
    except Exception:
        scale = 1.0
    return {"w": int((r.right - r.left) / scale), "h": int((r.bottom - r.top) / scale),
            "x": int(r.left / scale), "y": int(r.top / scale)}


def _resize_window(window, size: tuple[int, int], min_size: tuple[int, int], pos: tuple[int, int] | None) -> None:
    """Resize on the window's own thread (WinForms crashes otherwise). Sizes are logical pixels."""
    from System import Action
    from System.Drawing import Point, Size
    from System.Windows.Forms import FormWindowState, Screen
    form = window.native

    def _do() -> None:
        try:
            k = (_user32.GetDpiForWindow(_find_own_hwnd()) or 96) / 96.0
            form.WindowState = FormWindowState.Normal
            area = Screen.FromControl(form).WorkingArea
            w, h = min(int(size[0] * k), area.Width), min(int(size[1] * k), area.Height)
            right = form.Right
            form.MinimumSize = Size(min(int(min_size[0] * k), w), min(int(min_size[1] * k), h))
            form.Size = Size(w, h)
            x, y = (int(pos[0] * k), int(pos[1] * k)) if pos else (right - w, form.Top)
            if not any(s.WorkingArea.Contains(Point(x + w // 2, y + 10)) for s in Screen.AllScreens):
                x, y = area.Right - w, area.Top            # that screen is gone
            elif pos is None:
                x = max(area.Left, min(x, area.Right - w))
                y = max(area.Top, min(y, area.Bottom - h))
            form.Location = Point(x, y)
        except Exception:
            _crash_write("resize failed:\n" + traceback.format_exc())
    form.BeginInvoke(Action(_do))


class _OPENFILENAMEW(ctypes.Structure):
    _fields_ = [("lStructSize", wintypes.DWORD), ("hwndOwner", wintypes.HWND), ("hInstance", wintypes.HINSTANCE),
                ("lpstrFilter", wintypes.LPCWSTR), ("lpstrCustomFilter", wintypes.LPWSTR),
                ("nMaxCustFilter", wintypes.DWORD), ("nFilterIndex", wintypes.DWORD), ("lpstrFile", wintypes.LPWSTR),
                ("nMaxFile", wintypes.DWORD), ("lpstrFileTitle", wintypes.LPWSTR), ("nMaxFileTitle", wintypes.DWORD),
                ("lpstrInitialDir", wintypes.LPCWSTR), ("lpstrTitle", wintypes.LPCWSTR), ("Flags", wintypes.DWORD),
                ("nFileOffset", wintypes.WORD), ("nFileExtension", wintypes.WORD), ("lpstrDefExt", wintypes.LPCWSTR),
                ("lCustData", wintypes.LPARAM), ("lpfnHook", ctypes.c_void_p), ("lpTemplateName", wintypes.LPCWSTR),
                ("pvReserved", ctypes.c_void_p), ("dwReserved", wintypes.DWORD), ("FlagsEx", wintypes.DWORD)]


def _open_pt_dialog(initial_dir: Path) -> str | None:
    """Native 'Open file' dialog via comdlg32 (safe from any thread, unlike WinForms)."""
    if sys.platform != "win32":
        return None
    buf = ctypes.create_unicode_buffer(4096)
    ofn = _OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(_OPENFILENAMEW)
    ofn.hwndOwner = _find_own_hwnd() or None
    ofn.lpstrFilter = "Models (*.pt, *.onnx, *.npz)\0*.pt;*.onnx;*.npz\0All files (*.*)\0*.*\0\0"
    ofn.lpstrFile = ctypes.cast(buf, wintypes.LPWSTR)
    ofn.nMaxFile = 4096
    ofn.lpstrInitialDir = str(initial_dir)
    ofn.lpstrTitle = "Choose a PyTorch model (.pt)"
    ofn.Flags = 0x00001000 | 0x00000800 | 0x00080000 | 0x00000008  # FILEMUSTEXIST|PATHMUSTEXIST|EXPLORER|NOCHANGEDIR
    if ctypes.WinDLL("comdlg32").GetOpenFileNameW(ctypes.byref(ofn)):
        return buf.value or None
    return None


def _safe(default=None):
    """Every call from the page goes through this: an error is logged, never fatal."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            try:
                return fn(self, *args, **kwargs)
            except Exception as err:
                _crash_write(f"{fn.__name__} failed:\n{traceback.format_exc()}")
                try:
                    self._log(f"Internal error in {fn.__name__}: {err}", "err")
                except Exception:
                    pass
                return default() if callable(default) else default
        return wrapper
    return deco


class _Var:
    """Tiny stand-in for tk.StringVar/BooleanVar used by kylmaro_core.ReaderMixin."""

    def __init__(self, getter):
        self._getter = getter

    def get(self):
        return self._getter()


SUPPORTED_SIZES = ("900x2000", "1080x2400", "720x1600")   # agent/geometry_profiles.json


def _adb_out(serial: str, *cmd: str, timeout: float = 6.0) -> str:
    try:
        r = subprocess.run([str(L.ADB_EXE), "-s", serial, "shell", *cmd], capture_output=True, text=True,
                           timeout=timeout, creationflags=L.CREATE_NO_WINDOW)
        return r.stdout or ""
    except Exception:
        return ""


def _screen_size(serial: str) -> str | None:
    """MuMu's screen size as the game sees it ("Override size" wins over "Physical size")."""
    out = _adb_out(serial, "wm", "size")
    sizes = re.findall(r"(\d+)x(\d+)", out)
    return f"{sizes[-1][0]}x{sizes[-1][1]}" if sizes else None


class Api(L.ReaderMixin):

    def __init__(self) -> None:
        self._window = None
        self._lock = threading.Lock()
        self._logs: list[dict] = []
        self._log_id = 0
        self._cfg = dict(DEFAULT_CFG)
        self._world_models: dict[str, str] = {}
        self._prefs: dict = {}
        self._load_prefs()

        # Shims used by the reused kylmaro_core methods
        self._adb_serial_var = _Var(lambda: str(self._cfg["adb"]))
        self._probe_port_var = _Var(lambda: int(self._cfg["port"]))
        self._verify_attest_var = _Var(lambda: True)   # always checked: the switch was removed (Dec 16)
        self._prepare_on_start_var = _Var(lambda: bool(self._cfg["prep"]))
        self._game_target_var = _Var(lambda: WORLD_KEYS[self._cfg["world"]])

        self._all_models: list[dict] = []
        self._model_stats: dict[str, dict] = {}
        self._selected: dict | None = None
        self._active_deck_cids: list[int] = []
        self._last_deck_cids: list[int] = []      # deck of the newest finished match (when idle)
        self._pa_until = 0.0                      # monotonic time of the next Play Again tap
        self._user_stop = False

        self._ai_proc: subprocess.Popen | None = None
        self._overlay_proc: subprocess.Popen | None = None
        self._starting = False
        self._busy_probe = False
        self._session_t0: float | None = None
        self._session_world = "cr"
        self._runs_before: set[str] = set()
        self._wins = self._losses = self._plays = self._streak = self._best = 0
        self._crowns = [0, 0]
        self._live: dict | None = None        # figures of the match being played (compact window)
        self._ui_errors: set[str] = set()
        self._in_match = False                # the bridge found a match (before its first decision)
        self._stop_after = False
        self._run_losses = 0                  # losses in a row since PLAY (the 3-loss brake counts only these)
        self._rating = SR.RatingTracker()     # rating change this session (net + drop from the peak)
        self._fails = SR.FailureCounter()
        self._match_t0: float | None = None
        self._last_viz = 0.0
        self._rule_stop: str | None = None
        self._neural = {"active": False, "act": 0.0, "chosen": None, "elixir": 0.0,
                        "slots": [{"card": f"Slot {i + 1}", "prob": 0.0, "playable": False} for i in range(4)]}
        self._status = {"ai": False, "adb": False, "probe": False, "res": None, "res_ok": None, "cuda": None}
        self._status_seq = 0
        self._cuda: bool | None = None        # None until the check below has run
        self._torch_ok = False
        self._cuda_info = "checking..."
        threading.Thread(target=self._detect_cuda, daemon=True).start()

        self._scan_models()
        self._refresh_last_deck()
        self._log("Kylmaro AI ready. Pick a world on the left, a model, then click PLAY (F5).", "ok")
        threading.Thread(target=self._status_loop, daemon=True).start()
        self._set_overlay()

    # ------------------------------------------------------------------ prefs
    def _load_prefs(self) -> None:
        try:
            self._prefs = json.loads(L.PREFS_PATH.read_text("utf-8")) if L.PREFS_PATH.is_file() else {}
        except Exception:
            self._prefs = {}
        app = self._prefs.get("app")
        if isinstance(app, dict):
            for k, v in app.items():
                if k in DEFAULT_CFG and type(v) is type(DEFAULT_CFG[k]):
                    self._cfg[k] = v
        if not self._cfg.get("emote_btn"):
            self._cfg["emote_btn"] = DEFAULT_CFG["emote_btn"]   # saved empty before the button was measured
        if self._prefs.get("world") in KEY_OF:
            self._cfg["world"] = KEY_OF[self._prefs["world"]]
        if isinstance(self._prefs.get("world_models"), dict):
            self._world_models.update(self._prefs["world_models"])

    def _save_prefs(self, **extra) -> None:
        try:
            prev = json.loads(L.PREFS_PATH.read_text("utf-8")) if L.PREFS_PATH.is_file() else {}
        except Exception:
            prev = {}
        prev["app"] = self._cfg
        prev["world"] = WORLD_KEYS[self._cfg["world"]]
        prev["world_models"] = self._world_models
        prev.update(extra)
        try:
            L.PREFS_PATH.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------------ logs
    def _log(self, text: str, tag: str = "raw") -> None:
        cls = {"ok": "ok", "win": "win", "warn": "w", "err": "err", "play": "play", "system": "sys"}.get(tag, "")
        with self._lock:
            self._log_id += 1
            self._logs.append({"id": self._log_id, "t": time.strftime("%H:%M:%S"), "m": text, "c": cls})
            if len(self._logs) > 3000:
                del self._logs[:1000]

    # ------------------------------------------------------------------ models
    def _scan_models(self) -> None:
        import hashlib
        L.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        models, seen = [], set()
        cache = getattr(self, "_hash_cache", {})
        self._hash_cache = cache
        for p in sorted(p for e in ("*.pt", "*.onnx", "*.npz") for p in L.MODELS_DIR.glob(e)):
            if p.name in seen:
                continue
            seen.add(p.name)
            try:
                st = p.stat()
                key = (str(p), st.st_size, st.st_mtime_ns)
                if key not in cache:
                    h = hashlib.sha256()
                    with open(p, "rb") as fh:
                        for chunk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(chunk)
                    cache[key] = (h.hexdigest(), L.detect_checkpoint_bridge(p))
                sha, bridge = cache[key]
                models.append({"name": p.name, "path": p, "mb": st.st_size / 1048576, "bridge": bridge, "sha256": sha})
            except Exception:
                continue
        self._all_models = models
        self._model_stats = self._compute_model_stats()
        self._refresh_deck_stats()
        want = self._world_models.get(WORLD_KEYS[self._cfg["world"]])
        self._pick_model(want)

    def _filtered_models(self) -> list[dict]:
        b = self._cfg["bridge"]
        return [m for m in self._all_models if b == L.BRIDGE_ALL or m["bridge"] == b]

    def _pick_model(self, name: str | None) -> None:
        pool = self._filtered_models()
        sel = next((m for m in pool if m["name"] == name), None)
        sel = sel or next((m for m in pool if m["name"] == "v15-general-migrated-16635.pt"), None) or (pool[0] if pool else None)
        self._selected = sel

    def _model_row(self, m: dict) -> dict:
        tag, cls, _ = L.bridge_meta(m["bridge"])
        deck, _ = L.expected_deck_for_model(m["name"], m["bridge"])
        st = self._model_stats.get(m["name"])
        rec = f"{st['wins']}W {st['losses']}L" if st and st["games"] else "—"
        return {"name": m["name"], "bridge": m["bridge"], "tag": tag, "cls": cls, "deck": deck, "best": self._best_deck(m["name"]),
                "note": L.model_note(m["name"]), "creator": L.model_creator(m["name"]),
                "mb": round(m["mb"], 1), "record": rec}

    def _refresh_deck_stats(self) -> None:
        """Live wins / losses of every model with every deck it played (read once per model scan)."""
        stats: dict = {}
        for rp in list(L.RUNS_DIR.glob("*/*/result.json")) + list(L.RUNS_DIR.glob("*/result.json")):
            try:
                d = json.loads(rp.read_text("utf-8"))
                if d.get("won") is not None and d.get("checkpoint") and len(d.get("deck") or ()) == 8:
                    s = stats.setdefault((d["checkpoint"], frozenset(int(x) for x in d["deck"])), [0, 0])
                    s[0 if d["won"] else 1] += 1
            except Exception:
                continue
        self._deck_stats = stats

    def _best_cards(self, name: str) -> dict:
        """The exact cards of the model's best deck and its live record with them."""
        cards = L.best_deck_cards(name)
        ids = [c for c, _ in cards]
        w, lo = getattr(self, "_deck_stats", {}).get((name, frozenset(ids)), (0, 0))
        return {"cards": _deck_cards(ids, [f for _, f in cards]) if ids else [],
                "rec": f"Live with this deck: {w}W {lo}L ({w * 100 // (w + lo)}%)" if w + lo else ""}

    def _best_deck(self, name: str) -> str:
        return L.best_deck_for_model(name, (self._model_deck(name) or {}).get("name"))

    @staticmethod
    def _model_deck(name: str) -> dict | None:
        """Deck a model was trained on, from models/<model>.deck.json ({"name", "card_ids"}), if any."""
        f = L.MODELS_DIR / (Path(name).stem + ".deck.json")
        try:
            d = json.loads(f.read_text("utf-8"))
            ids = [int(x) for x in d.get("card_ids") or ()]
            return {"name": str(d.get("name") or "custom deck"), "ids": ids} if len(ids) == 8 else None
        except Exception:
            return None

    def _player_deck(self) -> list[int]:
        return self._active_deck_cids or self._last_deck_cids

    def _refresh_last_deck(self) -> None:
        """Deck of the newest finished match on this world (what the player is running when idle)."""
        try:
            wmap = json.loads(WORLD_MAP_PATH().read_text("utf-8")) if WORLD_MAP_PATH().is_file() else {}
            found = (list(L.RUNS_DIR.glob("*/*/result.json")) + list(L.RUNS_DIR.glob("*/result.json"))
                     if L.RUNS_DIR.is_dir() else [])
            for rp in sorted(found, key=lambda q: q.stat().st_mtime, reverse=True)[:40]:
                session = rp.relative_to(L.RUNS_DIR).parts[0]
                if wmap.get(session, "cr") != self._cfg["world"]:
                    continue
                deck = json.loads(rp.read_text("utf-8")).get("deck") or []
                if len(deck) == 8:
                    self._last_deck_cids = [int(x) for x in deck]
                    return
            self._last_deck_cids = []
        except Exception:
            pass

    def _model_warning(self) -> dict | None:
        """Warn when the selected model was not trained on the deck being played."""
        info, deck = self._selected, set(self._player_deck())
        if info is not None and info.get("bridge") == getattr(L, "BRIDGE_ROYALEFISH", None):
            # The RoyaleFish author forbids ladder use; the bridge never presses Battle with this model.
            return {"text": "⚠ This model should only be played against in friendly battles. The AI won't press "
                            "Battle or Play Again: start each friendly battle yourself.", "switch": None}
        if info is None or len(deck) != 8:
            return None
        mine = self._model_deck(info["name"])
        if mine is not None:
            if len(deck & set(mine["ids"])) >= 7:
                return None
            return {"text": f"⚠ This model was trained on {mine['name']}, not the deck you are playing.",
                    "switch": None}
        for m in self._filtered_models():
            md = self._model_deck(m["name"])
            if md is not None and len(deck & set(md["ids"])) >= 7:
                return {"text": f"⚠ This model wasn't trained on your deck. {m['name']} was ({md['name']}).",
                        "switch": m["name"]}
        return None

    def _deck_banner(self) -> dict:
        info = self._selected
        if info is None:
            return {"text": "Select a model to see its trained deck", "kind": "mut"}
        md = self._model_deck(info["name"])
        if md is not None:
            return {"text": f"✓ Trained deck: {md['name']}", "kind": "acc"}
        prof = self._cfg["deck"]
        if prof == L.DECK_GRAVEYARD:
            arch, req = "Graveyard", {L.GRAVEYARD_CID}
        elif prof == L.DECK_ANY:
            arch, req = "Any / Custom", set()
        else:
            arch, req = L.expected_deck_for_model(info["name"], info["bridge"])
        if self._active_deck_cids and req:
            if req.issubset(set(self._active_deck_cids)):
                return {"text": f"✓ Active MuMu deck matches {arch}", "kind": "ok"}
            return {"text": f"⚠ Deck mismatch — model expects {arch}", "kind": "bad"}
        return {"text": f"✓ Trained deck: {arch}", "kind": "acc"}

    # ------------------------------------------------------------------ status
    def _status_loop(self) -> None:
        while True:
            try:
                serial = str(self._cfg["adb"]) or L.DEFAULT_ADB_SERIAL
                target = WORLD_KEYS[self._cfg["world"]]
                adb_ok = L.adb_connected(serial)
                if not adb_ok and self._cfg["adb_auto"] and not self._running():
                    found = L.running_instances()
                    if len(found) > 1:                      # several running: the only one that has the game, else the user picks
                        found = [i for i in (SC.instance_with_game(found, target),) if i]
                    if len(found) == 1 and found[0][1] != serial:
                        serial = self._cfg["adb"] = found[0][1]
                        self._save_prefs()
                        self._log(f"Found MuMu by itself: {found[0][0]} at {serial}.", "ok")
                        adb_ok = L.adb_connected(serial)
                pr_ok = L.probe_attest_ok(port=int(self._cfg["port"]), timeout=1.0, target_game=target)[0] if adb_ok else False
                res = _screen_size(serial) if adb_ok else None
                self._status = {"ai": self._selected is not None, "adb": adb_ok, "probe": pr_ok, "res": res,
                                "res_ok": (res in SUPPORTED_SIZES) if res else None, "cuda": self._cuda}
            except Exception:
                pass
            for _ in range(40):
                time.sleep(0.1)
                if self._status_seq:
                    self._status_seq = 0
                    break

    # ------------------------------------------------------------------ world/run mapping
    def _session_dirs(self) -> set[str]:
        if not L.RUNS_DIR.is_dir():
            return set()
        return {p.name for p in L.RUNS_DIR.iterdir() if p.is_dir()}

    def _tag_new_runs(self) -> None:
        new = self._session_dirs() - self._runs_before
        if not new:
            return
        try:
            m = json.loads(WORLD_MAP_PATH().read_text("utf-8")) if WORLD_MAP_PATH().is_file() else {}
        except Exception:
            m = {}
        for d in new:
            m[d] = self._session_world
        try:
            WORLD_MAP_PATH().write_text(json.dumps(m, indent=2), encoding="utf-8")
        except Exception:
            pass
        self._runs_before |= new

    def _running(self) -> bool:
        return self._starting or (self._ai_proc is not None and self._ai_proc.poll() is None)

    # ================================================================== JS API
    @_safe(dict)
    def init(self) -> dict:
        snap = self.poll(0)
        snap["cfg"] = self._cfg
        snap["models"] = [self._model_row(m) for m in self._all_models]
        snap["bridges"] = list(BRIDGES)
        snap["decks"] = list(DECKS)
        snap["version"] = "1.0"
        return snap

    @_safe(dict)
    def poll(self, since: int = 0) -> dict:
        with self._lock:
            logs = [e for e in self._logs if e["id"] > since][-400:]
        running = self._running()
        total = self._wins + self._losses
        sel = self._selected
        hero = None
        if sel is not None:
            tag, cls, _ = L.bridge_meta(sel["bridge"])
            st = self._model_stats.get(sel["name"])
            hist = (f"History {st['wins']}W {st['losses']}L · {st['wins'] * 100 // st['games']}% WR"
                    if st and st["games"] else "History: no matches yet")
            hero = {"bridge": f"{tag} ({cls})", "model": sel["name"], "mb": round(sel["mb"], 1), "hist": hist,
                    "best": self._best_deck(sel["name"]), "note": L.model_note(sel["name"]),
                    "creator": L.model_creator(sel["name"]),
                    "mode_note": L.mode_note(sel["bridge"]), "best_cards": self._best_cards(sel["name"])}
        return {
            "logs": logs,
            "running": running,
            "starting": self._starting,
            "busy_probe": self._busy_probe,
            "world": self._cfg["world"],
            "elapsed": int(time.monotonic() - self._session_t0) if (running and self._session_t0) else 0,
            "status": self._status,
            "session": {"wins": self._wins, "losses": self._losses, "games": total, "plays": self._plays,
                        "streak": self._streak, "best": self._best, "crowns": self._crowns},
            "live": self._live,
            "in_match": self._in_match,
            "stop_after": self._stop_after,
            "rules": {**self._rating.as_dict(), "ladder": self._cfg["ladder"], "fails": self._fails.count,
                      "stop": self._rule_stop},
            "neural": self._neural,
            "selected": sel["name"] if sel else None,
            "filtered": [m["name"] for m in self._filtered_models()],
            "hero": hero,
            "deck": self._deck_banner(),
            "mwarn": self._model_warning(),
            "pa_left": (max(0, int(round(self._pa_until - time.monotonic())))
                        if running and self._pa_until > time.monotonic() else None),
        }

    @_safe(lambda: {"ok": False})
    def open_creator(self, name: str) -> dict:
        """Opens the page of a model's original creator (only the addresses written in kylmaro_core)."""
        url = L.model_creator(str(name))["url"]
        if url:
            os.startfile(url)
        return {"ok": bool(url)}

    @_safe(lambda: {"ok": False})
    def set_world(self, key: str) -> dict:
        if key not in WORLD_KEYS or key == self._cfg["world"]:
            return {"ok": True}
        if self._running():
            self._log("Stop the current session before switching worlds.", "warn")
            return {"ok": False}
        old = WORLD_KEYS[self._cfg["world"]]
        if self._selected:
            self._world_models[old] = self._selected["name"]
        self._cfg["world"] = key
        self._refresh_last_deck()
        target = WORLD_KEYS[key]
        self._pick_model(self._world_models.get(target) or (self._selected or {}).get("name"))
        self._save_prefs()
        self._set_title()
        self._log(f"Active world → {target} — cleaning up the other probe…", "ok")
        serial, port = str(self._cfg["adb"]), int(self._cfg["port"])

        def _bg() -> None:
            try:
                self._cleanup_other_probe(target, serial, port)
            except Exception:
                pass
            self._status_seq = 1
        threading.Thread(target=_bg, daemon=True).start()
        return {"ok": True}

    @_safe(lambda: {"ok": False})
    def set_cfg(self, key: str, value) -> dict:
        if key not in DEFAULT_CFG or key in ("world", "compact"):
            return {"ok": False}
        want = type(DEFAULT_CFG[key])
        if value is None or (want is not str and isinstance(value, str)):
            return {"ok": False, "value": self._cfg[key]}
        try:
            value = want(value)
        except Exception:
            return {"ok": False, "value": self._cfg[key]}
        if key == "matches":
            value = max(1, min(9999, value))
        elif key == "port":
            if not 1 <= value <= 65535:
                return {"ok": False, "value": self._cfg[key]}
        elif key == "adb":
            value = value.strip()
            self._cfg["adb_auto"] = not value          # an address typed by hand is never replaced; empty = find it again
            value = value or L.DEFAULT_ADB_SERIAL
        elif key == "dev" and value not in ("auto", "cuda", "cpu"):
            return {"ok": False}
        elif key == "dev" and value == "cuda" and self._cuda is not True:
            msg = ("This device can't use CUDA: " + self._cuda_info) if self._cuda is False else \
                  "Still checking whether this device can use CUDA: try again in a few seconds."
            self._log(msg, "warn")
            return {"ok": False, "value": self._cfg[key], "msg": msg}
        elif key == "mode" and value not in ("Hybrid", "Deterministic", "Stochastic"):
            return {"ok": False}
        elif key == "bridge" and value not in BRIDGES:
            return {"ok": False}
        elif key == "deck" and value not in DECKS:
            return {"ok": False}
        elif key == "emotes" and value not in EM.MODE_NAMES:
            return {"ok": False}
        elif key == "emote_btn":
            value = value.replace(" ", "")
            parts = value.split(",")
            if value and not (len(parts) == 2 and all(x.isdigit() and int(x) < 4000 for x in parts)):
                return {"ok": False, "value": self._cfg[key]}
        elif key == "ladder" and value not in SR.LADDERS:
            return {"ok": False}
        elif key == "drop_from" and value not in ("peak", "start"):
            return {"ok": False}
        elif key in _RULE_INTS:
            value = max(-99999 if key.endswith("_cur") else 0, min(99999, value))
        elif key in ("pa_min", "pa_max"):
            value = max(0, min(120, value))
        elif key == "timeout_s":
            value = 0 if value <= 0 else max(60, min(1800, value))
        elif key == "accent" and value not in ("ice", "world"):
            return {"ok": False}
        elif key == "theme" and value not in ("frost", "midnight"):
            return {"ok": False}
        self._cfg[key] = value
        if key == "pa_min" and self._cfg["pa_max"] < value:
            self._cfg["pa_max"] = value
        elif key == "pa_max" and self._cfg["pa_min"] > value:
            self._cfg["pa_min"] = value
        if key == "bridge":
            self._pick_model(self._selected["name"] if self._selected else None)
            if self._selected:  # the bridge choice can change the model: remember it for this world
                self._world_models[WORLD_KEYS[self._cfg["world"]]] = self._selected["name"]
        if key == "top":
            _set_topmost(bool(value))
        if key in ("overlay", "lines"):
            self._set_overlay()
        if key in ("adb", "port"):
            self._status_seq = 1
        self._save_prefs()
        return {"ok": True, "value": value}

    @_safe(lambda: {"ok": False})
    def select_model(self, name: str) -> dict:
        m = next((m for m in self._all_models if m["name"] == name), None)
        if m is None:
            return {"ok": False}
        if self._cfg["bridge"] != L.BRIDGE_ALL and m["bridge"] != self._cfg["bridge"]:
            self._cfg["bridge"] = L.BRIDGE_ALL
        self._selected = m
        self._world_models[WORLD_KEYS[self._cfg["world"]]] = name
        self._save_prefs()
        self._log(f"Model for {WORLD_KEYS[self._cfg['world']]} → {name}", "ok")
        return {"ok": True}

    @_safe(list)
    def models(self) -> list[dict]:
        self._scan_models()
        return [self._model_row(m) for m in self._all_models]

    @_safe(lambda: {"ok": False})
    def import_model(self) -> dict:
        res = _open_pt_dialog(L.MODELS_DIR)
        if not res:
            return {"ok": False}
        src = Path(res)
        if not src.is_file():
            return {"ok": False}
        dst = L.MODELS_DIR / src.name
        try:
            L.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            if dst.resolve() != src.resolve():
                shutil.copy2(src, dst)
            self._scan_models()
            self.select_model(dst.name)
            self._log(f"Model imported: {dst.name} (bridge: {L.detect_checkpoint_bridge(dst)})", "ok")
            return {"ok": True}
        except Exception as err:
            self._log(f"Unable to import model: {err}", "err")
            return {"ok": False}

    @_safe(lambda: {"ok": False})
    def ui_error(self, text: str) -> dict:
        """A display error in the window, shown once in the activity log so it can be reported."""
        msg = str(text)[:300]
        if msg not in self._ui_errors:
            self._ui_errors.add(msg)
            self._log(f"Display error: {msg}", "warn")
        return {"ok": True}

    @_safe(lambda: {"ok": False})
    def open_folder(self, which: str) -> None:
        d = L.MODELS_DIR if which == "models" else L.RUNS_DIR
        d.mkdir(parents=True, exist_ok=True)
        os.startfile(str(d))
        return {"ok": True}

    @_safe(None)
    # ------------------------------------------------------------------ deck copy
    def parse_deck(self, text: str) -> dict:
        d = _parse_deck_link(text)
        return {"ok": True, "cards": d["cards"]} if d else {"ok": False, "error": "No deck in this link"}

    def copy_deck(self, text: str) -> dict:
        d = _parse_deck_link(text)
        if not d:
            return {"ok": False, "error": "No deck found: use a deck's Copy Deck link"}
        if self._running():
            return {"ok": False, "error": "Stop the AI first: copying a deck opens the game's deck screen"}
        serial = str(self._cfg["adb"]) or L.DEFAULT_ADB_SERIAL
        if not L.adb_connected(serial):
            return {"ok": False, "error": "MuMu not detected (ADB)"}
        last = getattr(self, "_last_copy", (None, 0.0))
        if last[0] == d["url"] and time.time() - last[1] < 5:
            return {"ok": True, "names": "already sent", "cards": d["cards"]}
        world = self._cfg["world"]
        pkg = GAME_PACKAGES.get(world, GAME_PACKAGES["cr"])
        try:
            r = subprocess.run([str(L.ADB_EXE), "-s", serial, "shell",
                                f"am start -a android.intent.action.VIEW -p {pkg} -d '{d['url']}'"],
                               capture_output=True, text=True, timeout=15, creationflags=L.CREATE_NO_WINDOW)
            out = (r.stdout + r.stderr).strip()
            ok = r.returncode == 0 and "Error" not in out
        except Exception as err:
            ok, out = False, str(err)
        self._last_copy = (d["url"], time.time()) if ok else (None, 0.0)
        names = ", ".join(c["name"] for c in d["cards"][:4]) + "…"
        if not ok:
            why = "the game does not accept copy links" if "unable to resolve" in out.lower() else out[-160:]
            self._log(f"Deck copy failed: {why}", "err")
            return {"ok": False, "error": f"Not sent: {why}"}
        try:
            path = COPIED_DECKS_PATH()
            items = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
            items = [x for x in items if x.get("ids") != d["ids"]]
            items.insert(0, {"ids": d["ids"], "url": d["url"], "world": world, "t": time.strftime("%Y-%m-%d %H:%M")})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(items[:40], indent=1), encoding="utf-8")
        except Exception:
            pass
        self._log(f"Deck sent to MuMu: {', '.join(c['name'] for c in d['cards'])}", "ok")
        if self._window is not None:
            try:
                self._window.evaluate_js("window.__deckCopied&&window.__deckCopied()")
            except Exception:
                pass
        return {"ok": True, "names": names, "cards": d["cards"]}

    def copied_decks(self) -> list:
        try:
            items = json.loads(COPIED_DECKS_PATH().read_text(encoding="utf-8"))
        except Exception:
            return []
        out = []
        for x in items:
            d = _parse_deck_link(x.get("url", ""))
            if d:
                out.append({"cards": d["cards"], "url": d["url"], "t": x.get("t", ""), "world": x.get("world", "cr")})
        return out

    def _set_rapi_decks(self, page, title, items) -> dict:
        """Decks harvested from a RoyaleAPI page (data from the site: every field is checked)."""
        def num(v):
            try:
                v = float(v)
                return v if v == v and abs(v) < 1e9 else None
            except (TypeError, ValueError):
                return None
        decks = []
        for it in (items or [])[:60]:
            if not isinstance(it, dict):
                continue
            d = _parse_deck_link(it.get("link"))
            if not d:
                continue
            forms = it.get("forms") if isinstance(it.get("forms"), list) else []
            ks = it.get("keys") if isinstance(it.get("keys"), list) else []
            if len(ks) == 8 and all(isinstance(k, str) and len(k) < 40 for k in ks):
                import re as _re
                pairs = [(_split_key(k)[0], i) for k, i in zip(ks, d["ids"]) if _re.fullmatch(r"[a-z0-9-]+", k)]
                if len(pairs) == 8:
                    _learn_card_keys(pairs)
            cards = []
            for i, c in enumerate(d["cards"]):
                f = forms[i] if i < len(forms) and forms[i] in (0, 1, 2) else 0
                cards.append({"id": c["id"], "form": f, "name": _FORM_PREFIX.get(f, "") + c["name"]})
            decks.append({"url": d["url"], "cards": cards, "name": str(it.get("name") or "")[:60],
                          "elixir": num(it.get("elixir")), "win": num(it.get("win")), "usage": num(it.get("usage")),
                          "games": num(it.get("games")), "rating": num(it.get("rating"))})
        if not decks:
            return {"ok": False}
        page = str(page or "")
        data = {"page": page if page.startswith("https://royaleapi.com/") else ROYALEAPI_URL,
                "title": str(title or "")[:80], "t": time.strftime("%H:%M"), "decks": decks}
        self._rapi_decks = data
        try:
            (L.RUNS_DIR / "royaleapi_decks.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        except Exception:
            pass
        ev = getattr(self, "_rapi_loaded", None)
        if ev is not None:
            ev.set()
        if self._window is not None:
            try:
                self._window.evaluate_js("window.__rapiDecks&&window.__rapiDecks()")
            except Exception:
                pass
        return {"ok": True, "n": len(decks)}

    def rapi_decks(self) -> dict:
        data = getattr(self, "_rapi_decks", None)
        if data is None:
            try:
                data = json.loads((L.RUNS_DIR / "royaleapi_decks.json").read_text(encoding="utf-8"))
            except Exception:
                data = {"decks": []}
            self._rapi_decks = data
        return data

    def load_rapi_decks(self) -> dict:
        """Load RoyaleAPI's popular decks in a hidden window, read them, close it (about 10-30 s)."""
        import webview
        self._rapi_loaded = threading.Event()
        win = webview.create_window("RoyaleAPI (loading)", ROYALEAPI_URL, js_api=_DeckBridge(self), hidden=True,
                                    width=1280, height=860)

        def _inject():
            try:
                win.evaluate_js(_RAPI_JS)
            except Exception:
                pass

        win.events.loaded += _inject
        ok = self._rapi_loaded.wait(60)
        self._rapi_loaded = None
        try:
            win.destroy()
        except Exception:
            pass
        if not ok:
            return {"ok": False, "error": "RoyaleAPI did not answer: try Open RoyaleAPI"}
        return {"ok": True, "n": len(self.rapi_decks().get("decks", []))}

    def open_royaleapi(self) -> dict:
        import webview
        win = getattr(self, "_rapi_win", None)
        if win is not None:
            try:
                win.restore(); win.show()
                return {"ok": True}
            except Exception:
                self._rapi_win = None
        win = webview.create_window("RoyaleAPI — blue button: copy the link · orange button: send to MuMu", ROYALEAPI_URL,
                                    js_api=_DeckBridge(self), width=1280, height=860, background_color="#0e1116")

        def _inject():
            try:
                win.evaluate_js(_RAPI_JS)
            except Exception:
                pass

        def _closed():
            self._rapi_win = None

        win.events.loaded += _inject
        win.events.closed += _closed
        self._rapi_win = win
        return {"ok": True}

    def history(self) -> dict:
        """Matches of the current world (runs without a world tag are legacy Clash Royale runs)."""
        self._model_stats = self._compute_model_stats()
        try:
            wmap = json.loads(WORLD_MAP_PATH().read_text("utf-8")) if WORLD_MAP_PATH().is_file() else {}
        except Exception:
            wmap = {}
        world = self._cfg["world"]
        sha_to_name = {m["sha256"]: m["name"] for m in self._all_models if m.get("sha256")}
        # results live at runs/<session>/[match_NN/]result.json: a shallow search avoids walking every frame folder
        found = list(L.RUNS_DIR.glob("*/*/result.json")) + list(L.RUNS_DIR.glob("*/result.json")) if L.RUNS_DIR.is_dir() else []
        files = sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
        rows, cmp, by_deck, by_mode = [], {}, {}, {}
        deck_of: dict = {}
        for rp in files:
            try:
                session = rp.relative_to(L.RUNS_DIR).parts[0]
                if wmap.get(session, "cr") != world:
                    continue
                d = json.loads(rp.read_text("utf-8"))
                won = d.get("won")
                mname = d.get("checkpoint")
                if not mname:
                    sha = d.get("checkpoint_sha256")
                    if not sha and (rp.parent / "identity.json").is_file():
                        sha = json.loads((rp.parent / "identity.json").read_text("utf-8")).get("checkpoint_sha256")
                    mname = sha_to_name.get(sha, "older / unknown")
                ck = (mname, d.get("bridge"))
                if ck not in deck_of:  # opening each model file per match was most of the page's load time
                    bridge = d.get("bridge") or (L.detect_checkpoint_bridge(L.MODELS_DIR / mname)
                                                 if (L.MODELS_DIR / mname).is_file() else L.BRIDGE_LIGHT_V4)
                    deck_of[ck] = L.expected_deck_for_model(mname, bridge)[0]
                deck = deck_of[ck]
                cards = _deck_cards(d.get("deck") or (), d.get("deck_forms"))
                deck_key = "|".join(f"{c['id']}:{c['form']}" for c in sorted(cards, key=lambda c: c["id"]))
                mode = _mode_label(d)
                try:
                    dfn = json.loads((rp.parent / "defense.json").read_text("utf-8"))
                except Exception:
                    dfn = {}
                plc = d.get("placement") or {}
                rows.append({"hp_wait": dfn.get("hp_lost_while_waiting"), "hp_lost": dfn.get("tower_hp_lost"),
                             "slow": dfn.get("reaction_slow_count"), "react": dfn.get("reaction_median_s"),
                             "emotes": d.get("emotes_sent"), "emote_mode": d.get("emote_mode"),
                             "presel": d.get("preselect"),
                             "off_tile": plc.get("off_half_tile"), "landings": plc.get("landings"),
                             "late": plc.get("late_median_ticks")})
                rows[-1].update({"won": won, "model": mname, "deck": deck, "cards": cards, "deck_key": deck_key,
                             "mode": mode, "crowns": _my_crowns(d.get("crowns"), d.get("owner")),
                             "plays": f"{d.get('confirmed_plays')}/{d.get('plays')}",
                             "elixir": d.get("avg_elixir"),
                             "played": dt.datetime.fromtimestamp(rp.stat().st_mtime).strftime("%Y-%m-%d %H:%M")})
                if won is not None:
                    c = cmp.setdefault(mname, [0, 0])
                    c[0 if won else 1] += 1
                    if deck_key:
                        dk = by_deck.setdefault(deck_key, {"cards": cards, "w": 0, "l": 0})
                        dk["w" if won else "l"] += 1
                    md = by_mode.setdefault(mode, [0, 0])
                    md[0 if won else 1] += 1
            except Exception:
                pass
        w = sum(1 for r in rows if r["won"] is True)
        lo = sum(1 for r in rows if r["won"] is False)
        best = cur = 0
        for r in reversed(rows):
            if r["won"] is True:
                cur += 1
                best = max(best, cur)
            elif r["won"] is False:
                cur = 0
        cmp_list = sorted(([n, a, b] for n, (a, b) in cmp.items()), key=lambda x: -(x[1] + x[2]))
        decks = sorted(({"key": k, **v} for k, v in by_deck.items()), key=lambda x: -(x["w"] + x["l"]))
        modes = sorted(([m, a, b] for m, (a, b) in by_mode.items()), key=lambda x: -(x[1] + x[2]))
        return {"rows": rows[:5000], "wins": w, "losses": lo, "best": best, "cmp": cmp_list,
                "decks": decks, "modes": modes}

    @_safe(lambda: {"ok": False})
    def _detect_cuda(self) -> None:
        """Ask the AI's own Python (the one the bridge runs) whether PyTorch can use CUDA on this PC."""
        try:
            r = subprocess.run([str(L.PYTHON_EXE), "-c",
                                "import torch;ok=torch.cuda.is_available();print(int(ok));"
                                "print(torch.cuda.get_device_name(0) if ok else torch.__version__)"],
                               capture_output=True, text=True, timeout=180, creationflags=L.CREATE_NO_WINDOW)
            lines = (r.stdout or "").split("\n")
            self._torch_ok = r.returncode == 0 and lines[0].strip() in ("0", "1")
            if not self._torch_ok:
                raise RuntimeError((r.stderr or "no answer").strip().split("\n")[-1][:160])
            self._cuda = lines[0].strip() == "1"
            info = lines[1].strip() if len(lines) > 1 else ""
            if self._cuda:
                self._cuda_info = info
            elif "+cpu" in info:
                self._cuda_info = f"the installed PyTorch ({info}) is CPU-only."
            else:
                self._cuda_info = f"no NVIDIA GPU usable by PyTorch {info} was found."
        except Exception as err:
            self._cuda, self._cuda_info = False, f"PyTorch did not start ({err})."
        if self._cuda is False and self._cfg.get("dev") == "cuda":
            self._cfg["dev"] = "auto"           # a saved CUDA choice would only fall back to CPU anyway
            self._save_prefs()
        self._status_seq = 1

    @_safe(lambda: {"ok": False, "items": []})
    def check_setup(self) -> dict:
        """One click: everything the AI needs, each with a plain fix (setup_check.py). Read-only: it changes nothing."""
        items = SC.run(str(self._cfg["adb"]) or L.DEFAULT_ADB_SERIAL, WORLD_KEYS[self._cfg["world"]], int(self._cfg["port"]), self._selected)
        if self._cuda is None:
            ok, detail = None, "still checking PyTorch..."
        else:
            ok = self._torch_ok
            detail = (f"CUDA available ({self._cuda_info})" if self._cuda else f"runs on the processor: {self._cuda_info}") if ok else self._cuda_info
        items.append(SC.item("Kylmaro AI", "AI runtime", ok, detail, "Wait a few seconds and check again." if ok is None else "Install Kylmaro AI again."))
        bad = [i["name"] for i in items if i["ok"] is False]
        self._log("Setup check: " + ("everything OK" if not bad else "problems with " + ", ".join(bad)),
                  "ok" if not bad else "warn")
        for i in items:
            if i["ok"] is False:
                self._log(f"  {i['name']}: {i['detail']} -> {i['fix']}", "warn")
        self._status_seq = 1
        return {"ok": not bad, "items": items, "report": SC.report(items, WORLD_KEYS[self._cfg["world"]])}

    def test_adb(self) -> dict:
        ok = L.adb_connected(str(self._cfg["adb"]))
        self._log(f"ADB test ({self._cfg['adb']}): {'connected' if ok else 'offline'}", "ok" if ok else "err")
        self._status_seq = 1
        return {"ok": ok}

    @_safe(lambda: {"ok": False})
    def prepare_probe(self) -> dict:
        if self._busy_probe or self._running():
            return {"ok": False}
        self._busy_probe = True

        def _w() -> None:
            try:
                self._ensure_probe_ready()
            except Exception as err:
                self._log(f"Probe preparation failed: {err}", "err")
            finally:
                self._busy_probe = False
                self._status_seq = 1
        threading.Thread(target=_w, daemon=True).start()
        return {"ok": True}

    @_safe(lambda: {"ok": False})
    def toggle_ai(self) -> dict:
        if self._running():
            self._user_stop = True
            return self.stop_ai()
        self._user_stop = False
        return self.start_ai()

    def _notify(self, title: str, body: str) -> None:
        """Windows toast notification (WinRT through PowerShell; no extra package)."""
        if not self._cfg.get("notify", True):
            return
        def esc(t: str) -> str:
            return (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                     .replace('"', "&quot;").replace("'", "''"))
        ps = ("[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime]|Out-Null;"
              "[Windows.Data.Xml.Dom.XmlDocument,Windows.Data.Xml.Dom,ContentType=WindowsRuntime]|Out-Null;"
              "$x=New-Object Windows.Data.Xml.Dom.XmlDocument;"
              f"$x.LoadXml('<toast><visual><binding template=\"ToastGeneric\"><text>Kylmaro AI · {esc(title)}</text>"
              f"<text>{esc(body)}</text></binding></visual></toast>');"
              "$id='{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
              "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show("
              "[Windows.UI.Notifications.ToastNotification]::new($x))")
        try:
            subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=L.CREATE_NO_WINDOW)
        except Exception:
            pass

    @_safe(lambda: {"ok": False})
    def test_notify(self) -> dict:
        was, self._cfg["notify"] = self._cfg.get("notify", True), True
        self._notify("Test", "Notifications work. Stop rules will show up like this.")
        self._cfg["notify"] = was
        return {"ok": True}

    @_safe(lambda: {"ok": False})
    def stop_after_match(self, on: bool) -> dict:
        self._stop_after = bool(on) and self._running() and self._live is not None
        if self._stop_after:
            self._log("The AI will stop after this match.", "system")
        return {"ok": self._stop_after == bool(on)}

    @_safe(lambda: {"ok": False})
    def set_compact(self, on: bool) -> dict:
        on = bool(on)
        if on == self._cfg["compact"] or self._window is None:
            return {"ok": True, "value": self._cfg["compact"]}
        self._save_geometry()
        self._cfg["compact"] = on
        geo = self._geometry(on)
        _resize_window(self._window, (geo["w"], geo["h"]), COMPACT_MIN if on else FULL_MIN,
                       (geo["x"], geo["y"]) if "x" in geo else None)
        self._save_prefs()
        return {"ok": True, "value": on}

    def _geometry(self, compact: bool) -> dict:
        geo = self._prefs.get("compact_window" if compact else "app_window")
        geo = dict(geo) if isinstance(geo, dict) else {}
        low, size = (COMPACT_MIN, COMPACT_SIZE) if compact else (FULL_MIN, (1366, 768))
        tall = size[1] if compact else low[1]          # the compact layout needs its full height
        out = {"w": max(low[0], int(geo.get("w", size[0]))), "h": max(tall, int(geo.get("h", size[1])))}
        if "x" in geo and "y" in geo and int(geo["x"]) > -5000 and int(geo["y"]) > -5000:
            out.update(x=int(geo["x"]), y=int(geo["y"]))
        return out

    def _save_geometry(self) -> None:
        try:
            geo = _window_geometry()
        except Exception:
            return                            # minimised or maximised: keep the last good one
        if geo["x"] > -5000 and geo["y"] > -5000 and (self._cfg["compact"] or (geo["w"] >= 800 and geo["h"] >= 500)):
            key = "compact_window" if self._cfg["compact"] else "app_window"
            self._prefs[key] = geo
            self._save_prefs(**{key: geo})

    @_safe(lambda: {"ok": False})
    def stop_ai(self) -> dict:
        proc = self._ai_proc
        if proc is not None and proc.poll() is None:
            self._log("Stopped by user. Bridge detached.", "system")
            try:
                proc.terminate()
            except Exception:
                pass
        return {"ok": True}

    @_safe(lambda: {"ok": False})
    def start_ai(self) -> dict:
        if self._running():
            return {"ok": False}
        info = self._selected
        if info is None or not info["path"].is_file():
            self._log("Select or import a valid .pt model first.", "err")
            return {"ok": False}
        self._starting = True
        self._stop_after, self._live, self._in_match = False, None, False
        self._run_losses = 0
        self._rating, self._rule_stop = SR.RatingTracker(), None
        self._fails = SR.FailureCounter(limit=int(self._cfg["fail_limit"]))
        self._match_t0, self._last_viz = None, 0.0
        self._session_t0 = time.monotonic()
        self._session_world = self._cfg["world"]
        self._runs_before = self._session_dirs()
        self._log(f"Start requested · {WORLD_KEYS[self._session_world]} · model {info['name']}", "system")
        threading.Thread(target=self._run_session, args=(info,), daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()
        return {"ok": True}

    def _setup_ok_to_play(self) -> bool:
        """The short setup check before a session: says in plain words what is wrong. Only a missing game or root stops it."""
        try:
            serial = str(self._cfg["adb"]) or L.DEFAULT_ADB_SERIAL
            if not L.adb_connected(serial):
                self._log("MuMu is not running, or the address is wrong. Check setup (next to PLAY) finds the right one.", "err")
                return False
            stops, warnings = SC.before_play(serial, WORLD_KEYS[self._cfg["world"]])
        except Exception as err:
            self._log(f"The setup check did not run ({err}): starting anyway.", "warn")
            return True
        for i in warnings:
            self._log(f"{i['name']}: {i['detail']}. {i['fix']}", "warn")
        for i in stops:
            self._log(f"{i['name']}: {i['detail']}. {i['fix']}", "err")
        if stops:
            self._notify("Setup problem", f"{stops[0]['name']}: {stops[0]['fix']}")
        return not stops

    def _run_session(self, info: dict) -> None:
        try:
            if not self._setup_ok_to_play() or not self._ensure_probe_ready():
                return
            c = self._cfg
            cmd = [str(L.PYTHON_EXE), "-u", str(L.BRIDGE_SCRIPT), "--serial", str(c["adb"]),
                   "--port", str(c["port"]), "--checkpoint", str(info["path"]),
                   "--device", c["dev"], "--loop-matches", str(max(1, int(c["matches"])))]
            if c["world"] == "nr":
                cmd += ["--probe", str(L.NULLS_READER_PATH), "--no-strict-gate"]
            if c["mode"] == "Hybrid":
                cmd.append("--hybrid")
            elif c["mode"] == "Stochastic":
                cmd.append("--stochastic")
            if not c["rich"]:
                cmd.append("--no-rich")
            if c["safe"]:
                cmd.append("--allow-unknown-semantics")
            if c["preselect"]:
                cmd.append("--preselect")
            cmd += ["--defend-assist", "on" if c["defend"] else "off"]
            if c["defend_all"]:
                cmd += ["--defend-every-attack", "on"]      # replaces the normal assist for this session
            if c["emotes"] != "off":
                if c["emote_btn"]:
                    cmd += ["--emotes", c["emotes"], "--emote-button", c["emote_btn"]]
                else:
                    self._log("[EMOTE] Emotes are off: set the emote button position in Setup first.", "warn")
            if c["auto"]:
                cmd.append("--auto-ui")
                lo, hi = sorted((int(c["pa_min"]), int(c["pa_max"])))
                if SR.RuleConfig.from_cfg(c).needs_reading and lo < 5:
                    # the end screen must stay up long enough to read the trophy / medal change
                    self._log("[SESSION] Play Again delay raised to 5 s minimum so the rating change can be read.", "system")
                    lo, hi = 5, max(hi, 5)
                if (lo, hi) != (6, 6):
                    cmd += ["--play-again-delay", str(lo), str(hi)]
            # Le bridge ne s'arrete sur une serie de defaites que si l'option est cochee dans l'app.
            cmd += ["--stop-after-losses", "3" if c["stop3"] else "0"]
            env = os.environ.copy()
            env["PYTHONPATH"] = L.PYTHON_ROOT
            env["PYTHONIOENCODING"] = "utf-8"
            self._log(f"Starting bridge {info['bridge']} · model {info['name']} ({info['mb']:.1f} MB)", "ok")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", env=env, cwd=str(L.AGENT_DIR),
                                    creationflags=L.CREATE_NO_WINDOW)
            self._ai_proc = proc
            self._starting = False
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip()
                if line:
                    self._handle_line(line)
            rc = proc.wait()
            self._log(f"AI exited (code {rc}).", "system" if rc == 0 else "warn")
            if not self._user_stop and not self._rule_stop:
                if rc == 0:
                    self._notify("Session finished", f"{self._wins}W {self._losses}L · {self._plays} plays")
                else:
                    self._notify("AI stopped unexpectedly", f"Exit code {rc} · see the session log")
        except Exception as err:
            self._log(f"Failed to launch AI: {err}", "err")
        finally:
            self._starting = False
            self._ai_proc = None
            self._stop_after, self._live, self._in_match = False, None, False
            self._tag_new_runs()
            self._neural = {**self._neural, "active": False, "act": 0.0, "chosen": None}
            self._status_seq = 1

    def _handle_line(self, line: str) -> None:
        if line.startswith("[AUTO-UI] Waiting ") and "s for end-of-match" in line:
            try:
                self._pa_until = time.monotonic() + float(line.split()[2].rstrip("s"))
            except (ValueError, IndexError):
                pass
        if line.startswith("AI side = "):
            self._pa_until = 0.0
            self._in_match = True
            self._match_t0 = self._last_viz = time.monotonic()
        if line.startswith("MATCH ") and " interrupted: " in line:
            self._on_interrupted(line.split(" interrupted: ", 1)[1])
        if line.startswith("AI_VIZ = "):
            self._last_viz = time.monotonic()
            try:
                p = json.loads(line.split("=", 1)[1].strip())
                slots = p.get("slots")
                self._live = p.get("live") if isinstance(p.get("live"), dict) else None
                self._neural = {
                    "active": True,
                    "act": max(0.0, min(1.0, float(p.get("act_prob", 0.0)))),
                    "chosen": p.get("chosen_slot"),
                    "elixir": float(p.get("elixir", 0.0)),
                    "slots": slots if isinstance(slots, list) and len(slots) == 4 else self._neural["slots"],
                }
            except Exception:
                pass
            return
        if line.startswith("DECK_ACTIVE = "):
            try:
                self._active_deck_cids = [int(x) for x in json.loads(line.split("=", 1)[1].strip())]
            except Exception:
                pass
            return
        if line.startswith("{") and '"terminated"' in line:
            try:
                res = json.loads(line)
                won = res.get("won")
                if won is True:
                    self._wins += 1
                    self._streak = self._streak + 1 if self._streak >= 0 else 1
                    self._best = max(self._best, self._streak)
                    tag, status = "win", "✅ WIN"
                    self._run_losses = 0
                elif won is False:
                    self._losses += 1
                    self._streak = self._streak - 1 if self._streak <= 0 else -1
                    tag, status = "warn", "❌ LOSS"
                    self._run_losses += 1
                else:
                    tag, status = "info", "🏁 FINISHED"
                self._live, self._in_match = None, False
                self._neural = {**self._neural, "active": False, "act": 0.0, "chosen": None}
                crowns = res.get("crowns")
                if isinstance(crowns, list) and len(crowns) == 2:
                    self._crowns = [self._crowns[0] + int(crowns[0]), self._crowns[1] + int(crowns[1])]
                self._plays += int(res.get("confirmed_plays") or res.get("plays") or 0)
                self._log(f"Match finished → {status} | plays {res.get('confirmed_plays')}/{res.get('plays')} | "
                          f"avg elixir {res.get('avg_elixir')}", tag)
                if self._stop_after:
                    self._stop_after = False
                    self.stop_ai()
                self._tag_new_runs()
                self._model_stats = self._compute_model_stats()
                self._refresh_last_deck()
                if self._cfg["sound"] and L._HAS_WINSOUND:
                    try:
                        L.winsound.MessageBeep(L.winsound.MB_OK)
                    except Exception:
                        pass
                if self._cfg["stop3"] and self._run_losses >= 3:
                    self._log("Safety brake: 3-loss streak reached — stopping AI.", "warn")
                    self._notify("Session stopped", f"Stopped: 3 losses in a row ({self._wins}W {self._losses}L)")
                    self.stop_ai()
                self._match_t0 = None
                if res.get("terminated"):
                    self._fails.reset()
                self._after_match(won)
                return
            except Exception:
                pass
        if "AI side =" in line or "probe attested" in line or "IA = camp" in line or "sonde attestee" in line:
            self._log(line, "ok")
        elif "Played" in line or "PLAY_CARD" in line:
            self._log(line, "play")
        elif "STOP" in line or "ARRET" in line or "Traceback" in line or "Error" in line:
            self._log(line, "err")
        else:
            self._log(line, "raw")

    # ------------------------------------------------------------------ session stop rules
    def _rule_stop_now(self, reason: str) -> None:
        if self._rule_stop or not self._running():
            return
        self._rule_stop = reason
        self._log(f"[SESSION] Stop rule: {reason} — stopping AI.", "warn")
        self._notify("Session stopped", f"Stopped: {reason}")
        self.stop_ai()

    def _after_match(self, won: bool | None) -> None:
        """Update the rating change and check the stop rules. The bridge is waiting on the end screen
        (Play Again delay) meanwhile, so a stop here lands before the next match starts."""
        rc = SR.RuleConfig.from_cfg(self._cfg)
        if rc.ladder == "steps":
            self._apply_delta(rc, SR.step_delta(won))
        elif rc.needs_reading:
            threading.Thread(target=self._read_rating, args=(rc, won), daemon=True).start()

    def _read_rating(self, rc: "SR.RuleConfig", won: bool | None) -> None:
        unit = SR.LADDERS[rc.ladder][1]
        if won is None:
            self._log(f"[SESSION] No winner reported: {unit} change not counted.", "system")
            return
        delta, seen = None, ""
        for wait in (1.2, 1.5):                     # the +/- number animates in: try twice
            time.sleep(wait)
            if not self._running():
                return
            try:
                png = subprocess.run([str(L.ADB_EXE), "-s", str(self._cfg["adb"]), "exec-out", "screencap", "-p"],
                                     capture_output=True, timeout=8, creationflags=L.CREATE_NO_WINDOW).stdout
                delta, seen = SR.read_result_delta(png, won) if png[:4] == b"\x89PNG" else (None, "no screenshot")
            except Exception as err:
                seen = f"error: {err}"
            if delta is not None:
                break
        if delta is None:
            self._rating.unread += 1
            self._log(f"[SESSION] Couldn't read the {unit} change on the end screen ({seen[:80]}).", "warn")
            if rc.floor_on and rc.floor:
                self._rule_stop_now(f"{unit} change unreadable while floor protection is on")
            return
        self._apply_delta(rc, delta)

    def _apply_delta(self, rc: "SR.RuleConfig", delta: int) -> None:
        unit = SR.LADDERS[rc.ladder][1]
        self._rating.add(delta)
        prefix = SR.LADDERS[rc.ladder][0]
        if rc.floor_on or rc.current:
            rc.current += delta
            self._cfg[f"{prefix}_cur"] = rc.current
            self._save_prefs()
        r = self._rating
        now = f" · now {rc.current}" if (rc.floor_on or rc.current) else ""
        self._log(f"[SESSION] {unit} {delta:+d} · session {r.net:+d} · peak {r.peak:+d} · "
                  f"drop from peak {r.drawdown}{now}", "system")
        reason = SR.rating_stop_reason(rc, r)
        if reason:
            self._rule_stop_now(reason)

    def _on_interrupted(self, err: str) -> None:
        self._in_match, self._match_t0 = False, None
        if SR.is_connection_error(err):
            if self._cfg["stop_conn"]:
                self._rule_stop_now(f"connection lost / back to lobby ({err[:60]})")
            return
        if self._fails.add(err[:60]):
            self._rule_stop_now(f"{self._fails.count} recognition failures / stuck scenes in a row")

    def _watchdog(self) -> None:
        """Match timeout and stuck scenes, checked once a second while a session runs."""
        time.sleep(2.0)
        while self._running() or self._starting:
            time.sleep(1.0)
            now, t0, limit = time.monotonic(), self._match_t0, int(self._cfg["timeout_s"])
            if t0 and limit and self._in_match and now - t0 > limit:
                self._match_t0 = None
                self._rule_stop_now(f"match ran {int(now - t0) // 60}:{int(now - t0) % 60:02d} with no end screen "
                                    f"(timeout {limit // 60}:{limit % 60:02d})")
            elif self._in_match and self._last_viz and now - self._last_viz > STUCK_AFTER_S:
                self._last_viz = now
                self._log(f"[SESSION] No decision for {int(STUCK_AFTER_S)} s in a match: stuck scene.", "warn")
                if self._fails.add("stuck scene"):
                    self._rule_stop_now(f"{self._fails.count} recognition failures / stuck scenes in a row")

    @_safe(lambda: {"ok": False})
    def test_emote(self, key: str = "goblin_kiss", btn: str = "") -> dict:
        """Settings button: open the emote menu and send one emote. Use it in a friendly or training match."""
        if self._running():
            return {"ok": False, "error": "Stop the AI first"}
        if btn and btn != self._cfg["emote_btn"]:       # the box's value, even if it has not been saved yet
            r = self.set_cfg("emote_btn", btn)
            if not r.get("ok"):
                return {"ok": False, "error": "Emote button must look like 86,1770"}
        btn = str(self._cfg["emote_btn"])
        if not btn or key not in EM.ALL:
            return {"ok": False, "error": "Set the emote button position first"}
        import kylmaro_bridge as B
        ex, ey = B.Touch.EMOTE_POINTS[key]
        adb = [str(L.ADB_EXE), "-s", str(self._cfg["adb"]), "shell", "input", "tap"]
        bx, by = btn.split(",")
        subprocess.run(adb + [bx, by], timeout=8, creationflags=L.CREATE_NO_WINDOW)
        time.sleep(0.4)
        subprocess.run(adb + [str(ex), str(ey)], timeout=8, creationflags=L.CREATE_NO_WINDOW)
        self._log(f"[EMOTE] Test: opened the menu at {btn}, tapped {EM.LABEL[key]} at {ex},{ey}.", "ok")
        return {"ok": True}

    @_safe(lambda: {"ok": False})
    def test_rating_read(self) -> dict:
        """Settings button: read the +/- change on the screen shown now (open an end screen first)."""
        rc = SR.RuleConfig.from_cfg(self._cfg)
        png = subprocess.run([str(L.ADB_EXE), "-s", str(self._cfg["adb"]), "exec-out", "screencap", "-p"],
                             capture_output=True, timeout=8, creationflags=L.CREATE_NO_WINDOW).stdout
        if png[:4] != b"\x89PNG":
            self._log("[SESSION] Test read: no screenshot from ADB.", "err")
            return {"ok": False}
        res = {}
        for won in (True, False):
            d, seen = SR.read_result_delta(png, won)
            if d is not None:
                res = {"delta": d, "text": seen}
                break
            res = {"delta": None, "text": seen}
        unit = SR.LADDERS[rc.ladder][1]
        if res["delta"] is None:
            self._log(f"[SESSION] Test read: no {unit} change found. OCR saw: {res['text'][:120]}", "warn")
        else:
            self._log(f"[SESSION] Test read: {unit} {res['delta']:+d} (OCR: {res['text'][:80]})", "ok")
        return {"ok": res["delta"] is not None, **res}

    # ------------------------------------------------------------------ window
    def _set_title(self) -> None:
        if self._window is not None:
            try:
                self._window.set_title(f"Kylmaro AI — {WORLD_KEYS[self._cfg['world']]}")
            except Exception:
                pass

    # ------------------------------------------------------------------ board overlay
    def _set_overlay(self, *, closing: bool = False) -> None:
        """Switches "Show unit names" and "Show play lines": one transparent window over MuMu (board_overlay.py).
        Each switch has its own flag file; the window closes itself once both flags are gone."""
        names = bool(self._cfg.get("overlay")) and not closing
        lines = bool(self._cfg.get("lines")) and not closing
        for flag, on in ((L.AGENT_DIR / "overlay.flag", names), (L.AGENT_DIR / "overlay_lines.flag", lines)):
            try:
                if on:
                    flag.write_text("on", "utf-8")
                else:
                    flag.unlink(missing_ok=True)
            except Exception:
                pass
        proc = self._overlay_proc
        running = proc is not None and proc.poll() is None
        if names or lines:
            if not running:
                pyw = Path(L.PYTHON_EXE).with_name("pythonw.exe")
                exe = pyw if pyw.exists() else Path(L.PYTHON_EXE)
                try:
                    self._overlay_proc = subprocess.Popen(
                        [str(exe), str(L.AGENT_DIR / "board_overlay.py")], cwd=str(L.AGENT_DIR),
                        creationflags=L.CREATE_NO_WINDOW)
                except Exception as err:
                    self._log(f"Board overlay failed to start: {err}", "err")
                    return
            what = " and ".join(x for x, on in (("unit names", names), ("play lines", lines)) if on)
            self._log(f"Board overlay ON: {what} shown over MuMu.", "ok")
        elif running:
            try:
                proc.wait(timeout=1.0)   # it closes itself when both flags are gone
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._log("Board overlay OFF.", "system")
            self._overlay_proc = None

    def _on_closing(self) -> None:
        try:
            self._set_overlay(closing=True)
        except Exception:
            pass
        if self._window is not None:
            self._save_geometry()
        proc = self._ai_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _webview2_missing() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg
        keys = [
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
        ]
        for hive, path in keys:
            try:
                with winreg.OpenKey(hive, path) as k:
                    v, _ = winreg.QueryValueEx(k, "pv")
                    if v and v != "0.0.0.0":
                        return False
            except OSError:
                continue
        return True
    except Exception:
        return False


def main() -> None:
    import webview

    if _webview2_missing():
        import ctypes
        if ctypes.windll.user32.MessageBoxW(
            0, "Kylmaro AI needs the Microsoft Edge WebView2 Runtime (free, ~2 MB installer).\n\n"
               "Open the download page now?", "Kylmaro AI", 0x34) == 6:
            os.startfile("https://developer.microsoft.com/microsoft-edge/webview2/#download-section")
        return

    api = Api()
    compact = bool(api._cfg["compact"])
    geo = api._geometry(compact)
    kw = {k: geo[k] for k in ("x", "y") if k in geo}
    window = webview.create_window(
        f"Kylmaro AI — {WORLD_KEYS[api._cfg['world']]}", url=str(UI_DIR / "index.html"), js_api=api,
        width=geo["w"], height=geo["h"], min_size=COMPACT_MIN if compact else FULL_MIN,
        background_color=("#0e1116" if api._cfg.get("theme") == "midnight" else "#edf2f8"), text_select=False, **kw,
    )
    api._window = window
    window.events.closing += api._on_closing
    if api._cfg["top"]:
        window.events.shown += lambda: threading.Timer(0.5, lambda: _set_topmost(True)).start()
    icon = AGENT_DIR / "assets" / "kylmaro_logo.ico"
    # not private: RoyaleAPI's cookie-consent answer is kept, so its dialog does not lock the page every time
    webview_data = L.RUNS_DIR / "webview"
    webview_data.mkdir(parents=True, exist_ok=True)
    _clear_stale_page_cache(webview_data)
    webview.start(http_server=True, debug=bool(os.environ.get("KYLMARO_UI_DEBUG")),
                  private_mode=False, storage_path=str(webview_data),
                  icon=str(icon) if icon.is_file() else None)


def _clear_stale_page_cache(webview_data: Path) -> None:
    """WebView2 kept showing an old index.html after it changed (Dec 16: new switches missing even after a restart).
    When the page files change, drop the browser's file caches (cookies and settings are kept)."""
    try:
        stamp = "|".join(f"{f.name}:{f.stat().st_mtime_ns}:{f.stat().st_size}"
                         for f in sorted(UI_DIR.glob("*")) if f.is_file())
        mark = webview_data / "ui_stamp.txt"
        if mark.is_file() and mark.read_text("utf-8") == stamp:
            return
        import shutil
        for sub in ("Cache", "Code Cache", "GPUCache", "Service Worker"):
            shutil.rmtree(webview_data / "EBWebView" / "Default" / sub, ignore_errors=True)
        mark.write_text(stamp, "utf-8")
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        _crash_write("Fatal error at startup:\n" + traceback.format_exc())
        try:
            ctypes.windll.user32.MessageBoxW(0, "Kylmaro AI could not start. Details were written to agent\\kylmaro_app.log.",
                                             "Kylmaro AI", 0x10)
        except Exception:
            pass
