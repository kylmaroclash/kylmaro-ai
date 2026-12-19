"""Check setup on simulated phones: each thing that can be wrong gives its own clear fix."""
import unittest
from pathlib import Path
from unittest import mock

import kylmaro_core as L
import setup_check as SC

N, C = L.GAME_NULLS, L.GAME_CR
A, B = "127.0.0.1:16384", "127.0.0.1:16448"


def phone(size="Physical size: 900x2000", installed=True, version="16.635.1", code="1", abi="arm64-v8a", pid="4242", root="su", android="12"):
    """Answers like Android's shell. root: "su" = both ways work, "su-c" = only su -c, "no" = none, "silent" = no answer."""
    def ask(serial, command, timeout=8.0):
        if command.startswith("wm size"):
            info = f"    versionCode={code} minSdk=23 targetSdk=34\n    versionName={version}\n    primaryCpuAbi={abi}\n" if installed else ""
            return (0 if pid else 1), f"{size}\n@@\n{'package:/data/app/base.apk' if installed else ''}\n@@\n{info}@@\n{pid}\n@@\n{android}\n"
        if command.startswith("pm path"):
            return 0, "package:/data/app/base.apk\n" if installed else ""
        if root == "silent":
            return None
        if root == "no" or (root == "su-c" and command.startswith("su 0")):
            return 127, "/system/bin/sh: su: inaccessible or not found\n"
        return 0, "0\n"
    return ask


def check(ask, world=N, serial=A, up=True, build=SC.NULLS_BUILD_ID, found=((("Main", A)),), online=(A,), model=None):
    items = SC.run(serial, world, 26789, model, ask=ask, connect=lambda s: s in online, instances=lambda: list(found),
                   attest=lambda **k: (up, ""), command=lambda *a, **k: {"attestation": {"libg_build_id": build}})
    return {i["name"]: i for i in items}


@mock.patch.object(L, "ADB_EXE", Path(__file__))
class Full(unittest.TestCase):
    def test_all_good(self):
        r = check(phone())
        for name in ("MuMu instance", "Android version", "Root", "Screen size", "Game installed", "Game version", "Game open", "Game reader", "App files"):
            self.assertIs(r[name]["ok"], True, (name, r[name]))

    def test_root(self):
        self.assertIs(check(phone(root="su-c"))["Root"]["ok"], True)
        self.assertIs(check(phone(root="no"))["Root"]["ok"], False)
        self.assertIsNone(check(phone(root="silent"))["Root"]["ok"])

    def test_screen_size(self):
        r = check(phone(size="Physical size: 1600x900"))["Screen size"]
        self.assertIs(r["ok"], False); self.assertIn("width 900 and height 2000", r["fix"])
        self.assertIs(check(phone(size="Physical size: 1600x900\nOverride size: 900x2000"))["Screen size"]["ok"], True)

        self.assertIsNone(check(phone(size="Physical size: 1080x2400"))["Screen size"]["ok"])      # has a profile, not tested

    def test_android_12(self):
        self.assertIs(check(phone(android="15"))["Android version"]["ok"], False)
        self.assertIsNone(check(phone(android=""))["Android version"]["ok"])
        self.assertEqual([i["name"] for i in SC.before_play(A, N, phone(android="15"))[1]], ["Android version"])   # a warning, no stop

    def test_nulls_version(self):
        self.assertIs(check(phone(version="16.800.2", pid=""))["Game version"]["ok"], False)
        self.assertIsNone(check(phone(version="private", pid=""))["Game version"]["ok"])
        self.assertIs(check(phone(), build="ffff")["Game version"]["ok"], False)            # the reader's answer wins over the name
        self.assertIs(check(phone(version="private"))["Game version"]["ok"], True)
        self.assertIs(check(phone(abi="x86_64"))["Game version"]["ok"], False)

    def test_clash_royale_version(self):
        good = dict(version="1.2.3", abi="x86_64")
        self.assertIs(check(phone(code="160635013", **good), C)["Game version"]["ok"], True)
        self.assertIsNone(check(phone(code="170000000", **good), C)["Game version"]["ok"])  # not proven wrong: no red cross
        self.assertIs(check(phone(code="160635013", abi="arm64-v8a"), C)["Game version"]["ok"], False)

    def test_closed_game_and_reader_not_started(self):
        r = check(phone(pid=""))
        self.assertIs(r["Game open"]["ok"], False); self.assertIsNone(r["Game reader"]["ok"])

    def test_wrong_instance_offers_the_right_one(self):
        def ask(serial, command, timeout=8.0):
            return phone(installed=serial == B)(serial, command)
        r = check(ask, found=(("Main", A), ("Nulls", B)), online=(A, B))
        self.assertEqual((r["MuMu instance"]["ok"], r["MuMu instance"]["use"]), (False, B))
        r = check(ask, serial="127.0.0.1:1", found=(("Main", A), ("Nulls", B)), online=(A, B))
        self.assertEqual(r["MuMu instance"]["use"], B)

    def test_two_instances_with_the_game_are_not_guessed(self):
        r = check(phone(), serial="127.0.0.1:1", found=(("Main", A), ("Nulls", B)), online=(A, B))
        self.assertNotIn("use", r["MuMu instance"]); self.assertIn("Nulls", r["MuMu instance"]["detail"])

    def test_no_mumu(self):
        with mock.patch.object(L, "ADB_EXE", Path("nowhere/adb.exe")):
            r = check(phone())
        self.assertIs(r["MuMu Player"]["ok"], False); self.assertNotIn("Root", r)

    def test_silent_phone(self):
        self.assertIs(check(lambda *a, **k: None)["MuMu instance"]["ok"], False)

    def test_damaged_model_and_old_processor(self):
        name, sha = next(iter(SC.known_hashes().items()))
        m = {"name": name, "path": Path(__file__), "mb": 1.0, "bridge": L.BRIDGE_KATA, "sha256": sha}
        self.assertIs(check(phone(), model=m)["AI model"]["ok"], True)
        self.assertIs(check(phone(), model={**m, "sha256": "0"})["AI model"]["ok"], False)
        self.assertIs(check(phone(), model={**m, "name": "mine.pt", "sha256": "0"})["AI model"]["ok"], True)
        with mock.patch.object(SC, "cpu_has_avx2", lambda: False):
            self.assertIs(check(phone(), model=m)["Processor"]["ok"], False)
            self.assertIsNone(check(phone(), model={**m, "bridge": L.BRIDGE_PLANC})["Processor"]["ok"])

    def test_every_problem_has_a_fix(self):
        for ask in (phone(root="no", size="Physical size: 1x1", version="1.1", pid=""), phone(installed=False)):
            for i in check(ask).values():
                self.assertTrue(i["ok"] is True or i["fix"], i)


class Report(unittest.TestCase):
    def test_says_what_is_wrong_without_names(self):
        items = [SC.item("MuMu", "MuMu instance", True, "Johns phone at 127.0.0.1:16384"), SC.item("MuMu", "Root", False, "off", "fix"),
                 SC.item("Kylmaro AI", "AI model", True, "john-secret.pt (5 MB)"),
                 SC.item("Kylmaro AI", "AI runtime", False, r"cannot load C:\Users\John Doe\AppData\x.dll", "fix")]
        text = SC.report(items, N)
        self.assertNotRegex(text.lower(), "john|doe|16384"); self.assertIn("[PROBLEM] Root: off", text); self.assertIn("AppData", text)

    def test_shipped_model_is_named(self):
        self.assertIn("Kylmaro-PlanC-u280.pt", SC.report([SC.item("", "AI model", True, "Kylmaro-PlanC-u280.pt (51 MB), complete")], N))


class BeforePlay(unittest.TestCase):
    def names(self, ask, world=N):
        return tuple([i["name"] for i in part] for part in SC.before_play(A, world, ask))

    def test_good_phone_is_silent(self):
        self.assertEqual(self.names(phone()), ([], []))

    def test_only_what_can_never_work_stops(self):
        self.assertEqual(self.names(phone(installed=False)), (["Game installed"], []))
        self.assertEqual(self.names(phone(root="no")), (["Root"], []))
        self.assertEqual(self.names(phone(root="silent", size="Physical size: 1x1", version="1.1")), ([], ["Root", "Screen size", "Game version"]))

    def test_same_fast_tap_as_the_bridge(self):
        import kylmaro_bridge as B2
        self.assertEqual(SC.TAP_SHA256, B2.FAST_TAP_SHA256); self.assertEqual(SC.NULLS_BUILD_ID, B2.NULLS_LIBG_BUILD_ID)


if __name__ == "__main__":
    unittest.main()
