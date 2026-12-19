"""Builds dist/KylmaroAI-Setup.exe on Windows. The installer holds no hidden program: it is the official Python from
python.org, the public packages in requirements.txt, and this project's own readable .py files.

    python installer/build_installer.py            (Python 3.12, about 2 GB of free disk space)

Everything is downloaded into build/. Nothing is installed on this PC.
"""
import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD, DIST = ROOT / "build", ROOT / "dist"
STAGE = BUILD / "stage"
PY_VERSION, INNO_VERSION = "3.12.10", "6.7.3"
APP_DIRS = ("agent", "cr_ai", "native_runner", "models", "probe", "tools", "licenses")
APP_FILES = ("README.md", "LICENSE", "CREDITS.md")


def fetch(url: str, dst: Path) -> Path:
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        print("download", url, flush=True)
        tmp = dst.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dst)
    return dst


def signed_by(path: Path, who: str) -> None:
    """Stops the build if Windows does not confirm the publisher's signature."""
    ps = f"$s=Get-AuthenticodeSignature -LiteralPath '{path}'; \"$($s.Status)|$($s.SignerCertificate.Subject)\""
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.strip()
    if not out.startswith("Valid|") or who not in out:
        sys.exit(f"{path.name}: signature not accepted: {out}")


def python_runtime() -> Path:
    py = STAGE / "python"
    if (py / "python.exe").is_file():
        return py
    for part in ("core", "exe", "lib", "tcltk"):
        msi = fetch(f"https://www.python.org/ftp/python/{PY_VERSION}/amd64/{part}.msi", BUILD / f"python-{part}.msi")
        signed_by(msi, "Python Software Foundation")
        # /a only unpacks the files into a folder; it installs nothing
        subprocess.run(f'msiexec /a "{msi}" /qn TARGETDIR="{py}"', check=True)
        (py / f"{part}.msi").unlink(missing_ok=True)
        (py / msi.name).unlink(missing_ok=True)
    return py


def packages(py: Path) -> None:
    site = py / "Lib" / "site-packages"
    if not (site / "torch").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "--only-binary=:all:",
                        "--no-binary=proxy_tools", "--target", str(site), "-r", str(ROOT / "requirements.txt"), "msvc-runtime"], check=True)
    for dll in [p for p in site.rglob("*140*.dll") if p.parent.name.lower() in ("bin", "scripts")]:
        dst = py / dll.name                            # Microsoft's C++ runtime, for PCs that don't have it
        if not dst.is_file() or dst.read_bytes() != dll.read_bytes():
            shutil.copy2(dll, dst)
    for d in ("torch/include", "torch/share", "bin"):
        shutil.rmtree(site / d, ignore_errors=True)    # only needed to compile C++ add-ons
    for lib in (site / "torch" / "lib").glob("*.lib"):
        lib.unlink()


def app_files() -> None:
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "runs", "test_*.py", "*.log", "launcher_prefs.json", "local_account.json",
                                  "overlay*.json", "*.flag")
    for d in APP_DIRS:
        shutil.rmtree(STAGE / d, ignore_errors=True)
        shutil.copytree(ROOT / d, STAGE / d, ignore=skip)
    for f in APP_FILES:
        shutil.copy2(ROOT / f, STAGE / f)


def inno() -> Path:
    folder = BUILD / "inno"
    if not folder.is_dir():
        pkg = fetch(f"https://api.nuget.org/v3-flatcontainer/tools.innosetup/{INNO_VERSION}/tools.innosetup.{INNO_VERSION}.nupkg",
                    BUILD / "inno.nupkg")
        zipfile.ZipFile(io.BytesIO(pkg.read_bytes())).extractall(folder)
    exe = next(folder.rglob("ISCC.exe"))
    signed_by(exe, "Pyrsys B.V.")
    return exe


def main() -> None:
    if sys.version_info[:2] != (3, 12):
        sys.exit("Run this with Python 3.12")
    STAGE.mkdir(parents=True, exist_ok=True)
    packages(python_runtime())
    app_files()
    if "--stage-only" in sys.argv:
        return
    version = next(l.split('"')[1] for l in (ROOT / "agent/kylmaro_core.py").read_text("utf-8").splitlines() if l.startswith("VERSION"))
    DIST.mkdir(exist_ok=True)
    subprocess.run([str(inno()), "/Q", f"/DAppVersion={version}", f"/DStage={STAGE}", f"/DOut={DIST}", str(ROOT / "installer/kylmaro.iss")], check=True)
    exe = DIST / "KylmaroAI-Setup.exe"
    with exe.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (DIST / "SHA256SUMS.txt").write_text(f"{digest}  {exe.name}\n", "utf-8")
    print(f"{exe} · {exe.stat().st_size / 2**20:.0f} MB · sha256 {digest}")


if __name__ == "__main__":
    main()
