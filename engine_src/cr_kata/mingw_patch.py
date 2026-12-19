"""Same-meaning rewrites for a MinGW GCC 13 crash (temporary of a big struct: gimple_add_tmp_var).
Applied only to the WSL build copy. Usage: mingw_patch.py ROOT [build log]; returns 3 when the log's crash line was rewritten."""
import re, sys, pathlib
root = pathlib.Path(sys.argv[1]) / "sim"
ASSIGN = re.compile(r"^(\s*)(\*?[\w\[\]\.\->& ]+?) = ([A-Z]\w+(?:::\w+)*)\{\};(.*)$")
def fix(line):
    m = ASSIGN.match(line)
    return f"{m[1]}{{ static const {m[3]} fresh{{}}; {m[2]} = fresh; }}{m[4]}" if m else None
if len(sys.argv) == 2:
    for p in list((root / "src").glob("*.cpp")) + list((root / "include/crsim").glob("*.hpp")):
        ls = p.read_text("utf-8").split("\n")
        for i, l in enumerate(ls):
            if re.search(r"= (BattleState|BuffInstanceState)\{\};", l) and fix(l): ls[i] = fix(l); print("patched", p.name, i + 1)
        p.write_text("\n".join(ls), "utf-8")
else:
    m = re.search(r"^(\S+?):(\d+):\d+: internal compiler error", pathlib.Path(sys.argv[2]).read_text("utf-8"), re.M)
    if not m: sys.exit(0)
    p = pathlib.Path(m[1]); ls = p.read_text("utf-8").split("\n"); i = int(m[2]) - 1
    n = fix(ls[i])
    print(("patched " if n else "CANNOT PATCH ") + f"{p.name}:{m[2]}: {ls[i].strip()}")
    if not n: sys.exit(4)
    ls[i] = n; p.write_text("\n".join(ls), "utf-8"); sys.exit(3)
