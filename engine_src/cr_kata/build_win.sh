#!/bin/sh
# Cross-compile the scanned CR-Kata-v2 source plus the live add-on into a Windows DLL (run in WSL).
# $1 = private build copy of the source, $2 = folder with mingw_patch.py and live_shim/
S=$1/sim; O=$S/build/obj_win; CXX=x86_64-w64-mingw32-g++-posix; mkdir -p "$O"
F="-std=c++17 -O3 -march=x86-64-v3 -Wall -Wextra -ffp-contract=off -I$S/include -I$S/src -I$2/live_shim"
one() {  # source object flags: compile, rewriting only the lines GCC 13 crashes on
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    $CXX $F $3 -c "$1" -o "$O/$2.o" > "$O/$2.log" 2>&1 && return 0
    python3 "$P" "$ROOT" "$O/$2.log"; [ $? = 3 ] || { grep -E -A3 "error" "$O/$2.log" | head -30; return 1; }
  done; return 1
}
ROOT=$1; P=$2/mingw_patch.py
for m in expr_filter data_tables pathfinding_grid pathfinding_move combat_target match_deploy projectile_area actions_batch_a actions_batch_b parity_trace official_replay; do
  [ "$O/$m.o" -nt "$S/src/$m.cpp" ] || one "$S/src/$m.cpp" $m "" || exit 1
done
rm -f "$O/battle_world.o" "$O/capi.o" "$O/sim_capi_v2.o"
one "$2/live_shim/kata_world.cpp" kata_world "" || exit 1
one "$2/live_shim/kata_capi.cpp" kata_capi "-DCRSIM_V2_BUILD_DLL=1" || exit 1
$CXX -shared -static -static-libgcc -static-libstdc++ "$O"/*.o -o "$S/build/libcrsim_v2.dll" || exit 1
x86_64-w64-mingw32-objdump -p "$S/build/libcrsim_v2.dll" | grep "DLL Name"
cp "$S/build/libcrsim_v2.dll" "$2/src/sim/build/" && sha256sum "$S/build/libcrsim_v2.dll"
