#!/usr/bin/env bash
# wm_ggml.sh SRC_DIR OUT_DIR
# Builds a CPU-only libggml-base.so from the ggml sources under SRC_DIR (a llama.cpp checkout
# that holds `ggml/src/*.c{,pp}`, `ggml/src/*.h` and `ggml/include`) into OUT_DIR, with the
# `.so` name and soname the tests look for. The tests use it as their bit-for-bit oracle; a
# machine without cmake or HIP compiles the nine sources directly. Run it through xcjob.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: wm_ggml.sh SRC_DIR OUT_DIR" >&2; exit 2; }
src="$1" out="$2"
cd "$src/ggml/src"
ver_h=()
if [[ -f ggml-version.h ]]; then ver_h=(-I.); else ver_h=(-DGGML_VERSION=\"0.21.0\" -DGGML_COMMIT=\"b10615\"); fi
defs=(-DGGML_BUILD -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -Dggml_base_EXPORTS)
inc=(-I. -I../include "${ver_h[@]}")
mkdir -p "$out" obj
objs=()
for f in ggml.c ggml.cpp ggml-alloc.c ggml-backend.cpp ggml-backend-meta.cpp ggml-opt.cpp ggml-threading.cpp ggml-quants.c gguf.cpp; do
    o="obj/$f.o"
    if [[ $f == *.c ]]; then
        gcc -O3 -DNDEBUG -std=gnu11 -fPIC -fvisibility=hidden "${defs[@]}" "${inc[@]}" -c "$f" -o "$o" &
    else
        g++ -O3 -DNDEBUG -std=gnu++17 -fPIC -fvisibility=hidden "${defs[@]}" "${inc[@]}" -c "$f" -o "$o" &
    fi
    objs+=("$o")
    # Four compiles at a time leaves cores free for other users.
    (( $(jobs -r | wc -l) >= 4 )) && wait -n
done
wait
g++ -shared -O3 -fPIC "${objs[@]}" -lm -lpthread -Wl,-soname,libggml-base.so."${GGML_SOVERSION:?set GGML_SOVERSION (0 or 1)}" -o "$out/libggml-base.so"
echo "built $out/libggml-base.so"
