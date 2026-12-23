#!/usr/bin/env bash
# GGML_SOVERSION=0|1 wm_ggml.sh SRC_DIR OUT_DIR
# Builds a CPU-only libggml-base.so from the ggml sources under SRC_DIR (a llama.cpp checkout
# that holds `ggml/src/*.c{,pp}`, `ggml/src/*.h` and `ggml/include`) into OUT_DIR, with the
# soname the tests look for (`libggml-base.so.$GGML_SOVERSION`). The tests use it as their
# bit-for-bit oracle; a machine without cmake or HIP compiles the nine sources directly.
# Run it through xcjob. Any failed compile fails the script.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: GGML_SOVERSION=0|1 wm_ggml.sh SRC_DIR OUT_DIR" >&2; exit 2; }
[[ "${GGML_SOVERSION:-}" =~ ^[01]$ ]] || { echo "wm_ggml.sh: GGML_SOVERSION must be 0 or 1, got '${GGML_SOVERSION:-}'" >&2; exit 2; }
[[ -d "$1/ggml/src" ]] || { echo "wm_ggml.sh: no $1/ggml/src" >&2; exit 2; }
mkdir -p "$2"
src="$(realpath "$1")" out="$(realpath "$2")"
obj="$(mktemp -d)"
trap 'rm -rf "$obj"' EXIT
export src obj
cd "$src/ggml/src"
if [[ -f ggml-version.h ]]; then
    ver=(-I.)
else
    ver=(-DGGML_VERSION=\"0.21.0\" -DGGML_COMMIT=\"b10615\")
fi
export CFLAGS_ALL="-O3 -DNDEBUG -fPIC -fvisibility=hidden -DGGML_BUILD -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -Dggml_base_EXPORTS -I. -I../include ${ver[*]}"
compile() {
    if [[ $1 == *.c ]]; then
        gcc -std=gnu11 $CFLAGS_ALL -c "$1" -o "$obj/$1.o"
    else
        g++ -std=gnu++17 $CFLAGS_ALL -c "$1" -o "$obj/$1.o"
    fi
}
export -f compile
# Four compiles at a time leaves cores free for other users; xargs fails if any compile does.
printf '%s\n' ggml.c ggml.cpp ggml-alloc.c ggml-backend.cpp ggml-backend-meta.cpp ggml-opt.cpp ggml-threading.cpp ggml-quants.c gguf.cpp |
    xargs -P 4 -I{} bash -c 'compile {}'
g++ -shared -O3 -fPIC "$obj"/*.o -lm -lpthread -Wl,-soname,libggml-base.so."$GGML_SOVERSION" -o "$out/libggml-base.so"
echo "built $out/libggml-base.so"
