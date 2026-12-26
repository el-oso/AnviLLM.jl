#!/usr/bin/env bash
# build_llamacpp_galen.sh cpu|hip
# Builds llama.cpp PR #32766 (shan18/llama.cpp, branch nemotron-academia, commit 957aeb2e) on galen into
# ~/Documents/claude/llama.cpp-dory2/build-cpu or build-hip (gfx1201). Run it as an xcjob job without the GPU lock.
# The existing llama.cpp checkout and its build are not touched.
set -euo pipefail
main() {
which=${1:?usage: build_llamacpp_galen.sh cpu|hip}
src="$HOME/Documents/claude/llama.cpp-dory2"
commit=957aeb2e512bf105175ef5992d61d4e1842c9755
if [[ ! -d $src/.git ]]; then
    git clone --branch nemotron-academia https://github.com/shan18/llama.cpp.git "$src"
fi
git -C "$src" checkout --detach "$commit"
[[ $(git -C "$src" rev-parse HEAD) == "$commit" ]] || { echo "build_llamacpp_galen.sh: HEAD is not $commit" >&2; return 1; }
case $which in
    cpu) flags=() ;;
    hip) flags=(-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_COMPILER=/usr/lib/llvm-21/bin/clang++) ;;
    *) echo "build_llamacpp_galen.sh: expected cpu or hip" >&2; return 2 ;;
esac
build="$src/build-$which"
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF "${flags[@]}"
cmake --build "$build" --target llama-completion llama-server llama-tokenize llama-quantize -j 6
ls -l "$build"/bin/llama-{completion,server,tokenize,quantize}
}
set +e; (set -e; main "$@"); rc=$?; echo rc=$rc; exit $rc
