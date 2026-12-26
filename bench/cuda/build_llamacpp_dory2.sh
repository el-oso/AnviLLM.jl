#!/usr/bin/env bash
# build_llamacpp_dory2.sh
# Builds llama.cpp PR #32766 (commit 957aeb2e) with CUDA for the RTX 4070 on wintermute, into
# ~/Documents/claude/ext-build/llama.cpp-dory2/build. Run it as an xcjob job without the GPU lock.
# cmake and ninja come from the CMake_jll and Ninja_jll artifacts of a Julia environment in
# ~/Documents/claude/ext-build/tools-dory2; the build needs no system cmake and no Python.
# nvcc 12.9 supports gcc up to 14 and wintermute has gcc 15 only: the flags below let nvcc accept it and keep
# libstdc++ 15 from using compiler builtins that nvcc's front end does not know.
set -euo pipefail
main() {
ext="$HOME/Documents/claude/ext-build"
tools="$ext/tools-dory2"
src="$ext/llama.cpp-dory2"
commit=957aeb2e512bf105175ef5992d61d4e1842c9755
cuda=/usr/local/cuda-12.9
[[ -x $cuda/bin/nvcc ]] || { echo "build_llamacpp_dory2.sh: $cuda/bin/nvcc is missing" >&2; return 2; }
mkdir -p "$tools"

# The system's glibc declares cospi, sinpi and rsqrt noexcept and the toolkit's math_functions.h does not,
# which nvcc rejects. The toolkit is mirrored (symlinks, except bin and the headers) in $ext/cuda-12.9-dory2 with
# `noexcept (true)` added to those declarations.
mirror="$ext/cuda-12.9-dory2"
rm -rf "$mirror"
mkdir -p "$mirror/targets/x86_64-linux"
for d in "$cuda"/*; do
    case ${d##*/} in
        bin | targets | include | lib64) ;;
        *) ln -s "$d" "$mirror/${d##*/}" ;;
    esac
done
ln -s targets/x86_64-linux/include "$mirror/include"
ln -s targets/x86_64-linux/lib "$mirror/lib64"
cp -r "$cuda/bin" "$mirror/bin"
ln -s "$cuda/targets/x86_64-linux/lib" "$mirror/targets/x86_64-linux/lib"
cp -r "$cuda/targets/x86_64-linux/include" "$mirror/targets/x86_64-linux/include"
chmod -R u+w "$mirror/targets/x86_64-linux/include"
sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(cospif?|sinpif?|rsqrtf?)\([a-z]+ x\));/\1 noexcept (true);/' \
    "$mirror/targets/x86_64-linux/include/crt/math_functions.h"
[[ $(grep -c 'noexcept (true);' "$mirror/targets/x86_64-linux/include/crt/math_functions.h") -eq 6 ]] ||
    { echo "build_llamacpp_dory2.sh: math_functions.h does not hold the six expected declarations" >&2; return 1; }
nvcc="$mirror/bin/nvcc"

# nvcc's front end reports __builtin_operator_new as available (libstdc++ 15 then uses it) but does not know it;
# a copy of libstdc++'s headers without that use is searched first.
stdcxx="$ext/libstdcxx-15-dory2"
rm -rf "$stdcxx"
cp -r /usr/include/c++/15 "$stdcxx"
sed -i 's/^#if __has_builtin(__builtin_operator_new) >= 201802L/#if 0/' "$stdcxx/bits/new_allocator.h" "$stdcxx/bits/stl_tempbuf.h"
[[ $(grep -c "^#if 0" "$stdcxx/bits/new_allocator.h" "$stdcxx/bits/stl_tempbuf.h" | grep -c ":1$") -eq 2 ]] || { echo "build_llamacpp_dory2.sh: libstdc++ headers do not hold the expected __builtin_operator_new tests" >&2; return 1; }
# The one host intrinsic the CUDA sources use is `_mm_pause`; gcc 15's intrinsics headers do not parse in nvcc's front end.
stubs="$ext/nvcc-stubs-dory2"
mkdir -p "$stubs"
printf 'static inline void _mm_pause(void) { __asm__ __volatile__("pause"); }\n' > "$stubs/immintrin.h"
rm -rf "$src/build"

if [[ ! -d $src/.git ]]; then
    git clone --no-checkout galen:Documents/claude/llama.cpp-dory2 "$src"
fi
git -C "$src" checkout --detach "$commit"

julia +1.13 --project="$tools" -e '
    using Pkg
    Pkg.add(["CMake_jll", "Ninja_jll"])
    using CMake_jll, Ninja_jll
    src, nvcc, stdcxx, stubs = ARGS
    ENV["CUDAFLAGS"] = "-allow-unsupported-compiler -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS -Xcompiler -isystem,$stubs -Xcompiler -isystem,$stdcxx"  # also reaches the compiler identification step
    build = joinpath(src, "build")
    run(`$(cmake()) -S $src -B $build -G Ninja -DCMAKE_MAKE_PROGRAM=$(Ninja_jll.ninja_path)
        -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
        -DCMAKE_CUDA_COMPILER=$nvcc -DLLAMA_CURL=OFF`)
    run(`$(cmake()) --build $build --target llama-completion llama-server llama-quantize -j 4 -- -k 0`)
' "$src" "$nvcc" "$stdcxx" "$stubs"

ls -l "$src/build/bin/llama-completion" "$src/build/bin/llama-server" "$src/build/bin/llama-quantize"
}
set +e; (set -e; main "$@"); rc=$?; echo rc=$rc; exit $rc
