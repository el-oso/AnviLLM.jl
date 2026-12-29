#!/usr/bin/env bash
# wm_bench.sh MODE [ARG]
#   server-env    creates the server's environment, ~/Documents/claude/anvillm-server-cuda-env
#                 (once; an xcjob job without the GPU lock).
#   agree MODEL   greedy agreement of AnviLLM on CUDA with llama.cpp, judged against a Float64 reference
#                 (agree.jl; needs the llama.cpp build of build_llamacpp.sh); meant to run through gpu_job.sh.
#   precompile [JULIA_FLAG...]
#                 loads AnviLLM and CUDA in the test environment (with the flags, such as --check-bounds=yes for
#                 wm_test.sh) and exits 6 unless AnviLLM and its CUDA extension
#                 are precompiled; run it before a timed GPU command so that precompilation stays outside its timeout.
#   agree-dory2 MODEL K MODE
#                 agree.jl for dory2 (MODEL q8_0 or q4_k_m, K loops, MODE per_loop or last_loop) against the PR 32766
#                 build of build_llamacpp_dory2.sh, ubatch = chunk = 16, saving each first divergence to
#                 ~/Documents/claude/dory2-agree/MODEL-kK-MODE (AGREE_SAVE; it must not exist) and the log beside it;
#                 the Float64 verdicts run elsewhere (`agree.jl --judge`). Meant to run through gpu_job.sh.
#   speed-dory2 MODEL per_loop|last_loop|llama.cpp OUTDIR
#                 bench/dory2/speed.jl in that KV mode (it writes its prompts to OUTDIR), or bench/dory2/speed_llamacpp.sh
#                 on the prompts in OUTDIR. Meant to run through gpu_job.sh.
#   fit-dory2 MODEL per_loop|last_loop CACHE
#                 serves the dory2 file with `anvillm serve --models-dir` (ANVILLM_DEVICE=cuda, --cache-type-k/v CACHE)
#                 from a directory that holds it and a NAME.anvillm.toml of loops = loops_max = 4 and that loop_kv,
#                 so that the router chooses the context; bench/dory2/fit.jl then loads it, sends one 4096-token
#                 request and checks nvidia-smi's used memory against the layout. Meant to run through gpu_job.sh.
#   server-smoke  starts `anvillm serve` with ANVILLM_DEVICE=cuda on a free port with a
#                 synthetic qwen35 model, sends one /v1/chat/completions request, requires a
#                 200 whose content is "defghijk", and stops the server by its PID. Meant to run
#                 through gpu_job.sh.
set -euo pipefail
root="$HOME/Documents/claude"
env_dir="$root/anvillm-server-cuda-env"
here="$root/AnviLLM.jl/bench/cuda"
# The dory2 file of a quantization name.
dory2_file() {
    case $1 in
        q8_0) echo "$root/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf" ;;
        q4_k_m) echo "$root/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf" ;;
        *) echo "wm_bench.sh: the dory2 model is q8_0 or q4_k_m, not $1" >&2; return 2 ;;
    esac
}
[[ $# -ge 1 ]] || { echo "usage: wm_bench.sh server-env|server-smoke|precompile|agree MODEL|agree-dory2 MODEL K MODE|speed-dory2 MODEL WHAT OUTDIR|fit-dory2 MODEL MODE CACHE" >&2; exit 2; }

case "$1" in
    server-env)
        mkdir -p "$env_dir"
        julia +1.13 --project="$env_dir" -e '
            using Pkg
            root = ARGS[1]
            Pkg.develop([PackageSpec(path = joinpath(root, p)) for p in ("GGUFForge.jl", "AnviLLM.jl", "AnviLLM.jl/AnviLLMServer")])
            Pkg.add("CUDA")
            Pkg.precompile()
            Pkg.status()
        ' "$root"
        ;;
    server-smoke)
        [[ -d $env_dir ]] || { echo "wm_bench.sh: $env_dir is missing; run server-env first" >&2; exit 2; }
        dir=$(mktemp -d)
        pid=
        stop() {
            [[ -z $pid ]] || { kill "$pid" 2> /dev/null && wait "$pid" 2> /dev/null || true; }
            rm -rf "$dir"
        }
        trap stop EXIT
        julia +1.13 --project="$env_dir" "$here/server_smoke_model.jl" "$dir/model.gguf"
        port=$((20000 + RANDOM % 20000))
        while ss -ltn "sport = :$port" | grep -q LISTEN; do port=$((port + 1)); done
        ANVILLM_DEVICE=cuda julia +1.13 --threads=4 --project="$env_dir" -m AnviLLMServer serve "$dir/model.gguf" \
            --host 127.0.0.1 --port "$port" --ctx 256 --alias smoke > "$dir/server.log" 2>&1 &
        pid=$!
        url="http://127.0.0.1:$port"
        # The server's startup (the first load on CUDA compiles kernels) takes up to 3 minutes.
        for _ in $(seq 180); do
            kill -0 "$pid" 2> /dev/null || { echo "server exited early:" >&2; cat "$dir/server.log" >&2; exit 1; }
            [[ $(curl -s -o /dev/null -w '%{http_code}' "$url/health" || true) == 200 ]] && break
            sleep 1
        done
        [[ $(curl -s -o /dev/null -w '%{http_code}' "$url/health" || true) == 200 ]] ||
            { echo "no /health after 180 s:" >&2; cat "$dir/server.log" >&2; exit 1; }
        code=$(curl -s -o "$dir/reply.json" -w '%{http_code}' -H 'Content-Type: application/json' \
            -d '{"messages":[{"role":"user","content":"abc"}],"max_tokens":8,"temperature":0}' "$url/v1/chat/completions")
        cat "$dir/reply.json"
        echo
        [[ $code == 200 ]] || { echo "chat completion returned $code" >&2; cat "$dir/server.log" >&2; exit 1; }
        grep -Eq '"content": ?"defghijk"' "$dir/reply.json" || { echo "the reply is not \"defghijk\"" >&2; exit 1; }
        echo "server-smoke: ok"
        ;;
    fit-dory2)
        [[ $# -eq 4 ]] || { echo "usage: wm_bench.sh fit-dory2 q8_0|q4_k_m per_loop|last_loop CACHE" >&2; exit 2; }
        case $3 in per_loop | last_loop) ;; *) echo "wm_bench.sh: fit-dory2 takes per_loop or last_loop, not $3" >&2; exit 2 ;; esac
        # The cache types AnviLLMServer accepts (CACHE_TYPES in AnviLLMServer/src/router.jl, without bf16).
        case $4 in f32 | f16 | q8_0 | q4_0 | q4_1 | iq4_nl | q5_0 | q5_1 | f8_e4m3) ;; *) echo "wm_bench.sh: fit-dory2 takes a cache type of f32, f16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 or f8_e4m3, not $4" >&2; exit 2 ;; esac
        [[ -d $env_dir ]] || { echo "wm_bench.sh: $env_dir is missing; run server-env first" >&2; exit 2; }
        file=$(dory2_file "$2")
        dir=$(mktemp -d)
        pid= client=
        # The client runs in the background and the script waits for it, so that a TERM from the job's timeout
        # reaches this trap at once and stops the server and the client.
        stop() {
            for p in $client $pid; do
                kill "$p" 2> /dev/null || continue
                for _ in $(seq 20); do kill -0 "$p" 2> /dev/null || break; sleep 1; done
                kill -9 "$p" 2> /dev/null || true
            done
            rm -rf "$dir"
        }
        trap stop EXIT
        trap "exit 143" TERM INT
        mkdir "$dir/models"
        ln -s "$file" "$dir/models/"
        julia +1.13 --startup-file=no -e 'using TOML; open(ARGS[1], "w") do io; TOML.print(io, Dict("loops" => 4, "loops_max" => 4, "loop_kv" => ARGS[2])); end' \
            "$dir/models/$(basename "$file" .gguf).anvillm.toml" "$3"
        idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
        port=$((20000 + RANDOM % 20000))
        while ss -ltn "sport = :$port" | grep -q LISTEN; do port=$((port + 1)); done
        started=$SECONDS
        ANVILLM_DEVICE=cuda julia +1.13 --threads=4 --project="$env_dir" -m AnviLLMServer serve --models-dir "$dir/models" \
            --host 127.0.0.1 --port "$port" --cache-type-k "$4" --cache-type-v "$4" > "$dir/server.log" 2>&1 &
        pid=$!
        url="http://127.0.0.1:$port"
        for _ in $(seq 180); do
            kill -0 "$pid" 2> /dev/null || { echo "server exited early:" >&2; cat "$dir/server.log" >&2; exit 1; }
            [[ $(curl -s -o /dev/null -w '%{http_code}' "$url/health" || true) == 200 ]] && break
            sleep 1
        done
        [[ $(curl -s -o /dev/null -w '%{http_code}' "$url/health" || true) == 200 ]] ||
            { echo "no /health after 180 s:" >&2; cat "$dir/server.log" >&2; exit 1; }
        echo "server up $((SECONDS - started)) s after its start"
        julia +1.13 --threads=2 --project="$env_dir" "$root/AnviLLM.jl/bench/dory2/fit.jl" "$url" "$dir/models" "$4" "$pid" "$idle" &
        client=$!
        rc=0
        wait "$client" || rc=$?
        client=
        echo "--- server log"
        cat "$dir/server.log"
        exit "$rc"
        ;;
    agree)
        [[ $# -eq 2 ]] || { echo "usage: wm_bench.sh agree MODEL" >&2; exit 2; }
        cd "$root/AnviLLM.jl"
        # The Float64 verdicts dequantize with the libggml-base of the same llama.cpp build.
        export ANVILLM_LIBGGML_BASE="$root/ext-build/llama.cpp/build/bin/libggml-base.so"
        julia +1.13 --project="$root/anvillm-cuda-env" bench/cuda/agree_selftest.jl
        exec julia +1.13 --threads=4 --project="$root/anvillm-cuda-env" bench/cuda/agree.jl "$2"
        ;;
    precompile)
        julia +1.13 --startup-file=no "${@:2}" --project="$root/anvillm-cuda-env" -e '
            using AnviLLM, CUDA
            ext = Base.get_extension(AnviLLM, :AnviLLMCUDAExt)
            isnothing(ext) && (println("AnviLLMCUDAExt not loaded"); exit(6))
            bad = filter(!Base.isprecompiled, [Base.PkgId(AnviLLM), Base.PkgId(ext)])
            isempty(bad) || (println("not precompiled: ", bad); exit(6))
            println("precompiled")'
        ;;
    agree-dory2)
        [[ $# -eq 4 ]] || { echo "usage: wm_bench.sh agree-dory2 q8_0|q4_k_m K per_loop|last_loop" >&2; exit 2; }
        file=$(dory2_file "$2")
        save="$root/dory2-agree/$2-k$3-$4"
        [[ ! -e $save ]] || { echo "wm_bench.sh: $save exists" >&2; exit 2; }
        mkdir -p "$root/dory2-agree"
        cd "$root/AnviLLM.jl"
        build="$root/ext-build/llama.cpp-dory2/build/bin"
        # exec: a timeout around this script then signals julia itself, not a shell that would leave it running.
        AGREE_LOOPS=$3 AGREE_LOOP_KV=$4 AGREE_UBATCH=16 AGREE_SAVE=$save LLAMA_COMPLETION=$build/llama-completion \
            ANVILLM_LIBGGML_BASE=$build/libggml-base.so exec julia +1.13 --threads=4 --project="$root/anvillm-cuda-env" \
            bench/cuda/agree.jl "$file" 256 > >(tee "$save.log") 2>&1
        ;;
    speed-dory2)
        [[ $# -eq 4 ]] || { echo "usage: wm_bench.sh speed-dory2 q8_0|q4_k_m per_loop|last_loop|llama.cpp OUTDIR" >&2; exit 2; }
        file=$(dory2_file "$2")
        cd "$root/AnviLLM.jl"
        # exec, so that a timeout around this script signals the program itself.
        case $3 in
            per_loop | last_loop) exec julia +1.13 --threads=4 --project="$root/anvillm-cuda-env" bench/dory2/speed.jl "$file" "$3" "$4" ;;
            llama.cpp) exec bench/dory2/speed_llamacpp.sh "$file" "$4" ;;
            *) echo "wm_bench.sh: speed-dory2 runs per_loop, last_loop or llama.cpp, not $3" >&2; exit 2 ;;
        esac
        ;;
    *)
        echo "usage: wm_bench.sh server-env|server-smoke|precompile|agree MODEL|agree-dory2 MODEL K MODE|speed-dory2 MODEL WHAT OUTDIR|fit-dory2 MODEL MODE CACHE" >&2
        exit 2
        ;;
esac
