#!/usr/bin/env bash
# wm_bench.sh MODE [ARG]
#   server-env    creates the server's environment, ~/Documents/claude/anvillm-server-cuda-env
#                 (once; an xcjob job without the GPU lock).
#   agree MODEL   greedy agreement of AnviLLM on CUDA with llama.cpp, judged against a Float64 reference
#                 (agree.jl; needs the llama.cpp build of build_llamacpp.sh); meant to run through gpu_job.sh.
#   server-smoke  starts `anvillm serve` with ANVILLM_DEVICE=cuda on a free port with a
#                 synthetic qwen35 model, sends one /v1/chat/completions request, requires a
#                 200 whose content is "defghijk", and stops the server by its PID. Meant to run
#                 through gpu_job.sh.
set -euo pipefail
root="$HOME/Documents/claude"
env_dir="$root/anvillm-server-cuda-env"
here="$root/AnviLLM.jl/bench/cuda"
[[ $# -ge 1 ]] || { echo "usage: wm_bench.sh server-env|server-smoke|agree MODEL" >&2; exit 2; }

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
    agree)
        [[ $# -eq 2 ]] || { echo "usage: wm_bench.sh agree MODEL" >&2; exit 2; }
        cd "$root/AnviLLM.jl"
        # The Float64 verdicts dequantize with the libggml-base of the same llama.cpp build.
        export ANVILLM_LIBGGML_BASE="$root/ext-build/llama.cpp/build/bin/libggml-base.so"
        julia +1.13 --project="$root/anvillm-cuda-env" bench/cuda/agree_selftest.jl
        exec julia +1.13 --threads=4 --project="$root/anvillm-cuda-env" bench/cuda/agree.jl "$2"
        ;;
    *)
        echo "usage: wm_bench.sh server-env|server-smoke|agree MODEL" >&2
        exit 2
        ;;
esac
