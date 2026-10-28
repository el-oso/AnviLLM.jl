# Prompt speed: tokens per second of `prefill!` over 512 and 2048 random token ids, in
# chunks of 512 positions, with a Float16 cache, for each number of parts (1 and 2), to
# compare with `llama-bench -p 512,2048` (pp512, pp2048).
#
#   julia --project=bench bench/remeasure/prefill.jl [31b|26b|qwen27b|35b|muse] [reps]
#
# Each prompt runs once untimed (compilation), then `reps` times (default 5) timed from the
# same state; the median and the fastest are printed.
using AnviLLM, GGUFForge, AMDGPU, Random, Statistics

const MODELS = Dict(
    "31b" => "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
    "26b" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
    "qwen27b" => "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf",
    "35b" => "Ornith-1.5-35B-Q4_K_M.gguf",
    "muse" => "muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
)
name = get(ARGS, 1, "31b")
reps = parse(Int, get(ARGS, 2, "5"))

f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", MODELS[name]))
m = load_model(f, ROCArray)
for parts in (1, 2), N in (512, 2048)
    st = ModelState(m, ROCArray; nctx = N, cache_k = F16Format(), cache_v = F16Format(), chunk = 512, prefill_parts = parts)
    toks = Int32.(rand(MersenneTwister(9), 100:50000, N))
    prefill!(st, m, toks)
    AMDGPU.synchronize()
    ts = map(1:reps) do _
        t0 = time_ns()
        prefill!(st, m, toks)
        AMDGPU.synchronize()
        (time_ns() - t0) / 1.0e9
    end
    release!(st)
    println("$name parts = $parts pp$N: ", round(N / median(ts); digits = 1), " tokens/s (median of $reps; fastest ", round(N / minimum(ts); digits = 1), ")")
    flush(stdout)
end
