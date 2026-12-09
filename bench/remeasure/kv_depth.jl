# Prompt (prefill) tokens/s at depth per cache type — the KV-cache read/write tax on
# AnviLLM's prefill path, measured end-to-end as pp = tokens / prefill! seconds.
#
# One process (one model load) looping cache types and depths; the protocol mirrors
# longctx.jl (random token ids, an untimed prefill that compiles the cache format's
# kernels, then timed prefill reps from a reset state) but skips decode and reports only
# prompt speed. The f16-vs-quantized difference at depth is the cache tax: everything
# else (weights, MoE, delta-net, dense projections) is identical between the configs, so
# the gap isolates the quantized cache's read (chunk_attention!) and write (attn_heads!)
# cost. This is item B's measurement (IMPROVEMENT_PLAN.md): the tax the pool-layout read
# fix would remove.
#
#   julia --project=bench bench/remeasure/kv_depth.jl <model.gguf> <depth>...
#   REPS=3 julia ...            (timed reps per config-depth, default 2; median reported)
using AnviLLM, GGUFForge, AMDGPU, Random, Statistics

const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
    "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(), "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(), "f8_e4m3" => F8E4M3Format(),
)
const CONFIGS = [("f16", "f16"), ("q8_0", "q4_0"), ("q4_0", "q4_0")]

length(ARGS) >= 2 || error("usage: kv_depth.jl <model.gguf> <depth>...")
path = ARGS[1]
depths = parse.(Int, ARGS[2:end])
reps = parse(Int, get(ENV, "REPS", "2"))

f = occursin(r"-\d{5}-of-\d{5}\.gguf$", path) ? AnviLLM.read_split_gguf(path) : read_gguf(path)
println("loading model ", basename(path), " ...")
flush(stdout)
m = load_model(f, ROCArray)
println("model loaded; depths $depths, REPS=$reps")
flush(stdout)

for L in depths
    toks = Int32.(rand(MersenneTwister(9), 100:50000, L))
    for (ck, cv) in CONFIGS
        cache_k, cache_v = CACHE_NAMES[ck], CACHE_NAMES[cv]
        st = ModelState(m, ROCArray; nctx = L + 64, cache_k, cache_v, chunk = 512)
        prefill!(st, m, toks)  # untimed: compile this cache format's kernels
        ts = Float64[]
        for _ in 1:reps
            reset!(st)
            AMDGPU.synchronize()
            t0 = time_ns()
            prefill!(st, m, toks)
            AMDGPU.synchronize()
            push!(ts, (time_ns() - t0) / 1.0e9)
        end
        println("depth $L  $ck/$cv: pp = $(round(L / median(ts); digits = 1)) tokens/s  (median of $reps; runs $(round.(L ./ ts; digits = 1)))")
        flush(stdout)
        release!(st)
    end
end
