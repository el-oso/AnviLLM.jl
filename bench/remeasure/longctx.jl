# Prompt speed, decode speed and VRAM at long context.
#
#   julia --project=bench bench/remeasure/longctx.jl [31b|26b|qwen27b] [length]...
#
# For each length L (default 8192 32768 65536 131072), in one process per model: a state of
# `nctx = L + 64` positions with a Float16 cache and chunk 512 (`ModelState`'s defaults
# otherwise), `prefill!` of L random token ids from empty (after a short untimed prefill that
# compiles the kernels; `reps` timed runs only at 8192, one at longer lengths), then decode
# at depth L: 32 greedy steps with the token read back, run twice over the same positions
# and the second timed, five times, median reported. VRAM is
# /sys/class/drm/card1/device/mem_info_vram_used minus its value before the model is loaded.
# One JSON line per length goes to bench/results/longctx/anvillm_<model>_<L>.json.
using AnviLLM, GGUFForge, AMDGPU, Random, Statistics

const MODELS = Dict(
    "31b" => "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
    "26b" => "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
    "qwen27b" => "Qwen3.8-27B-pi-Q4_K_M.gguf",
)
const VRAM = "/sys/class/drm/card1/device/mem_info_vram_used"
vram() = parse(Int, readchomp(VRAM))

name = get(ARGS, 1, "31b")
lengths = length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [8192, 32768, 65536, 131072]
outdir = joinpath(@__DIR__, "..", "results", "longctx")
mkpath(outdir)

f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", MODELS[name]))
base = vram()
m = load_model(f, ROCArray)
AMDGPU.synchronize()
weights = vram() - base
println("$name: weights $(round(weights / 2^30; digits = 2)) GiB")

function decode(st, m, start, n)
    AMDGPU.synchronize()
    t0 = time_ns()
    for i in 0:(n - 1)
        Array(st.row)
        forward!(st, m, start + i)
        greedy!(st)
    end
    AMDGPU.synchronize()
    return n / ((time_ns() - t0) / 1.0e9)
end

for L in lengths
    result = (; model = name, L, weights)
    try
        st = ModelState(m, ROCArray; nctx = L + 64, cache_k = F16Format(), cache_v = F16Format(), chunk = 512)
        AMDGPU.synchronize()
        after_state = vram() - base
        toks = Int32.(rand(MersenneTwister(9), 100:50000, L))
        prefill!(st, m, toks[1:1024])
        AMDGPU.synchronize()
        reps = L <= 8192 ? 3 : 1
        ts = map(1:reps) do _
            t0 = time_ns()
            prefill!(st, m, toks)
            AMDGPU.synchronize()
            (time_ns() - t0) / 1.0e9
        end
        after_prefill = vram() - base
        pp = L / median(ts)
        greedy!(st)
        decode(st, m, L, 32)
        tg = [(greedy!(st); decode(st, m, L, 32)) for _ in 1:5]
        after_decode = vram() - base
        result = (; result..., nctx = L + 64, pp, pp_seconds = median(ts), tg = median(tg), tg_all = tg, vram_state = after_state, vram_after_prefill = after_prefill, vram_after_decode = after_decode)
        release!(st)
    catch e
        result = (; result..., error = sprint(showerror, e)[1:min(end, 300)], vram_at_error = vram() - base)
        println("L = $L failed: ", result.error)
    end
    open(joinpath(outdir, "anvillm_$(name)_$L.json"), "w") do io
        print(io, "{")
        print(io, join(("\"$k\": " * (v isa AbstractString ? repr(v) : v isa Tuple ? string(collect(v)) : string(v)) for (k, v) in pairs(result)), ", "))
        println(io, "}")
    end
    println(result)
    flush(stdout)
end
