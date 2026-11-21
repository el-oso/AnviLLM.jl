# Decode speed: greedy tokens per second right after the test prompt (64 tokens) and at
# positions 1000–1031, with the next token chosen on the device and read back (4 bytes)
# every token.
#
#   julia --project=bench bench/remeasure/decode.jl [CACHE] [separate|direct|persistent] [31b|26b|qwen27b|qwenpi|35b|muse]
#
# CACHE is the key and value cache type: `Float16` (the default), `Float32`, or llama.cpp's
# names, one for both or `k,v` (`q8_0`, `q8_0,q4_0`, ...).
#
# The second argument chooses how each step is launched: `separate` (the default) is
# `ModelState`'s default, separate launches for the junctions between blocks, recorded and
# replayed as HIP graphs; `direct` the same launches made directly (`graphs = false`);
# `persistent` the junctions as persistent kernels, launched directly. The prompt is the
# token ids of the model's test reference (test/data/<model>_ref.txt, the first line). A
# timed range includes the steps that record new graphs: at its start, and where attention
# reaches another 64-position chunk (positions 64 and 1024 here).
#
# Each range is decoded twice from the same start and the second run timed, so every
# kernel (the chunked attention starts at 65 positions) is compiled before timing.
using AnviLLM, GGUFForge, AMDGPU

const MODELS = Dict(
    "31b" => ("gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", "gemma4_31b_ref.txt"),
    "26b" => ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gemma4_26b_ref.txt"),
    "qwen27b" => ("ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf", "qwen35_27b_ref.txt"),
    "qwenpi" => ("Qwen3.8-27B-pi-Q4_K_M.gguf", "qwen35_27b_ref.txt"),
    "35b" => ("Ornith-1.5-35B-Q4_K_M.gguf", "qwen35moe_35b_ref.txt"),
    "muse" => ("muse/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf", "muse_glimmer_ref.txt"),
    "swift" => ("ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf", "swift_iq3s_ref.txt"),
)
file, ref = MODELS[get(ARGS, 3, "31b")]
const CACHE_NAMES = Dict(
    "Float32" => F32Format(), "Float16" => F16Format(), "f32" => F32Format(), "f16" => F16Format(),
    "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(), "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(),
    "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(), "f8_e4m3" => F8E4M3Format(),
)
cache = get(ARGS, 1, "Float16")
names = split(cache, ",")
cache_k, cache_v = CACHE_NAMES[first(names)], CACHE_NAMES[last(names)]
mode = get(ARGS, 2, "separate")
persistent, graphs = Dict("separate" => (false, true), "direct" => (false, false), "persistent" => (true, false))[mode]

f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", file))
m = load_model(f, ROCArray)
st = ModelState(m, ROCArray; nctx = 2048, cache_k, cache_v, persistent, graphs)
ids = parse.(Int32, split(first(filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "..", "..", "test", "data", ref)))), ','))

function decode(start, n)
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

for (t, id) in enumerate(ids)
    forward!(st, m, id, t - 1)
end
greedy!(st); decode(length(ids), 64)
greedy!(st); short = decode(length(ids), 64)
p = length(ids) + 64
while p < 1000
    forward!(st, m, ids[p % length(ids) + 1], p)
    global p += 1
end
greedy!(st); decode(p, 32)
greedy!(st); long = decode(p, 32)
println(
    "$file, $cache cache, $mode launches: $(round(short, digits = 2)) tokens/s at positions $(length(ids))–$(length(ids) + 63); ",
    "$(round(long, digits = 2)) at $(p)–$(p + 31)"
)
