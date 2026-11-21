# Decode and prompt speed with one key and value cache type, in one process: greedy tokens per
# second right after the test prompt (64 tokens) and after 4000 tokens of TEXT (32 tokens), and
# `prefill!` tokens per second for 512 and 2048 tokens of TEXT in chunks of 512.
#
#   julia --project=bench bench/remeasure/cache_speed.jl <qwenpi|35b> <cache> <text.txt> [reps]
#
# <cache> is llama.cpp's name for both caches, or `k,v` (`f16`, `f8_e4m3`, `q8_0,q4_0`, ...).
# Each range is decoded once untimed (compilation), then `reps` times (default 5), and the
# median is printed, as the prompts' medians and fastest times are.
using AnviLLM, GGUFForge, AMDGPU, Statistics

const MODELS = Dict(
    "qwenpi" => ("Qwen3.8-27B-pi-Q4_K_M.gguf", "qwen35_27b_ref.txt"),
    "35b" => ("Ornith-1.5-35B-Q4_K_M.gguf", "qwen35moe_35b_ref.txt"),
)
const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
    "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(), "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(),
    "f8_e4m3" => F8E4M3Format(),
)
name, cache, textfile = ARGS[1:3]
reps = parse(Int, get(ARGS, 4, "5"))
names = split(cache, ",")
cache_k, cache_v = CACHE_NAMES[first(names)], CACHE_NAMES[last(names)]
file, ref = MODELS[name]

f = read_gguf(joinpath("/home/el_oso/Documents/claude/ornith15/models", file))
m = load_model(f, ROCArray; cache_k, cache_v)
text = tokenize(GGUFTokenizer(f), read(textfile, String))
length(text) >= 4000 || error("$textfile has $(length(text)) tokens, fewer than 4000")
ref_ids = parse.(Int32, split(first(filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "..", "..", "test", "data", ref)))), ','))
st = ModelState(m, ROCArray; nctx = 4224, cache_k, cache_v, chunk = 512)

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
function timed_decode(start, n)
    greedy!(st)
    decode(start, n)
    return median([(greedy!(st); decode(start, n)) for _ in 1:reps])
end

for (t, id) in enumerate(ref_ids)
    forward!(st, m, id, t - 1)
end
short = timed_decode(length(ref_ids), 64)
println("$name $cache decode $(length(ref_ids))-$(length(ref_ids) + 63): $(round(short; digits = 2)) tokens/s (median of $reps)")
flush(stdout)

reset!(st)
prefill!(st, m, Int32.(text[1:4000]))
println("$name $cache decode 4000-4031: $(round(timed_decode(4000, 32); digits = 2)) tokens/s (median of $reps)")
flush(stdout)
release!(st)

for N in (512, 2048)
    st = ModelState(m, ROCArray; nctx = N, cache_k, cache_v, chunk = 512)
    toks = Int32.(text[1:N])
    prefill!(st, m, toks)
    AMDGPU.synchronize()
    ts = map(1:reps) do _
        t0 = time_ns()
        prefill!(st, m, toks)
        AMDGPU.synchronize()
        (time_ns() - t0) / 1.0e9
    end
    release!(st)
    println("$name $cache pp$N: $(round(N / median(ts); digits = 1)) tokens/s (median of $reps; fastest $(round(N / minimum(ts); digits = 1)))")
    flush(stdout)
end
