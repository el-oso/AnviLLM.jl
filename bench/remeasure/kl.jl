# Per-position KL drift between two cache types of one model, for the KV-format gates
# (KV_QUANT_PLAN.md) and for drift detection after kernel changes.
#
#   julia --project=bench bench/remeasure/kl.jl dual <model.gguf> <corpus.txt>
#   julia --project=bench bench/remeasure/kl.jl record <model.gguf> <corpus.txt> <golden.txt>
#   julia --project=bench bench/remeasure/kl.jl compare <goldenA.txt> <goldenB.txt>
#
# `dual` teacher-forces the corpus through two ModelStates of one loaded model in
# lockstep: the CACHE side (environment; llama.cpp's cache type names, one for both or
# `k,v`, default `f16`) as A and the REF_CACHE side (default `f16`) as B. Per scored
# position the kernel reports KL(A ‖ B) over the full vocabulary, the top-1 agreement,
# the target token's Δlog p (B − A), and both log-sum-exps. `record` runs the CACHE
# side alone and writes the per-position golden a `compare` reads; `compare` aligns two
# goldens by position.
#
# Scored positions: every token of every 512-position slice except a slice's last — its
# next token belongs to the next slice, which that pass does not hold. Token ids are
# 0-based; the corpus is tokenized with the model's own tokenizer (BOS included when the
# vocabulary adds one). A split GGUF (`NAME-00001-of-N.gguf`) is read through all shards.
using AnviLLM, GGUFForge, AMDGPU, Statistics, KernelAbstractions

const CACHE_NAMES = Dict(
    "f32" => F32Format(), "f16" => F16Format(), "q8_0" => Q8_0Format(), "q4_0" => Q4_0Format(),
    "q4_1" => Q4_1Format(), "q5_0" => Q5_0Format(), "q5_1" => Q5_1Format(), "iq4_nl" => IQ4_NLFormat(), "f8_e4m3" => F8E4M3Format(),
)
function cache_pair(names)
    parts = split(names, ",")
    return CACHE_NAMES[first(parts)], CACHE_NAMES[last(parts)]
end

# One column of `out` per scored position, 10 values: the KL of A against B, the target
# token's log-probability difference (B − A), both log-sum-exps, each side's top-1 id
# (0-based) and its (softcapped) logit, and both target log-probabilities.
const KL_OUT_SLOTS = 10

# Per position (one workgroup of 256 threads over the vocabulary): the capped maxima and
# their indices, the sum-exps around them, then the KL as Σ_v p_A(v)·(log p_A(v) −
# log p_B(v)) in a third pass — the same structure as ppl.jl's nll_kernel!, with B's
# logits alongside A's. Ties in the top-1 keep the lower thread's index (deterministic,
# not necessarily the lowest id). Softcap c: x -> c·tanh(x/c) applied to both sides
# everywhere, as all_logits! does.
@kernel function kl_kernel!(out, @Const(La), @Const(Lb), @Const(target), V, c)
    col = @index(Group, Linear)
    t = @index(Local, Linear)
    base = (col - 1) * V
    tgt = target[col] + 1

    rmax_a = @localmem Float32 256
    ridx_a = @localmem Float32 256
    rmax_b = @localmem Float32 256
    ridx_b = @localmem Float32 256
    ma, ia = -Inf32, 0.0f0
    mb, ib = -Inf32, 0.0f0
    for i in t:256:V
        x = La[base + i]
        x = iszero(c) ? x : c * tanh(x / c)
        if x > ma
            ma, ia = x, Float32(i)
        end
        y = Lb[base + i]
        y = iszero(c) ? y : c * tanh(y / c)
        if y > mb
            mb, ib = y, Float32(i)
        end
    end
    rmax_a[t] = ma
    ridx_a[t] = ia
    rmax_b[t] = mb
    ridx_b[t] = ib
    @synchronize
    stride = 128
    while stride >= 1
        if t <= stride
            if rmax_b[t + stride] > rmax_b[t]
                rmax_b[t] = rmax_b[t + stride]
                ridx_b[t] = ridx_b[t + stride]
            end
            if rmax_a[t + stride] > rmax_a[t]
                rmax_a[t] = rmax_a[t + stride]
                ridx_a[t] = ridx_a[t + stride]
            end
        end
        @synchronize
        stride >>= 1
    end
    ga, gb = rmax_a[1], rmax_b[1]
    ida = Int(ridx_a[1]) - 1  # 0-based ids
    idb = Int(ridx_b[1]) - 1
    @synchronize

    rsum_a = @localmem Float32 256
    rsum_b = @localmem Float32 256
    sa, sb = 0.0f0, 0.0f0
    for i in t:256:V
        x = La[base + i]
        x = iszero(c) ? x : c * tanh(x / c)
        sa += exp(x - ga)
        y = Lb[base + i]
        y = iszero(c) ? y : c * tanh(y / c)
        sb += exp(y - gb)
    end
    rsum_a[t] = sa
    rsum_b[t] = sb
    @synchronize
    stride = 128
    while stride >= 1
        if t <= stride
            rsum_a[t] += rsum_a[t + stride]
            rsum_b[t] += rsum_b[t + stride]
        end
        @synchronize
        stride >>= 1
    end
    lse_a = ga + log(rsum_a[1])
    lse_b = gb + log(rsum_b[1])
    xa = La[base + tgt]
    xa = iszero(c) ? xa : c * tanh(xa / c)
    yb = Lb[base + tgt]
    yb = iszero(c) ? yb : c * tanh(yb / c)
    lpa = xa - lse_a
    lpb = yb - lse_b
    @synchronize

    rkl = @localmem Float32 256
    sk = 0.0f0
    for i in t:256:V
        x = La[base + i]
        x = iszero(c) ? x : c * tanh(x / c)
        p = exp(x - lse_a)
        y = Lb[base + i]
        y = iszero(c) ? y : c * tanh(y / c)
        sk += p * ((x - lse_a) - (y - lse_b))
    end
    rkl[t] = sk
    @synchronize
    stride = 128
    while stride >= 1
        if t <= stride
            rkl[t] += rkl[t + stride]
        end
        @synchronize
        stride >>= 1
    end

    if t == 1
        o = (col - 1) * KL_OUT_SLOTS
        out[o + 1] = rkl[1]
        out[o + 2] = lpb - lpa
        out[o + 3] = lse_a
        out[o + 4] = lse_b
        out[o + 5] = Float32(ida)
        out[o + 6] = iszero(c) ? La[base + ida + 1] : c * tanh(La[base + ida + 1] / c)
        out[o + 7] = Float32(idb)
        out[o + 8] = iszero(c) ? Lb[base + idb + 1] : c * tanh(Lb[base + idb + 1] / c)
        out[o + 9] = lpa
        out[o + 10] = lpb
    end
end

mode = isempty(ARGS) ? "" : first(ARGS)
if mode == "compare"
    length(ARGS) == 3 || error("usage: kl.jl compare <goldenA.txt> <goldenB.txt>")
    function read_golden(path)
        d = Dict{Int, Tuple{Int, Float64, Int, Float64, Float64}}()
        for line in eachline(path)
            startswith(line, "#") && continue
            strip(line) == "" && continue
            p, tid, lpa, top1, top1v, lse = split(line)
            d[parse(Int, p)] = (parse(Int, tid), parse(Float64, lpa), parse(Int, top1), parse(Float64, top1v), parse(Float64, lse))
        end
        return d
    end
    a, b = read_golden(ARGS[2]), read_golden(ARGS[3])
    common = sort(collect(keys(a)) ∩ collect(keys(b)))
    isempty(common) && error("the goldens share no positions")
    agree = mean(a[p][3] == b[p][3] for p in common)
    dl = [abs(b[p][2] - a[p][2]) for p in common]
    ds = [abs(b[p][5] - a[p][5]) for p in common]
    println("positions aligned: $(length(common)) of $(length(a)) / $(length(b))")
    println("top-1 agreement: $(round(100 * agree; digits = 2))%")
    println("|Δ target logp|: median $(round(median(dl); digits = 4)), max $(round(maximum(dl); digits = 4))")
    println("|Δ lse|: median $(round(median(ds); digits = 4)), max $(round(maximum(ds); digits = 4))")
    exit(0)
end

mode in ("dual", "record") || error("usage: kl.jl dual|record <model.gguf> <corpus.txt> [golden.txt], or kl.jl compare <goldenA> <goldenB>")
length(ARGS) >= (mode == "record" ? 4 : 3) || error("usage: kl.jl dual|record <model.gguf> <corpus.txt> [golden.txt]")
kind, path, corpus = mode, ARGS[2], ARGS[3]
golden = ARGS[4:end]

f = occursin(r"-\d{5}-of-\d{5}\.gguf$", path) ? AnviLLM.read_split_gguf(path) : read_gguf(path)
tok = GGUFTokenizer(f)
ids = Int32.(tokenize(tok, read(corpus, String)))
N = length(ids)
N >= 2 || error("the corpus tokenizes to $(N) token(s); at least 2 are needed")
println("corpus: $(N) tokens from $(corpus)")

m = load_model(f, ROCArray)
V = m.output.w.M
n = m.nembd
c = m.output.softcap
const LA = ROCArray{Float32}(undef, V, 128)
const LB = ROCArray{Float32}(undef, V, 128)
const KL_OUT = ROCArray{Float32}(undef, 128 * KL_OUT_SLOTS)
const KL_TGT = ROCArray{Int32}(undef, 128)

# The logits of `cols` (1-based, contiguous, within the current chunk) of both states
# into LA/LB, then one kl_kernel! launch over them: the same batching as ppl.jl's
# nll_cols (four columns per matvec_cols!, 128 positions per launch).
function kl_cols(st_a, st_b, cols, targets)
    res = Float32[]
    for blk in Iterators.partition(eachindex(cols), 128)
        T = length(blk)
        for g in Iterators.partition(1:T, 4)
            ya = view(vec(LA), ((first(g) - 1) * V + 1):(last(g) * V))
            yb = view(vec(LB), ((first(g) - 1) * V + 1):(last(g) * V))
            span = ((cols[blk[first(g)]] - 1) * n + 1):(cols[blk[last(g)]] * n)
            matvec_cols!(ya, m.output.w, view(st_a.pre.h, span), length(g))
            matvec_cols!(yb, m.output.w, view(st_b.pre.h, span), length(g))
        end
        AMDGPU.synchronize()
        copyto!(KL_TGT, 1, targets[blk], 1, T)
        AMDGPU.synchronize()
        kl_kernel!(ROCBackend(), 256)(KL_OUT, LA, LB, KL_TGT, V, c; ndrange = 256 * T)
        AMDGPU.synchronize()
        append!(res, Array(view(KL_OUT, 1:(T * KL_OUT_SLOTS))))
    end
    return res
end

cache_k, cache_v = cache_pair(get(ENV, "CACHE", "f16"))
ref_k, ref_v = cache_pair(get(ENV, "REF_CACHE", "f16"))
st_a = ModelState(m, ROCArray; nctx = N + 16, cache_k = cache_k, cache_v = cache_v, chunk = 512)
st_b = kind == "dual" ? ModelState(m, ROCArray; nctx = N + 16, cache_k = ref_k, cache_v = ref_v, chunk = 512) : st_a

positions, targets, results = Int[], Int32[], Float32[]
for off in 0:512:(N - 1)
    hi = min(off + 512, N)
    slice = ids[(off + 1):hi]
    T = length(slice)
    prefill!(st_a, m, slice, off)
    kind == "dual" && prefill!(st_b, m, slice, off)
    T >= 2 || continue
    append!(positions, off .+ (0:(T - 2)))
    append!(targets, slice[2:T])
    append!(results, kl_cols(st_a, st_b, 1:(T - 1), slice[2:T]))
end
release!(st_a)
kind == "dual" && release!(st_b)
isempty(positions) && error("no scored positions")

if kind == "record"
    length(golden) == 1 || error("record writes its golden to the path ARGS[4]")
    open(golden[1], "w") do io
        println(io, "# KL reference (bench/remeasure/kl.jl record) for ", basename(path))
        println(io, "# corpus: ", corpus, "  CACHE=", get(ENV, "CACHE", "f16"))
        println(io, "# Per scored position: pos target_id target_logp top1_id top1_logit lse")
        for i in eachindex(positions)
            o = (i - 1) * KL_OUT_SLOTS + 1
            r = results[o:(o + KL_OUT_SLOTS - 1)]
            println(io, positions[i], " ", targets[i], " ", r[9], " ", Int(r[5]), " ", r[6], " ", r[3])
        end
    end
    println("golden written: ", golden[1], " ($(length(positions)) positions)")
else
    kl = Float64[]
    agree = Bool[]
    dl = Float64[]
    ds = Float64[]
    lpa_all = Float64[]
    lpb_all = Float64[]
    for i in eachindex(positions)
        o = (i - 1) * KL_OUT_SLOTS + 1
        r = results[o:(o + KL_OUT_SLOTS - 1)]
        push!(kl, r[1])
        push!(agree, Int(r[5]) == Int(r[7]))
        push!(dl, abs(r[2]))
        push!(ds, abs(r[4] - r[3]))
        push!(lpa_all, r[9])
        push!(lpb_all, r[10])
    end
    println("positions scored: $(length(kl))   (CACHE=$(get(ENV, "CACHE", "f16")) vs REF_CACHE=$(get(ENV, "REF_CACHE", "f16")))")
    println("KL: mean $(round(mean(kl); digits = 5)), median $(round(median(kl); digits = 5)), max $(round(maximum(kl); digits = 5))")
    println("top-1 agreement: $(round(100 * mean(agree); digits = 2))%")
    println("|Δ target logp|: median $(round(median(dl); digits = 4)), max $(round(maximum(dl); digits = 4))")
    println("|Δ lse|: median $(round(median(ds); digits = 4)), max $(round(maximum(ds); digits = 4))")
    println("perplexity: cache $(round(exp(-mean(lpa_all)); digits = 4)), reference $(round(exp(-mean(lpb_all)); digits = 4))")
end
