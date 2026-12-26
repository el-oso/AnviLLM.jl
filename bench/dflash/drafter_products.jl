# Time of every weight product of a DFlash cycle on Muse Glimmer 1.5 and its drafter, on each path that can run it:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/drafter_products.jl TARGET DRAFTER
#
# One line per (shape, T, path), each shape once per set:
#
#   PRODUCT set name fmt K M T path kernels µs bytes floor_µs ratio
#
# `set` is drafter (the 9 layer products, the head and the selector's hidden table), inject (the fc; the k and v of
# every layer are the drafter's k and v) or glimmer (the target's 6 distinct shapes). `path` is `matmul` for every T
# and `cols` (`matvec_cols!`) for T <= COLS_MAX; the down product's `cols` input is the precomputed `silu_glu.(gate, up)`
# and its `matmul` input the fused pair form. `kernels` lists the kernel labels one call launches with their counts.
# `µs` is the median of 50 calls, each between two device synchronizations, after 5 warm calls. `floor_µs` is `bytes`
# at 640 GB/s and `ratio` is `µs / floor_µs`. A path that rejects a shape prints `UNAVAILABLE` and the error instead.
#
# Also `TOPK n µs` (`topk_rows!` over V = 202048 logits per row, the drafter's k per row) and `BLOCKATTN T µs window W`
# (the block attention at position 1024 of the drafter's first full-attention layer, or of its first layer if none is).
# Activations are `randn`; the times do not depend on the values.
include(joinpath(@__DIR__, "cycle_breakdown.jl"))

const T_LIST = (1, 2, 3, 4, 8, 9, 12, 16)
const WARM = 5
const REPS = 50
const FLOOR_GBPS = 640.0
const VOCAB = 202048

median_of(v) = (s = sort(v); iseven(length(s)) ? (s[length(s) ÷ 2] + s[length(s) ÷ 2 + 1]) / 2 : s[(length(s) + 1) ÷ 2])

# Median µs of `f()` over `reps` calls after `warm`, each between two synchronizations of `backend`.
function time_us(f, backend; warm = WARM, reps = REPS)
    for _ in 1:warm
        f()
    end
    KA.synchronize(backend)
    ts = map(1:reps) do _
        KA.synchronize(backend)
        t0 = time_ns()
        f()
        KA.synchronize(backend)
        (time_ns() - t0) / 1.0e3
    end
    return median_of(ts)
end

# The kernel labels one call of `f` launches, with counts, as one token.
function kernels_of(f, backend)
    KA.synchronize(backend)
    take_events!(backend)
    COUNT[] = true
    PROF[] = true
    try
        f()
        KA.synchronize(backend)
    finally
        COUNT[] = false
        PROF[] = false
    end
    _, counts = take_events!(backend)
    isempty(counts) && return "none"
    return join(("$(replace(l, ' ' => '@'))x$n" for (l, n) in sort!(collect(counts))), ",")
end

# (set, name, weight) of every product, a (fmt, K, M) once per set; the inject set leaves out what the drafter has.
function product_list(f, m, head, to_device)
    L = head.layers[1].mats
    drafter = [
        ("conv_proj", L.attn_conv_proj), ("q", L.q), ("k", L.k), ("o", L.o), ("gate", L.gate), ("down", L.down),
        ("head", head.output), ("selector", head.selector.hidden),
    ]
    inject = [("fc", head.fc)]
    # Inject's k and v, which the drafter set holds as its k: layer 1's v has its k's shape and every layer's k and v its (K, M).
    (L.v.fmt, L.v.K, L.v.M) == (L.k.fmt, L.k.K, L.k.M) || error("the drafter's v is not the shape of its k")
    for (i, l) in enumerate(head.layers), n in (:k, :v)
        w = getproperty(l.mats, n)
        (w.K, w.M) == (L.k.K, L.k.M) || error("layer $i's $n is $(w.K) by $(w.M), not the size of layer 1's k")
    end
    q(name) = AnviLLM.QWeight(f, name, to_device)
    glimmer = [
        ("gate", q("blk.0.ffn_gate.weight")), ("down", q("blk.0.ffn_down.weight")), ("q", q("blk.0.attn_q.weight")),
        ("o", q("blk.0.attn_output.weight")), ("k", q("blk.0.attn_k.weight")), ("output", m.output.w),
    ]
    shape(w) = (w.fmt, w.K, w.M)
    once(set, L) = [(set, n, w) for (i, (n, w)) in enumerate(L) if shape(w) ∉ shape.(last.(L[1:(i - 1)]))]
    # Glimmer's attention input projection as the model stacks it: q, gate, k, v, 6656 → 8704.
    qkv = [("qkv", only(AnviLLM.projections(f, ["blk.0.attn_q.weight", "blk.0.attn_gate.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"], to_device)))]
    return vcat(once("drafter", drafter), once("inject", inject), once("glimmer", glimmer), once("glimmer_qkv", qkv))
end

function time_product(set, name, w, DevArray)
    (; fmt, K, M) = w
    backend = KA.get_backend(w.data)
    Tmax = maximum(T_LIST)
    x = DevArray(randn(Float32, K * Tmax))
    y = DevArray(zeros(Float32, M * Tmax))
    packed = DevArray(zeros(Float16, AnviLLM.matmul_scratch_length(fmt, K, Tmax)))
    isdown = name == "down"
    up = isdown ? DevArray(randn(Float32, K * Tmax)) : nothing
    glu = isdown ? AnviLLM.silu_glu.(x, up) : x
    bytes = sizeof(w.data)
    floor_us = bytes / (FLOOR_GBPS * 1.0e3)
    for T in T_LIST
        xt, yt = view(x, 1:(K * T)), view(y, 1:(M * T))
        paths = Pair{String, Any}[
            "matmul" => () -> AnviLLM.matmul!(yt, w.data, xt, fmt, K, M; packed, pair = isdown ? (view(up, 1:(K * T)), AnviLLM.silu_glu) : nothing),
        ]
        T <= AnviLLM.COLS_MAX && push!(paths, "cols" => () -> AnviLLM.matvec_cols!(yt, w, view(glu, 1:(K * T)), T))
        for (path, call) in paths
            prefix = "PRODUCT $set $name $(nameof(typeof(fmt))) $K $M $T $path"
            try
                kernels = kernels_of(call, backend)
                us = time_us(call, backend)
                @printf("%s %s %.1f %d %.1f %.2f\n", prefix, kernels, us, bytes, floor_us, us / floor_us)
            catch e
                # Only `matvec_cols!` rejecting a multi-matrix weight is an unavailable path; anything else aborts.
                path == "cols" && e isa ArgumentError && occursin("takes a weight of one matrix", e.msg) || rethrow()
                println(prefix, " UNAVAILABLE ", e.msg)
            end
            flush(stdout)
        end
    end
    return nothing
end

function time_topk(head, DevArray; V = VOCAB)
    k = head.topk
    for n in (3, 7, 15)
        logits = DevArray(randn(Float32, V * n))
        ids, vals = DevArray(zeros(Int32, k * n)), DevArray(zeros(Float32, k * n))
        nt = k * n * cld(V, AnviLLM.TOPK_SPAN)
        part_ids, part_vals = DevArray(zeros(Int32, nt)), DevArray(zeros(Float32, nt))
        us = time_us(() -> AnviLLM.topk_rows!(ids, vals, logits, V, k; part_ids, part_vals), KA.get_backend(logits))
        @printf("TOPK %d %.1f\n", n, us)
        flush(stdout)
    end
    return nothing
end

function time_block_attention(head, ds, DevArray; pos0 = 1024)
    i = something(findfirst(L -> iszero(L.window), head.layers), 1)
    L, c = head.layers[i], ds.caches[i]
    hd, nh, nkv = head.headdim, head.nheads, head.nkv
    for T in (4, 8, 16)
        q, att = DevArray(randn(Float32, nh * hd * T)), DevArray(zeros(Float32, nh * hd * T))
        backend = KA.get_backend(att)
        call() = AnviLLM.block_attention_kernel!(backend, hd)(
            att, q, c.k, c.v, pos0, L.window, pos0 + T - 1, head.causal, 1.0f0 / sqrt(Float32(hd)), Val(c.nslots), Val(hd), Val(nh), Val(nkv);
            ndrange = hd * nh * T,
        )
        us = time_us(call, backend)
        @printf("BLOCKATTN %d %.1f window %d\n", T, us, L.window)
        flush(stdout)
    end
    return nothing
end

# Every product, `topk_rows!` and the block attention of the target `f`, `m` and the drafter `head`.
function run_products(f, m, head, DevArray; V = VOCAB, pos0 = 1024)
    ds = AnviLLM.DFlashState(head, m; ctx = pos0 + maximum(T_LIST), chunk = max(512, head.block_size))
    for (set, name, w) in product_list(f, m, head, DevArray)
        time_product(set, name, w, DevArray)
    end
    time_topk(head, DevArray; V)
    time_block_attention(head, ds, DevArray; pos0)
    return nothing
end

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    f, m = load_target(target, 64)
    t0 = time()
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    AMDGPU.synchronize()
    @printf("LOAD %s: %.1f s\n", basename(drafter), time() - t0)
    report("after loading the drafter")
    run_products(f, m, head, ROCArray)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
