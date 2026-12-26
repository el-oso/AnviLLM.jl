@testitem "dory2_params reads the synthetic file and the real file's key set" begin
    using AnviLLM, GGUFForge

    p = AnviLLM.dory2_params(read_gguf(AnviLLM.dory2_synthetic()).metadata)
    @test p.pattern == "M*M-*-M" && p.loops_default == 4 && p.kv_mode === :per_loop
    @test p.hdn.kheads == 2 && p.hdn.heads == 4 && p.hdn.dk == 64 && p.hdn.dv == 32 && p.hdn.r == 3 && p.hdn.norm_group == 64
    @test (p.n, p.nvocab, p.ninput, p.nrec, p.nout, p.max_loops, p.ncond, p.adapter_rank) == (256, 512, 2, 3, 2, 4, 32, 32)
    @test p.input_mixing && (p.nh, p.nkv, p.hd, p.ff) == (4, 2, 64, 512)
    @test p.physical == AnviLLM.dory2_virtual(p, 4)
    @test AnviLLM.dory2_virtual(p, 2) == [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]
    @test AnviLLM.dory2_virtual(p, 1) == 0:6
    @test [AnviLLM.dory2_cache_slot(p, 2, il, :last_loop) for il in 0:9] == [0, 1, 2, 3, 4, 5, 6, 4, 8, 9]
    @test [AnviLLM.dory2_cache_slot(p, 2, il, :per_loop) for il in 0:9] == 0:9
    @test [AnviLLM.dory2_cache_slot(p, 1, il, :last_loop) for il in 0:6] == 0:6
    # k = 3: the recurrent attention (physical 4, virtual 4, 7 and 10) shares slot 4 under last_loop.
    @test [AnviLLM.dory2_cache_slot(p, 3, il, :last_loop) for il in 0:12] == [0, 1, 2, 3, 4, 5, 6, 4, 8, 9, 4, 11, 12]
    @test [AnviLLM.dory2_cache_slot(p, 3, il, :per_loop) for il in 0:12] == 0:12
    @test_throws "expected :per_loop or :last_loop" AnviLLM.dory2_cache_slot(p, 2, 0, :lastloop)

    # The dory2.* keys of NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf, read from its header; the contract adds the optional vocab_size.
    real = [
        "block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
        "attention.layer_norm_rms_epsilon", "attention.key_length", "attention.value_length", "input_layer_count", "recurrent_layer_count",
        "output_layer_count", "num_loops", "layer_pattern", "recurrent_kv_cache_mode", "loop_conditioning.hidden_size",
        "loop_conditioning.max_loops", "loop_adapter_rank", "loop_input_mixing", "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size",
        "ssm.time_step_rank", "ssm.group_count", "ssm.householder_count",
    ]
    @test sort(AnviLLM.DORY2_KEYS) == sort(["dory2." * k for k in real] ∪ ["dory2.vocab_size"])
    f = AnviLLM.dory2_synthetic_gguf()
    @test sort(filter(startswith("dory2."), collect(keys(f.metadata)))) == sort(AnviLLM.DORY2_KEYS)
    # llama.cpp defaults head_count_kv to head_count and key_length, value_length to embedding_length / head_count.
    md = copy(f.metadata)
    foreach(k -> delete!(md, "dory2.attention." * k), ("head_count_kv", "key_length", "value_length"))
    q = AnviLLM.dory2_params(md)
    @test (q.nkv, q.hd) == (4, 64)
    # Without vocab_size the vocabulary is the tokenizer's.
    md = copy(f.metadata)
    delete!(md, "dory2.vocab_size")
    md["tokenizer.ggml.tokens"] = fill("a", 77)
    @test AnviLLM.dory2_params(md).nvocab == 77
end

@testitem "a dory2 file with an unknown, missing or invalid key is refused naming it and DORY2_REVISION" begin
    using AnviLLM, GGUFForge

    base = AnviLLM.dory2_synthetic_gguf().metadata
    # `edit` changes a copy of the metadata: a pair sets a key, a key alone removes it.
    function refused(msg, edits...)
        md = copy(base)
        for e in edits
            e isa Pair ? (md[e.first] = e.second) : delete!(md, e)
        end
        err = try
            AnviLLM.dory2_params(md)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError || return nothing
        @test occursin(msg, err.msg)
        @test occursin(AnviLLM.DORY2_REVISION, err.msg)
        return nothing
    end
    @test AnviLLM.dory2_params(base) isa AnviLLM.Dory2Params
    refused("dory2.loop_foo", "dory2.loop_foo" => UInt32(1))
    refused("dory2.layer_pattern", "dory2.layer_pattern")
    refused("dory2.loop_adapter_rank", "dory2.loop_adapter_rank")
    refused("per_loop or last_loop", "dory2.recurrent_kv_cache_mode" => "every_loop")
    refused("layer_pattern", "dory2.layer_pattern" => "M*M-*-X")
    refused("has 6 characters; the layer counts give 7", "dory2.layer_pattern" => "M*M-*-")
    refused("= 7, dory2.block_count = 8", "dory2.block_count" => UInt32(8))
    refused("ssm.group_count", "dory2.ssm.time_step_rank" => UInt32(5))
    refused("must be even", "dory2.loop_conditioning.hidden_size" => UInt32(15))
    refused("exceeds dory2.embedding_length", "dory2.loop_conditioning.hidden_size" => UInt32(512))
    refused("exceeds dory2.embedding_length", "dory2.loop_adapter_rank" => UInt32(257))
    refused("dory2.num_loops must not be zero", "dory2.num_loops" => UInt32(0))
    refused("virtual layers", "dory2.num_loops" => UInt32(200))
    refused("is not a multiple of head_count_kv", "dory2.attention.head_count_kv" => UInt32(3))
    refused("must be equal", "dory2.attention.value_length" => UInt32(32))
    refused("householder_count", "dory2.ssm.householder_count" => UInt32(17))
    refused("not a boolean", "dory2.loop_input_mixing" => "true")
    refused("is not a string", "dory2.layer_pattern" => UInt32(1))
    refused("one value for all layers", "dory2.attention.head_count" => UInt32[4, 4])
    refused("not \"dory2\"", "general.architecture" => "qwen35")
    refused("overflow", "dory2.ssm.inner_size" => UInt32(0x7fff_fff0), "dory2.ssm.time_step_rank" => UInt32(4))
    # Products of 32-bit values that wrap in 64-bit signed arithmetic still overflow 32 bits.
    refused(
        "ssm.householder_count = 1, ssm.inner_size = 3221225472, ssm.group_count = 1073741824, ssm.state_size = 4294967295",
        "dory2.ssm.group_count" => UInt32(2^30), "dory2.ssm.time_step_rank" => UInt32(3 * 2^30), "dory2.ssm.inner_size" => UInt32(3 * 2^30),
        "dory2.ssm.state_size" => UInt32(2^32 - 1), "dory2.ssm.householder_count" => UInt32(1), "dory2.ssm.conv_kernel" => UInt32(2),
    )
    @test_throws "dory2.loop_foo" AnviLLM.dory2_params(merge(base, Dict("dory2.loop_foo" => UInt32(1))))
    @test_throws "per_loop or last_loop" AnviLLM.dory2_params(merge(base, Dict("dory2.recurrent_kv_cache_mode" => "every_loop")))
    @test_throws "has 6 characters" AnviLLM.dory2_synthetic_gguf(pattern = "M*M-*-")
    @test_throws "does not hold rows" AnviLLM.dory2_synthetic_gguf(ncond = 16)
end

@testitem "the synthetic dory2 file has the tensors and shapes of the pinned layout" begin
    using AnviLLM, GGUFForge

    f = AnviLLM.dory2_synthetic_gguf()
    # The dimensions in GGUF order (the first fastest); `tensor_meta` reports them reversed.
    meta(name) = (dims = f.tensor_infos[f.index[name]].dims, dtype = GGUFForge.tensor_meta(f, name).dtype)
    names = Set(info.name for info in f.tensor_infos)
    # Block 0 is an input delta net layer, block 2 a recurrent one; block 4 recurrent attention, block 3 a recurrent MLP.
    for t in ("loop_cond_up", "loop_cond_down", "loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix", "state_update")
        @test "$t.weight" in names && "$t.bias" in names
    end
    @test meta("loop_cond_up.weight").dims == [64, 32] && meta("loop_cond_down.weight").dims == [32, 32]
    @test meta("loop_entry_gamma.weight").dims == [32, 256] && meta("loop_entry_gamma.bias").dims == [256]
    @test "loop_entry_norm.weight" in names && "state_alpha.weight" in names && "output_norm.weight" in names
    @test !any(startswith("blk.0.loop"), names) && !any(startswith("blk.1.loop"), names)
    for L in 2:6, t in ("loop_gamma", "loop_beta", "loop_gate")
        @test meta("blk.$L.$t.weight").dims == [32, 256] && meta("blk.$L.$t.bias").dims == [256]
    end
    @test meta("blk.4.loop_adapter_gate.weight").dims == [32, 32] && meta("blk.4.loop_adapter_gate.bias").dims == [32]
    @test meta("blk.4.loop_adapter_down.weight").dims == [256, 32] && meta("blk.4.loop_adapter_up.weight").dims == [32, 256]
    @test meta("blk.2.ssm_conv1d.weight").dims == [4, 896] && meta("blk.2.ssm_conv1d.weight").dtype === :Float32
    @test "blk.2.ssm_a" in names && !("blk.2.ssm_a.weight" in names) && meta("blk.2.ssm_a").dims == [4]
    @test meta("blk.2.attn_q.weight").dims == [256, 128] && meta("blk.2.attn_k.weight").dims == [256, 384]
    @test meta("blk.2.attn_v.weight").dims == [256, 384] && meta("blk.2.attn_gate.weight").dims == [256, 128]
    @test meta("blk.2.ssm_alpha.weight").dims == [256, 4] && meta("blk.2.ssm_beta.weight").dims == [256, 12]
    @test meta("blk.2.ssm_out.weight").dims == [128, 256] && meta("blk.2.ssm_norm.weight").dims == [128] && meta("blk.2.ssm_dt.bias").dims == [4]
    @test meta("blk.1.attn_q.weight").dims == [256, 256] && meta("blk.1.attn_k.weight").dims == [256, 128] && meta("blk.1.attn_output.weight").dims == [256, 256]
    @test meta("blk.3.ffn_up.weight").dims == [256, 512] && meta("blk.3.ffn_down.weight").dims == [512, 256]
    @test meta("token_embd.weight").dims == [256, 512] && meta("output.weight").dims == [256, 512]
    # Every weight's rows hold whole blocks of its format, and the conditioning weights are in `cond_format`.
    for info in f.tensor_infos
        m = meta(info.name)
        fmt = AnviLLM.quant_format(m.dtype)
        fmt isa AnviLLM.F32Format || @test iszero(first(m.dims) % AnviLLM.block_elems(fmt))
        occursin(r"loop_(cond|entry_[gb]|exit|input|gamma|beta|gate|adapter_gate)", info.name) && endswith(info.name, ".weight") && @test m.dtype === :Q8_0
    end
    g = AnviLLM.dory2_synthetic_gguf(cond_format = :Q4_0)
    @test GGUFForge.tensor_meta(g, "loop_cond_up.weight").dtype === :Q4_0
    @test GGUFForge.tensor_meta(g, "blk.3.loop_gamma.weight").dtype === :Q4_0
    h = AnviLLM.dory2_synthetic_gguf(cond_format = :Q4_K, ncond = 256)
    @test GGUFForge.tensor_meta(h, "loop_cond_down.weight").dtype === :Q4_K
    @test AnviLLM.dory2_params(h.metadata).ncond == 256
end

@testitem "the synthetic dory2 seed fixes random weights, and ssm_a is negative" begin
    using AnviLLM, GGUFForge

    bytes(f, name) = collect(GGUFForge.raw_tensor_bytes(f, name))
    zeros_f = AnviLLM.dory2_synthetic_gguf()
    a = AnviLLM.dory2_synthetic_gguf(seed = 3)
    b = AnviLLM.dory2_synthetic_gguf(seed = 3)
    c = AnviLLM.dory2_synthetic_gguf(seed = 4)
    for name in ("blk.2.attn_q.weight", "blk.2.ssm_a", "loop_cond_up.weight", "blk.4.attn_output.weight")
        @test bytes(a, name) == bytes(b, name)
        @test bytes(a, name) != bytes(c, name)
        @test bytes(a, name) != bytes(zeros_f, name)
    end
    for L in (0, 2, 6)
        decay = reinterpret(Float32, bytes(a, "blk.$L.ssm_a"))
        @test all(<(0), decay)
    end
    # A written file reads back with the same parameters and the same weights.
    path = AnviLLM.dory2_synthetic(seed = 3)
    r = read_gguf(path)
    same(x, y) = all(f -> getfield(x, f) == getfield(y, f), fieldnames(AnviLLM.Dory2Params))
    @test same(AnviLLM.dory2_params(r.metadata), AnviLLM.dory2_params(a.metadata))
    @test bytes(r, "blk.2.attn_q.weight") == bytes(a, "blk.2.attn_q.weight")
    small = AnviLLM.dory2_synthetic_gguf(ninput = 1, nrec = 2, nout = 1, pattern = "M*-M", loops = 3, kv_mode = "last_loop")
    @test AnviLLM.dory2_params(small.metadata).physical == [0, 1, 2, 1, 2, 1, 2, 3]
end

# One token of the grouped `householder_mix!` in the running bounds of test/path_bound.jl: each value a `V`, its Float64
# counterpart and a bound on the device's distance from it, operation by operation as the kernels compute it, from a
# start the device holds exactly (its own Float32 convolution and recurrent state).
@testmodule GDPBound begin
    export gdp_step_v, zs, es, within
    using AnviLLM
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))

    zs(x) = map(v -> v.z, x)
    es(x) = map(v -> v.e, x)
    # A product `W a` by `cols_project!`: each term rounds at most four times more than a dot product's (the
    # `cols_project!` items' γ(K + 4)), plus the bounds the inputs carry.
    function product_v(W, a)
        az, ae = zs(a), es(a)
        aW = abs.(W)
        return V.(W * az, aW * ae .+ γ(size(W, 2) + 4) .* (aW * (abs.(az) .+ ae)))
    end
    # `x / sqrt(sum(x²) + eps)` (`hdn_l2norm!`).
    l2_v(xs, eps) = (s = val(1) / sqrt(dot_v(xs, xs) + val(eps)); [x * s for x in xs])

    # `conv` (`ch × (kw - 1)`) and `S` (per head `dk × dv`) are the layer's state before the token, `w` the weights of
    # `hdn_weights` and `x` the token's input. Returns the output, the state after the token and the projections that
    # become the convolution state's newest column.
    function gdp_step_v(conv, S, w, x, eps_l2, eps_norm)
        (; heads, kheads, dk, dv, r, kw, ch, norm_group) = w.dims
        isinteger(sqrt(dk)) || throw(ArgumentError("dk = $dk: the bounds take sqrt(dk) to be exact"))
        f64(m) = Float64.(m)
        xv = val.(Float64.(x))
        qkv = vcat(product_v(f64(w.wq), xv), product_v(f64(w.wk), xv), product_v(f64(w.wv), xv))
        pg, pa, pb = product_v(f64(w.wgate), xv), product_v(f64(w.walpha), xv), product_v(f64(w.wbeta), xv)
        cw = f64(w.conv)
        # `conv_chunk_kernel!`: kw multiply-adds from zero, then SiLU.
        mixed = [silu_v(dot_v([val.(conv[c, :]); qkv[c]], val.(cw[:, c]))) for c in 1:ch]
        q = [l2_v(mixed[(g - 1) * dk .+ (1:dk)], eps_l2) for g in 1:kheads]
        k = [l2_v(mixed[kheads * dk + (u * kheads + g - 1) * dk .+ (1:dk)], eps_l2) for u in 0:(r - 1), g in 1:kheads]
        vbase(u, h) = kheads * dk * (1 + r) + (u * heads + h - 1) * dv
        # `hdn_gates_kernel!`.
        beta = [sigmoid_v(pb[u * heads + h]) for u in 0:(r - 1), h in 1:heads]
        # The exponent is clamped to [decay_min, 0] when decay_min < 0: 1-Lipschitz and exact.
        clamp_v(e) = w.decay_min < 0 ? map_lip(z -> clamp(z, Float64(w.decay_min), 0.0), e, 1, 0) : e
        decay = [exp(clamp_v(softplus_v(pa[h] + val(w.dt_bias[h])) * val(w.a[h]))) for h in 1:heads]
        # `hdn_chunk_kernel!`, column by column: the decay, `r` updates `s += k (β (v - sᵀk))`, then `sᵀq / sqrt(dk)` times
        # `silu` of the gate. `muladd` is taken as two roundings (a fused one rounds once).
        o = Vector{V}(undef, heads * dv)
        Snew = [Matrix{V}(undef, dk, dv) for _ in 1:heads]
        for h in 1:heads, j in 1:dv
            g = (h - 1) ÷ (heads ÷ kheads) + 1
            s = [val(S[h][i, j]) * decay[h] for i in 1:dk]
            for u in 0:(r - 1)
                d = (mixed[vbase(u, h) + j] - dot_v(s, k[u + 1, g])) * beta[u + 1, h]
                s = [k[u + 1, g][i] * d + s[i] for i in 1:dk]
            end
            Snew[h][:, j] = s
            o[(h - 1) * dv + j] = dot_v(s, q[g]) / val(sqrt(dk)) * silu_v(pg[(h - 1) * dv + j])
        end
        # `rmsnorm!` over groups of `norm_group`, then the weight, then `wo`.
        a = Vector{V}(undef, heads * dv)
        for grp in 0:(heads * dv ÷ norm_group - 1)
            idx = grp * norm_group .+ (1:norm_group)
            scale = val(1) / sqrt(dot_v(o[idx], o[idx]) / val(norm_group) + val(eps_norm))
            a[idx] = [o[i] * scale * val(w.norm[i]) for i in idx]
        end
        return product_v(f64(w.wo), a), Snew, qkv
    end
end

@testitem "a Dory2 GDP step equals a Float64 transcription of build_gdp, for T = 1, 5 and 64" setup = [Dev, HDNRef, GDPBound] begin
    using AnviLLM, Random

    # (a) One token at a time (T = 1), each step checked from the layer's own state: the bounds of `gdp_step_v`, derived
    #     operation by operation (test/path_bound.jl) from the step's actual values, so every stage's condition comes from
    #     the values at that stage. The step's Float64 values must also equal `hdn_reference!` restarted from that state.
    # (b) T = 5 and 64 in one chunk, against the Float64 run from the start: the chunk's error is required to be at most
    #     twice the one-position path's error (a) over the same tokens, plus 4γ(N) maximum(abs, want), N the longest
    #     product + 4. This is a measured margin, not a derived bound: the two paths differ only in the projections'
    #     schedules and the trail.
    # (c) The convolution state of the chunk holds projections, each within γ(n + 4) Σ |w x| (the products' rule above):
    #     |error| <= γ(n + 4) A, A the largest Σ |w x| of the q, k, v projections.
    u = 2.0^-24
    γn(k) = k * u / (1 - k * u)
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    # The third case clamps the decay exponent (decay_min < 0).
    cases = (
        (heads = 4, kheads = 2, dk = 64, dv = 32, r = 3, nembd = 64), (heads = 96, kheads = 8, dk = 64, dv = 32, r = 3, nembd = 256),
        (heads = 4, kheads = 2, dk = 64, dv = 32, r = 3, nembd = 64, decay_min = -0.05f0),
    )
    for dims in cases
        rng = Xoshiro(23)
        # dory2's norm group: the value heads of one key head.
        norm_group = dims.heads ÷ dims.kheads * dims.dv
        w = hdn_weights(rng; dims..., norm_group)
        d = hdn_layer(w, DevArray)
        (; heads, kheads, dk, dv, r, ch, kw, nembd) = w.dims
        @test ch == 3 * heads * dv + 4 * kheads * dk
        Tmax = 64
        X = randn(rng, Float32, nembd, Tmax)
        layer_state(st) = (Float64.(reshape(Array(st.conv), ch, kw - 1)), [Float64.(permutedims(M)) for M in eachslice(reshape(Array(st.s), dv, dk, heads); dims = 3)])

        # (a), which is also the one-position path of (b).
        st = AnviLLM.state_for(d, 0, nothing, DevArray)
        ref = RefState(zeros(ch, kw - 1), [zeros(dk, dk) for _ in 1:heads])
        want = zeros(nembd, Tmax)
        want_s = Dict{Int, Array{Float64, 3}}()
        pos_out = zeros(Tmax)
        pos_s = Dict{Int, Float64}()
        worst = (out = 0.0, state = 0.0, conv = 0.0)
        tie = 0.0
        for t in 1:Tmax
            conv0, S0 = layer_state(st)
            yv, Sv, pv = gdp_step_v(conv0, S0, w, X[:, t], 1.0e-6, 1.0e-6)
            restart = RefState(copy(conv0), [hcat(M, zeros(dk, dk - dv)) for M in S0])
            yr = hdn_reference!(restart, w, X[:, t], 1.0e-6, 1.0e-6)
            tie = max(tie, maximum(abs, yr .- zs(yv)) / maximum(abs, yr), maximum(maximum(abs, restart.s[h][:, 1:dv] .- zs(Sv[h])) for h in 1:heads) / maximum(maximum(abs, M) for M in restart.s))
            y = DevArray(zeros(Float32, nembd))
            AnviLLM.householder_mix!(y, d, st, DevArray(X[:, t]), 1)
            conv1, S1 = layer_state(st)
            ro, oko = within(Array(y), yv)
            rs, oks = within(reduce(vcat, vec.(S1)), reduce(vcat, vec.(Sv)))
            rc, okc = within(conv1[:, kw - 1], pv)
            @test oko && oks && okc && conv1[:, 1:(kw - 2)] == conv0[:, 2:(kw - 1)]
            worst = (out = max(worst.out, ro), state = max(worst.state, rs), conv = max(worst.conv, rc))
            # The Float64 run from the start, and the one-position path's error against it.
            want[:, t] = hdn_reference!(ref, w, X[:, t], 1.0e-6, 1.0e-6)
            pos_out[t] = maximum(abs, Array(y) .- want[:, t])
            if t in (5, Tmax)
                ws = cat((permutedims(M[:, 1:dv]) for M in ref.s)...; dims = 3)
                want_s[t] = ws
                pos_s[t] = maximum(abs, reshape(Array(st.s), dv, dk, heads) .- ws)
            end
        end
        @test tie ≤ 1.0e-9
        verbose && println("GDP heads = $heads, one-position steps: largest error / bound: output $(worst.out), state $(worst.state), conv $(worst.conv)")

        # (b) and (c).
        N = max(nembd, dk, heads * dv) + 4
        A = maximum(abs.(Float64.(vcat(w.wq, w.wk, w.wv))) * abs.(Float64.(X)))
        for T in (5, Tmax)
            sc = AnviLLM.state_for(d, 0, nothing, DevArray)
            y = DevArray(zeros(Float32, nembd * T))
            AnviLLM.householder_mix!(y, d, sc, DevArray(vec(X[:, 1:T])), T)
            got = reshape(Array(y), nembd, T)
            wt = want[:, 1:T]
            ws = want_s[T]
            err_out = maximum(abs, got .- wt)
            err_s = maximum(abs, reshape(Array(sc.s), dv, dk, heads) .- ws)
            @test err_out ≤ 2 * maximum(pos_out[1:T]) + 4 * γn(N) * maximum(abs, wt)
            @test err_s ≤ 2 * pos_s[T] + 4 * γn(N) * maximum(abs, ws)
            wc = Float64.(hcat((Float64.(vcat(w.wq, w.wk, w.wv)) * Float64.(X[:, (T - kw + 2):T]))))
            gc = reshape(Array(sc.conv), ch, kw - 1)
            @test maximum(abs, gc .- wc) ≤ γn(nembd + 4) * A
            verbose && println(
                "GDP heads = $heads, T = $T: chunk / one-position error: output $(err_out / maximum(pos_out[1:T])), state $(err_s / pos_s[T])"
            )
        end
    end
end

@testitem "dory2_conv_order moves the real shape's [v|k|q] channels to [q|k|v]" begin
    using AnviLLM, GGUFForge

    # The synthetic file's shape has vd = kd = 128; the real file's (vd = 3072, kd = 512) tells the parts apart.
    p = AnviLLM.dory2_params(read_gguf(AnviLLM.dory2_synthetic()).metadata)
    @test sort(AnviLLM.dory2_conv_order(p)) == 1:AnviLLM.hdn_channels(p.hdn)
    real = AnviLLM.HDNSpec(; heads = 96, kheads = 8, dk = 64, dv = 32, r = 3, eps_norm = 1.0f-5, norm_group = 384)
    pr = AnviLLM.Dory2Params((f === :hdn ? real : getfield(p, f) for f in fieldnames(AnviLLM.Dory2Params))...)
    order = AnviLLM.dory2_conv_order(pr)
    @test AnviLLM.hdn_channels(real) == length(order) == 11264
    # The file: v 1:9216 (3 × 3072), k 9217:10752 (3 × 512), q 10753:11264 (512). The layer: q, k, v.
    @test order[1:512] == 10753:11264
    @test order[513:2048] == 9217:10752
    @test order[2049:11264] == 1:9216
end

@testitem "HDNSpec refuses key heads that do not divide the value heads and a norm group that does not divide the values; HouseholderDeltaNet sizes wq by the key heads" begin
    using AnviLLM

    @test_throws "kheads = 3 must divide heads = 4" AnviLLM.HDNSpec(; heads = 4, kheads = 3, dk = 64, dv = 32, eps_norm = 1.0f-5)
    @test_throws "kheads = 0 must divide heads = 4" AnviLLM.HDNSpec(; heads = 4, kheads = 0, dk = 64, dv = 32, eps_norm = 1.0f-5)
    @test_throws "norm_group = 48 must divide heads * dv = 128" AnviLLM.HDNSpec(; heads = 4, dk = 64, dv = 32, eps_norm = 1.0f-5, norm_group = 48)
    @test AnviLLM.HDNSpec(; heads = 4, kheads = 2, dk = 64, dv = 32, eps_norm = 1.0f-5, norm_group = 64).norm_group == 64
    # The layer checks the projections' rows against the key heads: wq has kheads * dk rows.
    fmt = AnviLLM.quant_format(:Float32)
    q(K, M) = AnviLLM.QWeight(zeros(Float32, K * M), fmt, K, M)
    S = AnviLLM.HDNSpec(; heads = 4, kheads = 2, dk = 64, dv = 32, r = 3, eps_norm = 1.0f-5, norm_group = 64)
    v(len) = zeros(Float32, len)
    layer(wq) = AnviLLM.HouseholderDeltaNet(S, wq, q(16, 3 * 128), q(16, 3 * 128), q(16, 128), q(16, 4), q(16, 12), v(4 * AnviLLM.hdn_channels(S)), v(4), v(4), v(128), q(128, 16))
    @test layer(q(16, 128)) isa AnviLLM.HouseholderDeltaNet
    @test_throws "wq gives 256 rows; the spec needs 128" layer(q(16, 256))
end

@testitem "hdn_l2norm! and rmsnorm! refuse a workgroup over the backend's workgroup memory" begin
    using AnviLLM, KernelAbstractions

    # A backend whose workgroups hold 383 bytes: one group of 64 values takes a 64-lane workgroup, 4 * (64 + 32) bytes.
    struct SmallLocal <: KernelAbstractions.Backend end
    AnviLLM.workgroup_memory_bytes(::SmallLocal) = 383
    struct SmallVec <: DenseVector{Float32} end
    Base.size(::SmallVec) = (64,)
    KernelAbstractions.get_backend(::SmallVec) = SmallLocal()
    @test_throws "hdn_l2norm_kernel! needs 384 bytes of workgroup memory" AnviLLM.hdn_l2norm!(SmallVec(), SmallVec(), 1.0f-6, 64)
    @test_throws "rmsnorm_kernel! needs 384 bytes of workgroup memory" AnviLLM.rmsnorm!(SmallVec(), SmallVec(), nothing, 1.0f-6, 64)
end
