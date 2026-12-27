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

@testitem "projected_attention! equals indexed_attention! below the indexer's top, bit for bit" setup = [Dev, TIRef] begin
    using AnviLLM, Random
    A = AnviLLM

    # Below the indexer's top both run the same kernels in the same order on the same inputs: their outputs and caches
    # agree bit for bit. 300 positions take several launches of `attention!` and several chunks of the cache.
    n, top, eps = 64, 2048, 1.0f-5
    for (cells, T) in ((100, 1), (100, 7), (300, 300))
        rng = Xoshiro(cells + T)
        w = ti_weights(rng; n)
        ia = ti_layer(w, DevArray; top, eps)
        p0 = cells - T
        K, V, IK = randn(rng, HD, cells), randn(rng, HD, cells), randn(rng, DIM, cells)
        foreach(M -> M[:, (p0 + 1):end] .= 0, (K, V, IK))
        x = DevArray(randn(rng, Float32, n * T))
        pos = DevArray(Int32.(p0:(cells - 1)))
        si, sp = ti_state(DevArray, K, V, IK), ti_state(DevArray, K, V, IK)
        yi, yp = DevArray(zeros(Float32, n * T)), DevArray(zeros(Float32, n * T))
        A.indexed_attention!(yi, ia, si, x, pos, p0, T; work = A.indexed_work(ia, si, yi; tokens = T))
        work = map(len -> DevArray(zeros(Float32, len)), A.projected_buffers(A.spec(ia), cells; tokens = T))
        A.projected_attention!(yp, ia.attn, sp.kv, x, pos, p0, T; work)
        @test Array(yp) == Array(yi)
        @test Array(sp.kv.k) == Array(si.kv.k) && Array(sp.kv.v) == Array(si.kv.v)
    end

    # An attention with a window is refused before anything runs.
    rng = Xoshiro(1)
    w = ti_weights(rng; n)
    ia = ti_layer(w, DevArray; top, eps)
    win = A.AttentionSpec(HD, NHQ, 1, 4, false, 1.0f0; rot = 0, vnorm = false, scale = 1.0f0 / sqrt(Float32(HD)))
    a = A.Attention{win}(ia.attn.proj, ia.attn.wo, nothing, nothing, nothing)
    s = ti_state(DevArray, zeros(HD, 8), zeros(HD, 8), zeros(DIM, 8))
    y = DevArray(zeros(Float32, n))
    work = map(len -> DevArray(zeros(Float32, len)), A.projected_buffers(A.spec(a), 8))
    @test_throws "projected attention reads every earlier position" A.projected_attention!(y, a, s.kv, DevArray(zeros(Float32, n)), DevArray(Int32[0]), 0, 1; work)
end

# Dense attention and products in the running bounds of test/path_bound.jl: each value a `V`, its Float64 counterpart
# and a bound on the device's distance from it.
@testmodule PlainBound begin
    export product_v, attend_head_v, zs, es, within, V, val, map_lip
    using AnviLLM
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))

    # `attention_head_kernel!` for one query head `q` over the key and value columns of `K` and `Vs` (all `V`s): each
    # score a dot product; the computed largest score `m` within the largest score bound `E` of the exact largest `c`;
    # each weight `exp(score - m)`, the subtraction's error at most `e + E` before its rounding (2u taken) and `exp`
    # within 3 ulp; the weights' sum and the values' weighted sums in any order; then the quotient.
    function attend_head_v(K, Vs, q)
        s = [dot_v(k, q) for k in eachcol(K)]
        c, E = maximum(x -> x.z, s), maximum(x -> x.e, s)
        w = map(s) do x
            e = x.e + E
            return exp(V(x.z - c, e + 2U * (abs(x.z - c) + e)))
        end
        Z = sum_v(w)
        return [dot_v(collect(v), w) / Z for v in eachrow(Vs)]
    end
end

@testitem "rotation-free GQA attention of 4 heads over 2 KV heads equals a Float64 transcription for T = 1 and 8" setup = [Dev, PlainBound] begin
    using AnviLLM, Random
    A = AnviLLM

    # The bound is derived operation by operation (`PlainBound`): the projections γ(n + 4) Σ |w x|; the query's scale,
    # a Float32 within |Float32(1/√hd) - 1/√hd| of 1/√hd, and one rounding of the product; the keys and values stored
    # as computed (a Float32 cache); the attention of `attention_head_kernel!`, which every backend but Metal runs for
    # at most `ATTN_CHUNK` positions; then `wo`. Query head h reads key/value head h ÷ (nh ÷ nkv), as llama.cpp's
    # `build_attn` broadcasts them: heads 0 and 1 read key/value head 0, heads 2 and 3 key/value head 1. The paths are
    # `projected_attention!` and the `NCBlock` mixer's decode step (T = 1) and chunk (T = 8). For at most `SHORT_MAX`
    # positions the chunk mixer launches the kernels of `projected_attention!` with the same arguments (its projections,
    # `attention!` in groups of `COLS_MAX` with the same positions, `wo`), so the two paths agree bit for bit.
    n, hd, nh, nkv, p0 = 64, 128, 4, 2, 20
    nctx = p0 + 8
    @test nctx <= A.ATTN_CHUNK
    sp = A.AttentionSpec(hd, nh, nkv, 0, false, 1.0f0; rot = 0, vnorm = false, scale = 1.0f0 / sqrt(Float32(hd)))
    qw(m) = A.QWeight(DevArray(vec(permutedims(m))), A.F32Format(), size(m, 2), size(m, 1))
    f64(m) = Float64.(m)
    alloc(lens) = map(len -> DevArray(zeros(Float32, len)), lens)
    scale = V(1 / sqrt(hd), abs(Float64(sp.scale) - 1 / sqrt(hd)))
    for T in (1, 8)
        rng = Xoshiro(10T)
        mat(rows, cols) = randn(rng, Float32, rows, cols) ./ sqrt(Float32(cols))
        wq, wk, wv, wo = mat(nh * hd, n), mat(nkv * hd, n), mat(nkv * hd, n), mat(n, nh * hd)
        a = A.Attention{sp}((qw(wq), qw(wk), qw(wv)), qw(wo), nothing, nothing, nothing)
        # The earlier positions' keys and values (exact), the call's own positions empty.
        K0, V0 = randn(rng, Float32, nkv * hd, nctx), randn(rng, Float32, nkv * hd, nctx)
        K0[:, (p0 + 1):end] .= 0
        V0[:, (p0 + 1):end] .= 0
        X = randn(rng, Float32, n, T)
        outs = Dict{Symbol, Any}()
        for path in (:projected, :block)
            c = A.KVCache(DevArray(vec(K0)), DevArray(vec(V0)), nctx)
            x = DevArray(vec(X))
            pos = DevArray(Int32.(p0:(p0 + T - 1)))
            y = DevArray(zeros(Float32, n * T))
            work = alloc(A.nc_buffers(a, c, T))
            if path === :projected
                A.projected_attention!(y, a, c, x, pos, p0, T; work)
            elseif T == 1
                A.nc_mixer!(y, a, c, x, (; buf = work, pos), nothing, p0)
            else
                pre = (; pos, buf = alloc(A.nc_chunk_buffers(a, T, nctx)))
                A.nc_chunk_mixer!(y, a, c, x, (; pre, buf = work), nothing, p0, T)
            end

            Kv, Vv = val.(f64(K0[:, 1:(p0 + T)])), val.(f64(V0[:, 1:(p0 + T)]))
            xs = [val.(f64(X[:, t])) for t in 1:T]
            for t in 1:T
                Kv[:, p0 + t] = product_v(f64(wk), xs[t])
                Vv[:, p0 + t] = product_v(f64(wv), xs[t])
            end
            Kd, Vd = reshape(Array(c.k), nkv * hd, nctx), reshape(Array(c.v), nkv * hd, nctx)
            @test Kd[:, 1:p0] == K0[:, 1:p0] && Vd[:, 1:p0] == V0[:, 1:p0]
            @test within(Kd[:, (p0 + 1):(p0 + T)], Kv[:, (p0 + 1):(p0 + T)])[2]
            @test within(Vd[:, (p0 + 1):(p0 + T)], Vv[:, (p0 + 1):(p0 + T)])[2]
            got = reshape(Array(y), n, T)
            for t in 1:T
                q = [v * scale for v in product_v(f64(wq), xs[t])]
                att = Vector{V}(undef, nh * hd)
                for h in 0:(nh - 1)
                    kv = (h ÷ (nh ÷ nkv)) * hd .+ (1:hd)
                    att[h * hd .+ (1:hd)] = attend_head_v(Kv[kv, 1:(p0 + t)], Vv[kv, 1:(p0 + t)], q[h * hd .+ (1:hd)])
                end
                r, ok = within(got[:, t], product_v(f64(wo), att))
                get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" && println("GQA T = $T $path token $t: error / bound $r")
                @test ok
            end
            outs[path] = (Array(y), Kd, Vd)
        end
        @test outs[:block] == outs[:projected]
    end
end

@testitem "a ReluSqFFN with relu_sq equals a Float64 relu(x)² FFN, and differs from relusq_clamp where |x| is large" setup = [Dev, PlainBound] begin
    using AnviLLM, Random
    A = AnviLLM

    # The bound, operation by operation (`PlainBound`): `up h` within γ(n + 4) Σ |w h|; `max(·, 0)` is exact and
    # 1-Lipschitz; the square adds its own rounding to the carried bound (2 |a| δ + δ²); `down` adds γ(F + 4) Σ |w a|
    # over the computed activations and carries Σ |w| (their bound).
    n, F = 64, 256
    rng = Xoshiro(61)
    up = 40.0f0 .* randn(rng, Float32, F, n) ./ sqrt(Float32(n))
    down = randn(rng, Float32, n, F) ./ sqrt(Float32(F))
    h = randn(rng, Float32, n)
    qw(m) = A.QWeight(DevArray(vec(permutedims(m))), A.F32Format(), size(m, 2), size(m, 1))
    ids0 = DevArray(Int32[0])
    function run(f)
        out = DevArray(zeros(Float32, n))
        A.relusq_ffn!(out, f, DevArray(h), DevArray(zeros(Float32, F)), (y, w, x) -> A.matvec!(y, w, x, ids0))
        return Array(out)
    end
    got = run(A.ReluSqFFN(qw(up), qw(down), A.relu_sq))
    clamped = run(A.ReluSqFFN(qw(up), qw(down)))

    a = product_v(Float64.(up), val.(Float64.(h)))
    # Some activations are past the clamp's 16.
    @test count(v -> v.z > 16, a) >= 8
    act = [(r = map_lip(z -> max(z, 0.0), v, 1, 0); r * r) for v in a]
    want = product_v(Float64.(down), act)
    r, ok = within(got, want)
    @test ok
    # The clamped activation's output lies outside the same bound: the item tells the two activations apart.
    rc = maximum(abs.(clamped .- zs(want)) ./ es(want))
    get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" && println("relu_sq: error / bound $r; relusq_clamp: $rc")
    @test rc > 1
    @test A.ReluSqFFN(qw(up), qw(down)).act === A.relusq_clamp
end

# llama.cpp's `build_condition` and the heads that read the condition (src/models/dory2.cpp) in the running bounds of
# test/path_bound.jl: each value a `V`, its Float64 counterpart from the exactly dequantized weights and a bound on the
# distance of the value `loop_constants` computes from it, operation by operation in its order.
@testmodule Dory2Ref begin
    export loop_constants_v, embedding_v, product_depth, within, V
    using AnviLLM, LinearAlgebra, Random
    include(joinpath(pkgdir(AnviLLM), "test", "path_bound.jl"))
    include(joinpath(pkgdir(AnviLLM), "test", "product_bound.jl"))
    include(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "dory2_f64_math.jl"))

    # The most roundings one term of `matvec!`'s product of `K` inputs passes through (`mv_id!` with `row_dot`'s chunk
    # arithmetic): its product with the raw value and the sum over its sub-group (`g`), the sub-group's scale and the sum
    # over the chunk's sub-groups (`nsg`), the chunk's scale (1), for `AffineMin` the minimum's subtraction (1), and the
    # sum of the row's `L` chunks in the lanes' order and reduction tree (`L - 1`).
    function product_depth(fmt, K)
        g = A.words_per_subgroup(fmt) * A.elems_per_word(fmt)
        L = A.chunks_per_block(fmt) * (K ÷ A.block_elems(fmt))
        return g + A.nsubgroups(fmt) + L + (A.value_rule(fmt) isa A.AffineMin)
    end

    # `name.weight` of `f` exactly dequantized (`weight_tables`), the magnitudes of its terms as `matvec!` sums them (for
    # `AffineMin` the scaled value and the minimum apart), and `name.bias`. The product's rounding bound is γ(K + 2) of
    # the terms' magnitudes, which holds while `product_depth` is at most K + 2.
    function linear_ref(f, name, to_device)
        w = A.QWeight(f, name * ".weight", to_device)
        tb = weight_tables(w)
        A.free_arrays!(w.data)
        A.settle_frees!(A.get_backend(w.data))
        product_depth(w.fmt, w.K) <= w.K + 2 || error("$name: a term of the product rounds $(product_depth(w.fmt, w.K)) times, more than K + 2 = $(w.K + 2)")
        mag = tb.rule isa A.AffineMin ? abs.(tb.D .* tb.SC .* tb.Q) .+ abs.(tb.DM .* tb.MN) : abs.(tb.W)
        return (; W = tb.W, mag, b = Float64.(A.float_tensor(f, name * ".bias")), K = w.K)
    end

    # `W x + b`, plus `offset` unless it is zero: the product within γ(K + 2) of its terms' magnitudes and the bound `x`
    # carries through them, then each addition rounded in Float32.
    function linear_v(l, x, offset = 0)
        z, e = zs(x), es(x)
        y = V.(l.W * z, l.mag * e .+ γ(l.K + 2) .* (l.mag * (abs.(z) .+ e)))
        y = [a + val(b) for (a, b) in zip(y, l.b)]
        return iszero(offset) ? y : [a + val(offset) for a in y]
    end

    # `condition_embedding` (bench/remeasure/dory2_f64_math.jl) in `V`s: `log` and `exp` are within 3 ulp (6 u) and
    # `cos` and `sin` 4 ulp (8 u), each 1-Lipschitz.
    Base.log(a::V) = map_v(log, a, 6)
    Base.cos(a::V) = map_lip(cos, a, 1, 8)
    Base.sin(a::V) = map_lip(sin, a, 1, 8)
    embedding_v(ncond, k, i, max_loops) = condition_embedding(ncond, k, i, max_loops, val)

    """
        loop_constants_v(f, p, loops_max, to_device, c) -> NamedTuple

    The fields of `c = loop_constants(f, p, loops_max, to_device)` as `V`s, with the same indexing, each stage from the
    values the device computed before it: the conditions from `dory2_embedding`'s values, the heads from `c.cond`.
    """
    function loop_constants_v(f, p, loops_max, to_device, c)
        lin(name) = linear_ref(f, name, to_device)
        up, down = lin("loop_cond_up"), lin("loop_cond_down")
        loops = [(k, i) for k in 1:loops_max for i in 1:k]
        embedding(k, i) = val.(A.dory2_embedding(p.ncond, k, i, p.max_loops))
        cond = Dict((k, i) => linear_v(down, silu_v.(linear_v(up, embedding(k, i)))) for (k, i) in loops)
        input = Dict((k, i) => val.(c.cond[k][i]) for (k, i) in loops)
        nest(g) = [[g(k, i) for i in 1:k] for k in 1:loops_max]
        # Every recurrent block at every loop; the output blocks at the last loop only.
        blocks(k, i) = i == k ? (p.ninput:(p.ninput + p.nrec + p.nout - 1)) : (p.ninput:(p.ninput + p.nrec - 1))
        function per_block(head, offset = 0)
            ls = Dict(q => lin("blk.$q.$head") for q in p.ninput:(p.ninput + p.nrec + p.nout - 1))
            return nest((k, i) -> Dict(q => linear_v(ls[q], input[(k, i)], offset) for q in blocks(k, i)))
        end
        per_loop(name, offset = (k, i) -> 0) = (l = lin(name); nest((k, i) -> linear_v(l, input[(k, i)], offset(k, i))))
        return (;
            cond = nest((k, i) -> cond[(k, i)]),
            scale = per_block("loop_gamma", 1), shift = per_block("loop_beta"), gate = per_block("loop_gate", 1),
            agate = iszero(p.adapter_rank) ? nothing : per_block("loop_adapter_gate"),
            entry_scale = per_loop("loop_entry_gamma", (k, i) -> 1), entry_shift = per_loop("loop_entry_beta"),
            mix = p.input_mixing ? per_loop("loop_input_mix") : nothing,
            exit_gate = per_loop("loop_exit_gate", (k, i) -> i == 1),
            alpha = softplus_v.(val.(A.float_tensor(f, "state_alpha.weight"))),
        )
    end
end

@testsnippet LoopCheck begin
    # `loop_constants`' fields against `loop_constants_v`'s, and the largest error / bound of each.
    function loop_check(c, want, loops_max)
        flat(x::AbstractVector{<:Union{Real, V}}) = [x]
        flat(x::AbstractDict) = [x[q] for q in sort!(collect(keys(x)))]
        flat(x::AbstractVector) = reduce(vcat, map(flat, x))
        ratios = Dict{Symbol, Float64}()
        for name in fieldnames(AnviLLM.LoopConstants)
            g, w = getfield(c, name), getfield(want, name)
            @test isnothing(g) == isnothing(w)
            isnothing(g) && continue
            @test length(g) == (name === :alpha ? length(w) : loops_max)
            name === :alpha || @test all(k -> length(g[k]) == k, 1:loops_max)
            name in (:scale, :shift, :gate, :agate) && @test all(k -> all(i -> keys(g[k][i]) == keys(w[k][i]), 1:k), 1:loops_max)
            gs, ws = flat(g), flat(w)
            @test map(length, gs) == map(length, ws)
            rs = [within(a, b) for (a, b) in zip(gs, ws)]
            @test all(last, rs)
            ratios[name] = maximum(first, rs)
        end
        get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" && println("loop constants, largest error / bound: ", ratios)
        return ratios
    end

    # The embedding `dory2_embedding` computes for every loop within `embedding_v`'s bound, and the largest error / bound.
    function embedding_check(p, loops_max)
        rs = [within(AnviLLM.dory2_embedding(p.ncond, k, i, p.max_loops), embedding_v(p.ncond, k, i, p.max_loops)) for k in 1:loops_max for i in 1:k]
        @test all(last, rs)
        return maximum(first, rs)
    end
end

@testitem "loop constants equal a Float64 transcription of build_condition, k = 1..4" setup = [Dev, Dory2Ref, LoopCheck] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    # Each vector within the bound `loop_constants_v` derives from its own inputs operation by operation: every product
    # within γ(K + 2) Σ |w| |x| (K + 2 at least the roundings a term of `matvec!` passes through, `product_depth`, and
    # |w| the magnitudes of the parts the kernel sums), every Float32 operation within its unit roundoff and the library
    # functions within the OpenCL limits. Stage by stage: the embedding from exact values, the conditions from the
    # embedding as computed, the heads from the conditions as computed.
    f = read_gguf(A.dory2_synthetic(seed = 3))
    p = A.dory2_params(f.metadata)
    c = A.loop_constants(f, p, 4, DevArray)
    @test c isa A.LoopConstants
    @test all(x -> eltype(x) == Float32, (c.cond[4][2], c.scale[3][1][2], c.exit_gate[2][2], c.alpha))
    # The recurrent blocks (2, 3, 4) at every loop, the output blocks (5, 6) at the last.
    @test sort!(collect(keys(c.scale[4][2]))) == [2, 3, 4]
    @test sort!(collect(keys(c.scale[4][4]))) == [2, 3, 4, 5, 6]
    @test length(c.cond[3][1]) == p.ncond && length(c.agate[2][1][3]) == p.adapter_rank && length(c.mix[2][2]) == p.n
    embedding_check(p, 4)
    loop_check(c, loop_constants_v(f, p, 4, DevArray, c), 4)
    # A smaller loops_max gives the same values for its loop counts.
    c2 = A.loop_constants(f, p, 2, DevArray)
    @test length(c2.cond) == 2 && c2.cond[2] == c.cond[2] && c2.scale[2] == c.scale[2] && c2.exit_gate == c.exit_gate[1:2]
    # With the loader's `to_device`s it keeps nothing of what it placed, and a deferred loader's weights are copied
    # before their products: the same values, run to run.
    t = A.Tracked(DevArray, Any[])
    @test A.loop_constants(f, p, 2, t).cond == c2.cond && isempty(t.held)
    l = A.WeightLoader(DevArray; deferred = true)
    @test A.loop_constants(f, p, 2, l).scale == c2.scale && isempty(l.allocated) && isempty(l.copies)
end

@testitem "loop constants from Q4_K, Q6_K and Q8_0 conditioning weights equal a Float64 transcription of build_condition" setup = [Dev, Dory2Ref, LoopCheck] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    # As the item above, stage by stage, with each format's own product depth; n = ncond = 256 so that the K-quants'
    # 256-value blocks hold every conditioning weight's rows. F32 and BF16, which the files keep unquantized, too.
    for fmt in (:Q4_K, :Q6_K, :Q8_0, :Float32, A.BF16_DTYPE)
        f = read_gguf(A.dory2_synthetic(; ncond = 256, cond_format = fmt, seed = 7))
        @test GGUFForge.tensor_meta(f, "loop_cond_up.weight").dtype === fmt
        @test GGUFForge.tensor_meta(f, "blk.5.loop_gate.weight").dtype === fmt
        p = A.dory2_params(f.metadata)
        @test p.ncond == 256 && p.n == 256
        c = A.loop_constants(f, p, 4, DevArray)
        embedding_check(p, 4)
        loop_check(c, loop_constants_v(f, p, 4, DevArray, c), 4)
    end
end

@testitem "loops_max above the file's max_loops is refused" setup = [Dev] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    f = read_gguf(A.dory2_synthetic())
    p = A.dory2_params(f.metadata)
    @test_throws "loops_max = 5 exceeds dory2.loop_conditioning.max_loops = 4" A.loop_constants(f, p, 5, DevArray)
    @test_throws "loops_max = 0 must be at least 1" A.loop_constants(f, p, 0, DevArray)
end

# The Float64 dory2 forward pass of bench/remeasure (llama.cpp's graph on the CPU).
@testmodule Dory2F64 begin
    using AnviLLM, GGUFForge
    include(joinpath(pkgdir(AnviLLM), "bench", "remeasure", "dory2_f64_math.jl"))
end

@testitem "the Float64 dory2 pass: per_loop does not depend on chunk; last_loop at chunk 1 equals per-token decoding of llama.cpp's graph" setup = [Dory2F64] begin
    using AnviLLM, GGUFForge, LinearAlgebra

    # 12 tokens: chunk = 8 runs them as 8 + 4 positions, chunk = 1 one at a time (llama.cpp's decoding). At k = 4 on
    # this file the pass takes about 20 ms per token at chunk = 1 and 4.4 ms at chunk = 8 (galen, 24 threads, warm).
    f = read_gguf(AnviLLM.dory2_synthetic(seed = 5))
    ids = mod.(7 .* (1:12) .+ 3, 512)
    run(k, kv_mode, chunk; T = Float64) = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode, chunk, T, verbose = false)
    rel(a, b) = norm(a .- b) / norm(b)
    for k in 1:4
        p1 = run(k, :per_loop, 1)
        @test size(p1) == (256, 12) && all(isfinite, p1) && maximum(abs, p1) > 0.1
        # Under per_loop every virtual layer keeps its own cache and state, so chunk = 8 computes the same values as
        # chunk = 1: the two differ only in the order the products sum their terms in Float64 (a matrix of 8 columns
        # against one column), each product within γ(K) ≈ K 2^-53 ≤ 6e-14 (K ≤ 512) of its terms' magnitudes Σ |w| |x|.
        # Those differences carry to later positions through the GDP state and the cached keys and grow through the
        # norms and the softmax, which this item does not bound: 1e-12 is an empirical bound. The measured difference
        # is at most 4.3e-15 for k = 1..4 (about 230 times below it), and a real difference in the graph is orders of
        # magnitude above it.
        @test isapprox(run(k, :per_loop, 8), p1; rtol = 1.0e-12)
        l1, l8 = run(k, :last_loop, 1), run(k, :last_loop, 8)
        if k == 1
            # One loop shares no cache, so last_loop is per_loop.
            @test l1 == p1
            @test l8 == run(k, :per_loop, 8)
        else
            # A chunk's later loops overwrite its positions' keys of the shared cache, so the result depends on the
            # chunk (chunk = 1 is llama.cpp's token-by-token decoding).
            @test rel(l8, l1) > 1.0e-6
            @test rel(l1, p1) > 1.0e-6
        end
    end
    @test eltype(run(2, :last_loop, 8; T = Float32)) == Float32

    # The head's top two and log-probabilities equal those of the logits `head_logits` computes from the hidden states.
    targets = circshift(ids, -1)
    best, lp = Dory2F64.reference_forward(f, ids; loops = 2, kv_mode = :last_loop, chunk = 8, targets)
    H = run(2, :last_loop, 8)
    for t in eachindex(ids)
        lg = Dory2F64.head_logits(f, H[:, t])
        order = sortperm(lg; rev = true)
        @test [b[1] for b in best[t]] == order[1:2] .- 1 && [b[2] for b in best[t]] ≈ lg[order[1:2]]
        @test lp[t] ≈ lg[targets[t] + 1] - (maximum(lg) + log(sum(exp.(lg .- maximum(lg)))))
    end
end

@testitem "the Float64 dory2 pass refuses bad arguments and shapes, names an override of the file's loops and KV mode, and taps each layer's output" setup = [Dory2F64] begin
    using AnviLLM, GGUFForge, OffsetArrays

    path = AnviLLM.dory2_synthetic(seed = 5)
    f = read_gguf(path)
    ids = [3, 10, 17, 24, 31]
    run(g, xs = ids; kw...) = Dory2F64.reference_hidden(g, xs; loops = 2, kv_mode = :per_loop, verbose = false, kw...)
    # The file with metadata `key` set to `value`.
    edited(key, value) = (g = read_gguf(path); g.metadata["dory2." * key] = value; g)

    @test_throws "kv_mode = :lastloop: expected :per_loop or :last_loop" run(f; kv_mode = :lastloop)
    @test_throws "loops = 0 must be at least 1" run(f; loops = 0)
    @test_throws "chunk = 0 must be at least 1" run(f; chunk = 0)
    @test_throws "offset arrays are not supported" run(f, OffsetArray(ids, 0:4))
    @test_throws "layer pattern character 'X' of layer 6 is not M, * or -" run(edited("layer_pattern", "M*M-*-X"))
    @test_throws "the layer pattern has 6 characters for 7 layers" run(edited("layer_pattern", "M*M-*-"))
    @test_throws "blk.0.ssm_conv1d.weight has 1792 channels; the projections give 896" run(edited("ssm.conv_kernel", UInt32(2)))
    @test_throws "attention.head_count_kv = 3 does not divide attention.head_count = 4" run(edited("attention.head_count_kv", UInt32(3)))
    @test_throws "ssm.group_count = 3 does not divide ssm.time_step_rank = 4" run(edited("ssm.group_count", UInt32(3)))
    @test_throws "ssm.time_step_rank = 4 does not divide ssm.inner_size = 130" run(edited("ssm.inner_size", UInt32(130)))
    @test_throws "taps: [0, 10] are not all virtual layers 0:9" run(f; taps = Dict{Int, Any}(0 => nothing, 10 => nothing))

    # The file asks for 4 loops and per_loop; a verbose run with others names them, and one that matches does not.
    says(; kw...) = mktemp() do file, io
        redirect_stdout(() -> Dory2F64.reference_hidden(f, ids; verbose = true, kw...), io)
        close(io)
        read(file, String)
    end
    note = "loops = 2, kv_mode = :last_loop override the file's num_loops = 4, recurrent_kv_cache_mode = per_loop"
    @test occursin(note, says(loops = 2, kv_mode = :last_loop))
    @test !occursin("override", says(loops = 4, kv_mode = :per_loop))

    # Virtual layers 0..9 at k = 2 (2 input, 2 × 3 recurrent, 2 output): each tap is its layer's output after the
    # residual, so the output norm of the last one is the pass's result, and taps leave that result unchanged.
    taps = Dict{Int, Any}(il => nothing for il in (1, 4, 7, 9))
    h = run(f; kv_mode = :last_loop, chunk = 2, taps)
    @test h == run(f; kv_mode = :last_loop, chunk = 2)
    @test all(il -> size(taps[il]) == (256, 5) && all(isfinite, taps[il]), keys(taps))
    @test Dory2F64.normed((; T = Float64, f, d = Dory2F64.dory2_shape(f.metadata)), taps[9], "output_norm.weight") == h
    @test taps[4] != taps[7]
end
