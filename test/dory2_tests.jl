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
    # `hdn_weights` and `x` the token's input. Returns the output, the state after the token, the projections that
    # become the convolution state's newest column and the group norms' mean squares (Float64).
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
        ms = [sum(abs2, zs(o[grp * norm_group .+ (1:norm_group)])) / norm_group for grp in 0:(heads * dv ÷ norm_group - 1)]
        return product_v(f64(w.wo), a), Snew, qkv, ms
    end
end

@testitem "a Dory2 GDP step equals a Float64 transcription of build_gdp, for T = 1, 5 and 64" setup = [Dev, HDNRef, GDPBound] begin
    using AnviLLM, Random

    # (a) One token at a time (T = 1), each step checked from the layer's own state: the bounds of `gdp_step_v`, derived
    #     operation by operation (test/path_bound.jl) from the step's actual values, so every stage's condition comes from
    #     the values at that stage. The step's Float64 values must also equal `hdn_reference!` restarted from that state.
    #     The first tokens' group norms, from a state that starts at zero, take mean squares of the order of
    #     `hdn_layer`'s `eps_norm` (1e-6), so (a) checks that norm where its eps sets the result; a test requires some
    #     of them within 10 times eps_norm.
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
        near = 0
        tie = 0.0
        for t in 1:Tmax
            conv0, S0 = layer_state(st)
            yv, Sv, pv, ms = gdp_step_v(conv0, S0, w, X[:, t], 1.0e-6, 1.0e-6)
            near += count(s -> 1.0e-7 ≤ s ≤ 1.0e-5, ms)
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
        # Group mean squares within 10 times eps_norm (1e-6) either way: (a) checks the group norm's eps.
        @test near > 0
        verbose && println("GDP heads = $heads, one-position steps: largest error / bound: output $(worst.out), state $(worst.state), conv $(worst.conv); $near group mean squares within 10 times eps_norm")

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
    @test_throws "r = -1 updates per token must not be negative" AnviLLM.HDNSpec(; heads = 4, dk = 64, dv = 32, r = -1, eps_norm = 1.0f-5)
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
    # `projected_attention!` and the `NCBlock` mixer's decode step (T = 1) and chunk (T = 8). For at most `COLS_MAX`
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
                # The prefill scratch `nc_chunk_mixer!` reads; the products of T <= COLS_MAX columns leave `packed` unused.
                pre = (; pos, buf = alloc(A.nc_chunk_buffers(a, T, nctx)), packed = DevArray(zeros(Float16, 1)), parts = 1)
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
    export loop_constants_v, embedding_v, product_depth, within, V, rms_v, folded, film_v, entry_v, exit_v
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

    # --- The blocks of a dory2 layer list (src/dory_blocks.jl), in the order their kernels compute them. Inputs that are
    # plain numbers are exact; `V`s carry their own bounds.
    exact(x) = x isa V ? x : val(Float64(x))

    # `rmsnorm!`: the sum of squares (`dot_v`), its mean plus `eps`, the scale `1 / sqrt(...)`, then each value times
    # the scale and then the weight `w`.
    function rms_v(x, w, eps)
        xs = exact.(x)
        s = val(1) / sqrt(dot_v(xs, xs) / val(length(xs)) + val(eps))
        return [a * s * exact(b) for (a, b) in zip(xs, w)]
    end

    # A vector the host folds into one Float32 product `Float32.(a .* b)`: the exact product, within the fold's rounding.
    folded(a, b) = [V(Float64(x) * Float64(y), abs(Float64(Float32(x * y)) - Float64(x) * Float64(y))) for (x, y) in zip(a, b)]

    # A conditioned `DoryLayer`'s input `h` of `x` (exact): `rmsnorm(x) .* pre .+ shift`, then with an adapter
    # (`(; down, up, agate)`, Float32 matrices as the products' rows and columns) `h .+= up ((down h) .* agate)`.
    function film_v(x, pre, eps, shift, adapter)
        h = [a + exact(b) for (a, b) in zip(rms_v(x, pre, eps), shift)]
        isnothing(adapter) && return h
        r = [a * exact(g) for (a, g) in zip(product_v(Float64.(adapter.down), h), adapter.agate)]
        return [a + b for (a, b) in zip(h, product_v(Float64.(adapter.up), r))]
    end

    # `LoopEntry` at a loop after the first: `rmsnorm(state + hin) .* escale .+ eshift`, then `.+ hin .* mix`.
    function entry_v(state, hin, escale, eps, eshift, mix)
        loopin = [val(a) + val(b) for (a, b) in zip(state, hin)]
        x = [a + exact(b) for (a, b) in zip(rms_v(loopin, escale, eps), eshift)]
        isnothing(mix) && return x
        return [a + val(h) * val(c) for (a, h, c) in zip(x, hin, mix)]
    end

    # `LoopExit`'s new loop state: `β = sigmoid(W loopin + b) .* alpha`, `new = state + β (x - state)`, then
    # `state + (new - state) g`, as llama.cpp's graph orders them. `W` is an F32 weight (`product_v`).
    function exit_v(x, state, loopin, W, bias, alpha, g)
        p = product_v(Float64.(W), val.(Float64.(loopin)))
        return map(eachindex(x)) do j
            s = val(state[j])
            β = sigmoid_v(p[j] + val(bias[j])) * val(alpha[j])
            new = s + β * (val(x[j]) - s)
            return s + (new - s) * val(g[j])
        end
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
    using LinearAlgebra
    export greedy_safe

    # The output head `W` (`n × vocabulary`, `weight_rows` of output.weight) on the Float64 hidden states `h64` (one column
    # per position) and `E`, for each column a bound on ‖h − h64‖ of a run's hidden state h: whether every such run picks
    # the Float64 argmax, and that argmax (0-based). A logit of h differs from its Float64 value by at most
    # |W_v ⋅ (h − h64)| + γ |W_v| ⋅ |h| ≤ ‖W_v‖ E (1 + γ) + γ |W_v| ⋅ |h64| =: L (the head's product within γ = γ(n + 8),
    # Cauchy–Schwarz on the difference), so a top-two margin of the Float64 logits above 2 max_v L keeps the argmax.
    function greedy_safe(W, h64, E; gamma)
        wn = maximum(norm, eachcol(W))
        logits = W' * h64
        safe = map(axes(h64, 2)) do t
            col = view(logits, :, t)
            o = partialsortperm(col, 1:2; rev = true)
            L = wn * E[t] * (1 + gamma) + gamma * maximum(abs.(W)' * abs.(view(h64, :, t)))
            col[o[1]] - col[o[2]] > 2L
        end
        return safe, [argmax(view(logits, :, t)) - 1 for t in axes(h64, 2)]
    end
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

# --- The looped layers, seams and per-loop-count models -----------------------------------------

@testsnippet DoryRun begin
    using AnviLLM, LinearAlgebra

    # Runs `middle!` of the dory block `b` on the hidden vector `x` at position `pos`, with scratch of the buffers `b`
    # names (or `buf`), and returns the state-like named tuple it ran on: `x` after the block, `buf`, `pos` and `o`.
    alloc(spec) = spec isa Integer ? DevArray(zeros(Float32, spec)) : DevArray(zeros(spec[1], spec[2]))
    alloc_buffers(specs) = map(alloc, specs)
    function dory_run(b, state, x; pos = 0, eps = 1.0f-5, buf = alloc_buffers(AnviLLM.buffers(b, state)))
        n = length(x)
        st = (; x = DevArray(copy(x)), buf, pos = DevArray(Int32[pos]), o = DevArray(zeros(Float32, n)))
        m = (; nembd = n, eps = Float32(eps), ids0 = DevArray(Int32[0]))
        AnviLLM.middle!(b, state, st, m, pos)
        return st
    end
    # An F32 `QWeight` of the matrix `w` (rows × inputs).
    qw(w) = AnviLLM.QWeight(DevArray(vec(permutedims(w))), AnviLLM.F32Format(), size(w, 2), size(w, 1))
    # The blocks of `m` in layer order, the state each reads in `st`, and the `DoryLayer`s among them (the virtual layers).
    blocks(m) = [first(m.kinds[k][j]).block for (k, j) in m.order]
    layer_states(st, m) = [first(st.states[k][j]) for (k, j) in m.order]
    dory_layers(m) = filter(b -> b isa AnviLLM.DoryLayer, blocks(m))
    dory_states(st, m) = [s for (b, s) in zip(blocks(m), layer_states(st, m)) if b isa AnviLLM.DoryLayer]
    # The state of each key of a state's `DoryLayer`s.
    keyed_states(st, m) = Dict(l.key => s for (l, s) in zip(dory_layers(m), dory_states(st, m)))
    # The recurrent states and the KV caches of a state, each once, in layer order.
    recurrent_states(st, m) = unique(objectid, filter(s -> s isa AnviLLM.RecurrentState, dory_states(st, m)))
    kv_caches(st, m) = unique(objectid, filter(s -> s isa AnviLLM.KVCache, dory_states(st, m)))
    # Each GDP virtual layer's state (0-based index => (conv, S)) in the Float64 reference's layout: conv `channels ×
    # (kw - 1)` in the layer's [q | k | v] order (`conv[i, :]` is the reference's channel `dory2_conv_order(p)[i]`), S one
    # `dk × dv` matrix per value head. `p` is the file's `dory2_params`.
    function gdp_states(st, m, p)
        S = p.hdn
        ch, kw = AnviLLM.hdn_channels(S), S.conv
        return Dict(
            il - 1 => (
                conv = reshape(Array(s.conv)[1:(ch * (kw - 1))], ch, kw - 1),
                S = [permutedims(M) for M in eachslice(reshape(Array(s.s)[1:(S.dv * S.dk * S.heads)], S.dv, S.dk, S.heads); dims = 3)],
            ) for (il, s) in enumerate(dory_states(st, m)) if s isa AnviLLM.RecurrentState
        )
    end
    # The relative errors of the GDP layers' states `got` (`gdp_states`, or the reference's layout with `perm = Colon()`)
    # against the reference's `want`: S per value head (a layer × head matrix, layers in virtual order) and conv per
    # layer. `perm` is the file's `dory2_conv_order`.
    function state_errors(got, want, perm)
        ils = sort!(collect(keys(want)))
        es = [norm(got[il].S[h] .- want[il].S[h]) / norm(want[il].S[h]) for il in ils, h in eachindex(want[first(ils)].S)]
        ec = [norm(got[il].conv .- want[il].conv[perm, :]) / norm(want[il].conv) for il in ils]
        return es, ec
    end
    # The largest state error of `got` against the Float64 states `s64`, over twice the largest error of the Float32
    # pass's states `s32` in the layers up to its own.
    function state_ratio(got, s64, s32, order)
        es, ec = state_errors(got, s64, order)
        bs, bc = state_errors(s32, s64, Colon())
        return max(maximum(es ./ (2 .* accumulate(max, bs; dims = 1))), maximum(ec ./ (2 .* accumulate(max, bc))))
    end
    # `prefill!` of `ids` (positions 0, 1, ...) one state chunk at a time: the final norm's output at every position
    # (`pre.h` after each chunk) and, with `logits`, every position's logits.
    function chunked_run(st, m, ids; logits = false)
        n, V, c = m.nembd, m.output.w.M, st.pre.chunk
        H, L = zeros(Float32, n, length(ids)), zeros(Float32, V, length(ids))
        lbuf = logits ? DevArray(zeros(Float32, V * c)) : nothing
        for r in Iterators.partition(eachindex(ids), c)
            T = length(r)
            prefill!(st, m, ids[r], first(r) - firstindex(ids); logits = lbuf)
            H[:, r] = reshape(Array(view(st.pre.h, 1:(n * T))), n, T)
            logits && (L[:, r] = reshape(Array(view(lbuf, 1:(V * T))), V, T))
        end
        return H, L
    end
end

@testitem "a DoryLayer middle without a condition equals Float64: x + op(rmsnorm(x) .* attn_norm)" setup = [Dev, HDNRef, GDPBound, PlainBound, Dory2Ref, DoryRun] begin
    using AnviLLM, Random
    A = AnviLLM
    R, G, P = Dory2Ref, GDPBound, PlainBound

    # The block in three stages, each bounded from the values the device computed before it (test/path_bound.jl):
    # - the input `h = rmsnorm(x) .* attn_norm` from the exact `x`: the sum of n squares within γ(n) of its terms, its
    #   mean and `+ eps` one rounding each, `sqrt` 3 ulp and the quotient 2.5 ulp, then two products per value;
    # - the op's output `u` from the `h` the device holds: the GDP step's bound (`gdp_step_v`, from the layer's own
    #   state), attention's (`attend_head_v` over the earlier positions' exact keys and values and the new position's
    #   computed ones, γ(K + 4) per product) or the MLP's (`relu(up h)²` then `down`);
    # - the residual `x + u`: one rounding of the exact sum.
    # The longest sum of the block is the op's (`n`, `heads * dv` or `ff` terms); its bound is the op's own.
    n, eps = 64, 1.0f-5
    rng = Xoshiro(81)
    norm = 1 .+ 0.2f0 .* randn(rng, Float32, n)
    check_input(st, x) = R.within(Array(view(st.buf.dory_h, 1:n)), R.rms_v(x, norm, eps))[2]
    check_residual(st, x, u) = R.within(Array(st.x), [R.val(a) + R.val(b) for (a, b) in zip(x, u)])[2]
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    # At unit scale `eps` is far below the mean square and barely moves the norms; at `scale = sqrt(eps / 2)` the mean
    # square of `x` is about `eps`, so they use `eps` as the model gives it: one off by a factor of 10 moves `h` by tens
    # of percent.
    for scale in (1.0f0, sqrt(eps / 2))
        # Gated delta product: four tokens, each from the state the earlier ones left.
        w = hdn_weights(rng; heads = 4, kheads = 2, dk = 64, dv = 32, nembd = n, norm_group = 64)
        layer = A.DoryLayer(hdn_layer(w, DevArray), DevArray(norm), nothing, (0, 0))
        (; heads, dk, dv, ch, kw) = w.dims
        state = A.state_for(layer, 16, nothing, DevArray)
        @test state isa A.RecurrentState
        for t in 1:4
            x = scale .* randn(rng, Float32, n)
            conv0 = Float64.(reshape(Array(state.conv), ch, kw - 1))
            S0 = [Float64.(permutedims(M)) for M in eachslice(reshape(Array(state.s), dv, dk, heads); dims = 3)]
            st = dory_run(layer, state, x; pos = t - 1, eps)
            h = Array(view(st.buf.dory_h, 1:n))
            u = Array(view(st.buf.dory_u, 1:n))
            @test check_input(st, x)
            r, ok = G.within(u, first(G.gdp_step_v(conv0, S0, w, h, 1.0e-6, 1.0e-6)))
            verbose && println("DoryLayer GDP token $t, scale = $scale: op error / bound $r")
            @test ok
            @test check_residual(st, x, u)
        end

        # Attention of 4 heads over 2 key/value heads, at position p0 after p0 exact cached positions.
        hd, nh, nkv, p0, nctx = 64, 4, 2, 5, 8
        sp = A.AttentionSpec(hd, nh, nkv, 0, false, 1.0f0; rot = 0, vnorm = false, scale = 1.0f0 / sqrt(Float32(hd)))
        mat(rows, cols) = randn(rng, Float32, rows, cols) ./ sqrt(Float32(cols))
        wq, wk, wv, wo = mat(nh * hd, n), mat(nkv * hd, n), mat(nkv * hd, n), mat(n, nh * hd)
        layer = A.DoryLayer(A.Attention{sp}((qw(wq), qw(wk), qw(wv)), qw(wo), nothing, nothing, nothing), DevArray(norm), nothing, (1, 0))
        K0, V0 = randn(rng, Float32, nkv * hd, nctx), randn(rng, Float32, nkv * hd, nctx)
        K0[:, (p0 + 1):end] .= 0
        V0[:, (p0 + 1):end] .= 0
        c = A.KVCache(DevArray(vec(K0)), DevArray(vec(V0)), nctx)
        x = scale .* randn(rng, Float32, n)
        st = dory_run(layer, c, x; pos = p0, eps)
        h = Float64.(Array(view(st.buf.dory_h, 1:n)))
        u = Array(view(st.buf.dory_u, 1:n))
        @test check_input(st, x)
        hv = P.val.(h)
        Kv, Vv = P.val.(Float64.(K0[:, 1:(p0 + 1)])), P.val.(Float64.(V0[:, 1:(p0 + 1)]))
        Kv[:, p0 + 1] = P.product_v(Float64.(wk), hv)
        Vv[:, p0 + 1] = P.product_v(Float64.(wv), hv)
        q = [v * P.val(1 / sqrt(hd)) for v in P.product_v(Float64.(wq), hv)]
        head(g) = (kv = (g ÷ (nh ÷ nkv)) * hd .+ (1:hd); P.attend_head_v(Kv[kv, :], Vv[kv, :], q[g * hd .+ (1:hd)]))
        r, ok = P.within(u, P.product_v(Float64.(wo), reduce(vcat, map(head, 0:(nh - 1)))))
        verbose && println("DoryLayer attention, scale = $scale: op error / bound $r")
        @test ok
        @test check_residual(st, x, u)

        # The relu(x)² MLP.
        ff = 256
        up, down = 4.0f0 .* mat(ff, n), mat(n, ff)
        layer = A.DoryLayer(A.ReluSqFFN(qw(up), qw(down), A.relu_sq), DevArray(norm), nothing, (3, 0))
        @test isnothing(A.state_for(layer, 16, nothing, DevArray))
        x = scale .* randn(rng, Float32, n)
        st = dory_run(layer, nothing, x; eps)
        h = Float64.(Array(view(st.buf.dory_h, 1:n)))
        u = Array(view(st.buf.dory_u, 1:n))
        @test check_input(st, x)
        act = [(z = P.map_lip(v -> max(v, 0.0), a, 1, 0); z * z) for a in P.product_v(Float64.(up), P.val.(h))]
        r, ok = P.within(u, P.product_v(Float64.(down), act))
        verbose && println("DoryLayer MLP, scale = $scale: op error / bound $r")
        @test ok
        @test check_residual(st, x, u)

        # The same layer in a model before the output head, one token by `forward!` and a chunk by `prefill!`: the
        # layer's input norm from the embedding row, and the head's norm from the hidden vector the layer leaves. `down`
        # times `scale / 16` keeps that vector at the embedding's scale.
        nvocab, T = 16, 3
        E = scale .* randn(rng, Float32, nvocab, n)
        outnorm = 1 .+ 0.2f0 .* randn(rng, Float32, n)
        layer = A.DoryLayer(A.ReluSqFFN(qw(up), qw((scale / 16) .* down), A.relu_sq), DevArray(norm), nothing, (0, 0))
        m = A.Model(
            [(A.Sublayer(layer, (), nothing, 1.0f0),)]; embed = qw(E), embed_scale = 1, output = A.OutputHead(qw(E), DevArray(outnorm), 0.0f0),
            eps, ids0 = DevArray(Int32[0]),
        )
        ms = A.ModelState(m, DevArray; nctx = 8, graphs = false, chunk = T)
        A.forward!(ms, m, 5, 0)
        r1, ok1 = R.within(Array(view(ms.buf.dory_h, 1:n)), R.rms_v(E[6, :], norm, eps))
        r2, ok2 = R.within(Array(view(ms.h, 1:n)), R.rms_v(Array(view(ms.x, 1:n)), outnorm, eps))
        @test ok1 && ok2
        ids = [2, 9, 0]
        A.prefill!(ms, m, ids, 0)
        Hin, X, H = (reshape(Array(view(b, 1:(n * T))), n, T) for b in (ms.pre.buf.dory_h, ms.pre.x, ms.pre.h))
        rc = [R.within(Hin[:, t], R.rms_v(E[ids[t] + 1, :], norm, eps)) for t in 1:T]
        rh = [R.within(H[:, t], R.rms_v(X[:, t], outnorm, eps)) for t in 1:T]
        @test all(last, rc) && all(last, rh)
        verbose && println(
            "DoryLayer in a model, scale = $scale: error / bound: input norm $r1, chunk $(maximum(first, rc)); head norm $r2, chunk $(maximum(first, rh))"
        )
    end
end

@testitem "a DoryLayer middle with FiLM and adapter equals Float64: x + (1 + gate) .* op(h), h = rmsnorm(x) .* attn_norm .* (1 + gamma) + beta + up((down h) .* agate)" setup = [Dev, Dory2Ref, LoopCheck, DoryRun] begin
    using AnviLLM, GGUFForge, Random
    A = AnviLLM
    R = Dory2Ref

    # The op is a fixed linear map `u = W h` (an F32 `matvec!`), so the bound isolates the conditioning. From the exact
    # `x`, in the kernels' order: `rmsnorm(x) .* pre` with `pre = Float32.(attn_norm .* (1 + gamma))` folded on the host
    # (its rounding carried as the weight's own bound, `folded`), `+ beta`, the adapter's products `down` (n terms)
    # and `up` (rank terms) each within γ(K + 4) of Σ |w| |a| plus the bounds their inputs carry, its gate and sum one
    # rounding each; then `W h` (n terms), `gate .* u` and `x + gate u` one rounding each. The longest sum is `n`
    # terms, of `rmsnorm`'s squares and of the two n-input products.
    n, rank, eps = 256, 32, 1.0f-5
    rng = Xoshiro(82)
    mat(rows, cols) = randn(rng, Float32, rows, cols) ./ sqrt(Float32(cols))
    norm = 1 .+ 0.2f0 .* randn(rng, Float32, n)
    scale = 1 .+ 0.3f0 .* randn(rng, Float32, n)
    shift = 0.5f0 .* randn(rng, Float32, n)
    gate = 1 .+ 0.3f0 .* randn(rng, Float32, n)
    W, down, up = mat(n, n), mat(rank, n), mat(n, rank)
    agate = randn(rng, Float32, rank)
    Wq, ids0 = qw(W), DevArray(Int32[0])
    linear = (u, h) -> A.matvec!(u, Wq, h, ids0)
    pre = Float32.(norm .* scale)
    for adapter in (nothing, (; down, up, agate))
        ad = isnothing(adapter) ? nothing : A.LoopAdapter(qw(down), qw(up), DevArray(agate))
        layer = A.DoryLayer(linear, DevArray(pre), A.LoopFiLM(DevArray(shift), DevArray(gate), ad), (2, 1))
        x = randn(rng, Float32, n)
        st = dory_run(layer, nothing, x; eps)
        want_h = R.film_v(x, R.folded(norm, scale), eps, shift, adapter)
        want_u = R.product_v(Float64.(W), want_h)
        r1, ok1 = R.within(Array(view(st.buf.dory_h, 1:n)), want_h)
        r2, ok2 = R.within(Array(view(st.buf.dory_u, 1:n)), want_u)
        r3, ok3 = R.within(Array(st.x), [R.val(a) + R.val(g) * b for (a, g, b) in zip(x, gate, want_u)])
        get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" && println("FiLM, adapter = $(!isnothing(adapter)): error / bound h $r1, u $r2, x $r3")
        @test ok1 && ok2 && ok3
    end

    # A file without an adapter or input mixing: its constants have no `agate` or `mix` (within the Float64
    # transcription's bound, as the file with them), and its model no adapter and no mixing.
    f = read_gguf(A.dory2_synthetic(seed = 9, adapter_rank = 0, input_mixing = false))
    p = A.dory2_params(f.metadata)
    @test iszero(p.adapter_rank) && !p.input_mixing
    @test !any(name -> occursin("loop_adapter", name) || occursin("loop_input_mix", name), GGUFForge.tensor_names(f))
    c = A.loop_constants(f, p, 4, DevArray)
    @test isnothing(c.agate) && isnothing(c.mix)
    loop_check(c, loop_constants_v(f, p, 4, DevArray, c), 4)
    m = load_model(f, DevArray; warm = false)
    conditioned = filter(l -> !isnothing(l.cond), dory_layers(m))
    @test length(conditioned) == 3 * 4 + 2 && all(l -> isnothing(l.cond.adapter), conditioned)
    @test all(e -> isnothing(e.mix), filter(b -> b isa A.LoopEntry, blocks(m)))
    release!(m)
end

@testitem "LoopEntry at i = 1 sets x = loopin = state + hin (2 hin after LoopBegin)" setup = [Dev, Dory2Ref, DoryRun] begin
    using AnviLLM, Random
    A = AnviLLM
    R = Dory2Ref

    # `LoopBegin` copies `x` to `hin` and `state` (data movement: bit for bit); the first entry sets `loopin` and `x`
    # to `state + hin`, one rounding of the exact sum.
    n = 64
    rng = Xoshiro(83)
    x = randn(rng, Float32, n)
    buf = alloc_buffers(A.buffers(A.LoopBegin(n), nothing))
    st = dory_run(A.LoopBegin(n), nothing, x; buf)
    @test Array(st.x) == x && Array(view(buf.dory_hin, 1:n)) == x && Array(view(buf.dory_state, 1:n)) == x
    st = dory_run(A.LoopEntry(1, nothing, nothing, nothing), nothing, Array(st.x); buf)
    want = [R.val(a) + R.val(a) for a in x]
    @test R.within(Array(st.x), want)[2]
    @test R.within(Array(view(buf.dory_loopin, 1:n)), want)[2]
    @test Array(view(buf.dory_hin, 1:n)) == x && Array(view(buf.dory_state, 1:n)) == x
end

@testitem "LoopEntry at i > 1 equals Float64 rmsnorm(state + hin) .* entry_norm .* (1 + eg) + eb + hin .* mix" setup = [Dev, Dory2Ref, DoryRun] begin
    using AnviLLM, Random
    A = AnviLLM
    R = Dory2Ref

    # From the exact `state` and `hin`: `loopin = state + hin` one rounding, then `rmsnorm` (n squares within γ(n),
    # the mean, `+ eps`, `sqrt` 3 ulp, the quotient 2.5 ulp, two products per value) with the weight
    # `Float32.(entry_norm .* (1 + eg))` folded on the host (`folded`), `+ eb`, and with mixing `+ hin .* mix` (a
    # product and a sum). `loopin` itself is kept for the exit. At unit scale `eps` is far below the mean square and
    # barely moves the result; at `scale = sqrt(eps / 2)` the mean square of `loopin` is about `eps`, so the norm
    # uses `eps` as the model gives it: one off by a factor of 10 moves the output by tens of percent.
    n, eps = 256, 1.0f-5
    rng = Xoshiro(84)
    state0, hin0 = randn(rng, Float32, n), randn(rng, Float32, n)
    enorm, escale = 1 .+ 0.2f0 .* randn(rng, Float32, n), 1 .+ 0.3f0 .* randn(rng, Float32, n)
    eshift, mix = 0.5f0 .* randn(rng, Float32, n), 0.5f0 .* randn(rng, Float32, n)
    for scale in (1.0f0, sqrt(eps / 2)), mx in (mix, nothing)
        state, hin = scale .* state0, scale .* hin0
        buf = alloc_buffers(A.buffers(A.LoopBegin(n), nothing))
        copyto!(buf.dory_state, state)
        copyto!(buf.dory_hin, hin)
        entry = A.LoopEntry(2, DevArray(Float32.(enorm .* escale)), DevArray(eshift), isnothing(mx) ? nothing : DevArray(mx))
        st = dory_run(entry, nothing, zeros(Float32, n); eps, buf)
        r, ok = R.within(Array(st.x), R.entry_v(state, hin, R.folded(enorm, escale), eps, eshift, mx))
        get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" && println("LoopEntry, scale = $scale, mixing = $(!isnothing(mx)): error / bound $r")
        @test ok
        @test R.within(Array(view(buf.dory_loopin, 1:n)), [R.val(a) + R.val(b) for (a, b) in zip(state, hin)])[2]
        @test Array(view(buf.dory_state, 1:n)) == state && Array(view(buf.dory_hin, 1:n)) == hin
        # `chunk_middle!` on T positions, each column within the same bound. Its state holds only what the method
        # reads: the chunk's hidden vectors and seam buffers.
        T = 3
        S, Hin = scale .* randn(rng, Float32, n, T), scale .* randn(rng, Float32, n, T)
        pre = (; x = DevArray(zeros(Float32, n * T)), buf = (; dory_state = DevArray(vec(S)), dory_hin = DevArray(vec(Hin)), dory_loopin = DevArray(zeros(Float32, n * T))))
        A.chunk_middle!(entry, nothing, (; pre), (; nembd = n, eps), 0, T)
        X = reshape(Array(pre.x), n, T)
        rs = [R.within(X[:, t], R.entry_v(S[:, t], Hin[:, t], R.folded(enorm, escale), eps, eshift, mx)) for t in axes(X, 2)]
        get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" && println("LoopEntry chunk of $T, scale = $scale, mixing = $(!isnothing(mx)): error / bound $(maximum(first, rs))")
        @test all(last, rs)
    end
end

@testitem "LoopExit equals Float64 state + g .* (β .* (x − state)), β = sigmoid(W loopin + b) .* softplus(alpha), g the exit gate as the device holds it; the last exit sets x = state" setup = [Dev, Dory2Ref, DoryRun] begin
    using AnviLLM, Random
    A = AnviLLM
    R = Dory2Ref

    # From the exact `x`, `state` and `loopin`: `W loopin` (n terms) within γ(n + 4) Σ |w| |loopin| (`product_v`), `+ b`,
    # `sigmoid` (`exp` 3 ulp, a sum and a quotient), `.* alpha`, `x - state`, the product and the sum of `new`, then
    # `new - state`, `.* g` and `+ state`, each one rounding, in llama.cpp's order (`exit_v`). `alpha` is the host's
    # `softplus.(state_alpha)` and `g` the exit gate, both taken as the device holds them; the loop-constants items check
    # them against Float64, the gate's `+ (i == 1)` included. The last exit then copies the state into `x` (bit for bit).
    n = 256
    rng = Xoshiro(85)
    W = randn(rng, Float32, n, n) ./ sqrt(Float32(n))
    bias, alpha = randn(rng, Float32, n), A.softplus.(randn(rng, Float32, n))
    x, state, loopin = randn(rng, Float32, n), randn(rng, Float32, n), randn(rng, Float32, n)
    for (g, last) in ((1 .+ 0.3f0 .* randn(rng, Float32, n), false), (0.3f0 .* randn(rng, Float32, n), true))
        buf = alloc_buffers(A.buffers(A.LoopBegin(n), nothing))
        copyto!(buf.dory_state, state)
        copyto!(buf.dory_loopin, loopin)
        ex = A.LoopExit(qw(W), DevArray(bias), DevArray(alpha), DevArray(g), last)
        st = dory_run(ex, nothing, x; buf)
        s = Array(view(buf.dory_state, 1:n))
        r, ok = R.within(s, R.exit_v(x, state, loopin, W, bias, alpha, g))
        get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" && println("LoopExit, last = $last: error / bound $r")
        @test ok
        @test Array(st.x) == (last ? s : x)
        @test Array(view(buf.dory_loopin, 1:n)) == loopin
    end
end

@testitem "dory2 decode steps equal the Float64 pass, k = 1..4, both KV modes" setup = [Dev, Dory2F64, DoryRun] begin
    using AnviLLM, GGUFForge, LinearAlgebra
    A = AnviLLM

    # 12 tokens decoded one position at a time (`forward!`, F32 caches) against the Float64 pass at chunk = 1, which is
    # llama.cpp's token-by-token graph in both KV modes.
    # - The hidden state (the final norm's output, `step_hidden`), relative to ‖h64‖ at each position p:
    #   ‖h − h64‖ / ‖h64‖ ≤ 2 b(p), b(p) = max over positions q ≤ p of ‖h32 − h64‖ / ‖h64‖ at q, in the same (k, mode) run,
    #   h32 the same operations in Float32 (`T = Float32`), each sum taken in sequence. Both runs round the same
    #   operations at the same precision from the same dequantized weights, so h32's error is the size Float32
    #   arithmetic of this graph reaches, k = 1 included. At one position it is a single sample of that rounding and can
    #   be small by chance (on POCL, half its neighbors' at one position); the error carried in the recurrent and
    #   attention states builds up along positions, so the largest relative error so far is the scale the arithmetic has
    #   reached by p. The device differs from h32 only in the order of its sums and in where it rounds (constants folded
    #   on the host, fused products): an error of the same kind and scale. The factor 2 is measured headroom over that
    #   one sample: devices reach up to about 1.1. Each block's own arithmetic is bounded by the block items; this item
    #   checks how the blocks are put together (order, keys, constants per (k, i), states and caches). A wrong seam
    #   (a loop input without `hin`, an exit without its gate) lands 10^4 to 10^6 times past this bound; a constant
    #   off by a rounding-sized amount need not, so the RMS norms' eps is checked where it matters. It is run at a
    #   scale where it sets the result by the LoopEntry item (the entry norm), the DoryLayer item (the layer's input
    #   norm and the output head's norm, by `forward!` and `prefill!`) and the GDP step item (the group norm); below,
    #   the model's eps and each GDP layer's `eps_norm` are checked against the file. The GDP layers' l2 eps
    #   (`eps_l2`, an `HDNSpec` default) is not run at its scale.
    # - The logits: the output head's product from the hidden state the run produced (the "21-token prompt" item of
    #   test/model_tests.jl): |logit_v − W_v ⋅ h64| ≤ Σ_k |W_vk| |h_k − h64_k| + γ Σ_k |W_vk h_k|, γ = γ(n + 8).
    ids = mod.(7 .* (1:12) .+ 3, 512)
    u = 2.0^-24
    files = (
        read_gguf(A.dory2_synthetic(seed = 5)),
        read_gguf(A.dory2_synthetic(seed = 6, adapter_rank = 0, input_mixing = false)),
    )
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    for (fi, f) in enumerate(files), mode in (:per_loop, :last_loop)
        m = load_model(f, DevArray; warm = false, loop_kv = mode)
        file_eps = Float32(f.metadata["dory2.attention.layer_norm_rms_epsilon"])
        @test m.eps === file_eps
        gdp = [l.op for l in dory_layers(m) if l.op isa A.HouseholderDeltaNet]
        @test !isempty(gdp) && all(d -> A.spec(d).eps_norm === file_eps, gdp)
        n, nv = m.nembd, m.output.w.M
        W = Dory2F64.weight_rows(f, "output.weight", 0:(nv - 1))
        gamma = (n + 8) * u / (1 - (n + 8) * u)
        for k in 1:4
            mk = with_loops(m, k)
            @test loop_count(mk) == k && loop_kv(mk) === mode
            st = ModelState(mk, DevArray; nctx = 16, cache_k = F32Format(), cache_v = F32Format())
            H, L = zeros(n, length(ids)), zeros(nv, length(ids))
            for (t, id) in enumerate(ids)
                forward!(st, mk, id, t - 1)
                H[:, t] = Array(A.step_hidden(st, mk))
                L[:, t] = Array(st.logits)
            end
            release!(st)
            h64 = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = mode, chunk = 1, verbose = false)
            h32 = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = mode, chunk = 1, T = Float32, verbose = false)
            rel(X, t) = norm(X[:, t] .- h64[:, t]) / norm(h64[:, t])
            ratio = rel.(Ref(H), eachindex(ids)) ./ accumulate(max, rel.(Ref(h32), eachindex(ids)))
            verbose && println("dory2 decode file $fi, k = $k, $mode: (‖h − h64‖ / ‖h64‖) / b up to $(maximum(ratio))")
            @test all(<=(2), ratio)
            want = W' * h64
            @test maximum(abs, want) > 0.1
            ok = [all(abs.(L[:, t] .- want[:, t]) .<= abs.(W)' * abs.(H[:, t] .- h64[:, t]) .+ gamma .* (abs.(W)' * abs.(H[:, t]))) for t in eachindex(ids)]
            @test all(ok)
        end
        release!(m)
    end
end

@testitem "a dory2 model's layers share weights across loops and with with_loops" setup = [Dev, DoryRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    f = read_gguf(A.dory2_synthetic(seed = 5))
    m = load_model(f, DevArray; warm = false, loops = 2)
    @test loop_count(m) == 2 && max_loops(m) == 4 && loop_kv(m) === :per_loop
    ls = dory_layers(m)
    # Virtual layers 0..9 at k = 2: 2 input, 2 × 3 recurrent, 2 output; 2 and 5 are physical block 2 in loops 1 and 2.
    @test [l.key for l in ls] == [(0, 0), (1, 0), (2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (4, 2), (5, 0), (6, 0)]
    @test ls[3].op === ls[6].op
    @test ls[3].cond.adapter.down === ls[6].cond.adapter.down && ls[3].cond.adapter.up === ls[6].cond.adapter.up
    # The constants are per loop.
    @test ls[3].pre !== ls[6].pre && ls[3].cond.shift !== ls[6].cond.shift
    m3 = with_loops(m, 3)
    @test loop_count(m3) == 3 && max_loops(m3) == 4 && loop_kv(m3) === :per_loop
    l3 = dory_layers(m3)
    @test length(l3) == 2 + 3 * 3 + 2
    op(ls, p) = only(unique(objectid, [l.op for l in ls if first(l.key) == p]))
    @test all(p -> op(ls, p) === op(l3, p), 0:6)
    @test all(p -> ls[p + 1].pre === l3[p + 1].pre, 0:1)
    @test m3.embed === m.embed && m3.output === m.output && m3.ids0 === m.ids0
    @test all(((a, b),) -> a === b, zip(blocks(with_loops(m3, 2)), blocks(m)))
    release!(m)
end

@testitem "last_loop shares one KV cache per recurrent attention layer" setup = [Dev, DoryRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    # Pattern "M*M-*-M": one input attention layer (block 1), one recurrent (block 4); GDP blocks 0, 2 and 6.
    f = read_gguf(A.dory2_synthetic(seed = 5))
    for mode in (:per_loop, :last_loop)
        m = load_model(f, DevArray; warm = false, loop_kv = mode)
        for k in 1:4
            mk = with_loops(m, k)
            st = ModelState(mk, DevArray; nctx = 8)
            ls, ss = dory_layers(mk), dory_states(st, mk)
            rec_attn = [s for (l, s) in zip(ls, ss) if first(l.key) == 4]
            @test length(rec_attn) == k && all(s -> s isa A.KVCache, rec_attn)
            @test all(s -> s === first(rec_attn), rec_attn) == (mode === :last_loop || k == 1)
            @test length(unique(objectid, filter(s -> s isa A.KVCache, ss))) == (mode === :per_loop ? 1 + k : 2)
            @test length(unique(objectid, filter(s -> s isa A.RecurrentState, ss))) == 2 + k
            release!(st)
        end
        release!(m)
    end
end

@testitem "a state for loops_max serves every k through loop_state, and its views equal states built for each k" setup = [Dev, DoryRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    # A view runs the same kernels on the same data as a state built for its model: logits equal bit for bit.
    f = read_gguf(A.dory2_synthetic(seed = 5))
    ids = [5, 77, 301, 12, 450, 9]
    for mode in (:per_loop, :last_loop)
        m4 = load_model(f, DevArray; warm = false, loop_kv = mode)
        st4 = ModelState(m4, DevArray; nctx = 8)
        for k in 1:4
            mk = with_loops(m4, k)
            v = loop_state(st4, m4, mk)
            @test v.aux isa A.LoopView && v.buf === st4.buf && v.x === st4.x && v.logits === st4.logits && v.pos === st4.pos && v.pre === st4.pre
            reset!(v)
            fresh = ModelState(mk, DevArray; nctx = 8)
            got = [Array(forward!(v, mk, id, p - 1)) for (p, id) in enumerate(ids)]
            want = [Array(forward!(fresh, mk, id, p - 1)) for (p, id) in enumerate(ids)]
            @test got == want
            release!(fresh)
            release!(v)
        end
        release!(st4)
        release!(m4)
    end
end

@testitem "state keys are (physical layer, loop): a loops_max = 4 state holds 2 + 4 recurrent states and the k = 2 model's output layers find their own" setup = [Dev, DoryRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    f = read_gguf(A.dory2_synthetic(seed = 5))
    kind(op) = op isa A.HouseholderDeltaNet ? A.RecurrentState : op isa A.Attention ? A.KVCache : Nothing
    for mode in (:per_loop, :last_loop)
        m4 = load_model(f, DevArray; warm = false, loop_kv = mode)
        st4 = ModelState(m4, DevArray; nctx = 8)
        base = keyed_states(st4, m4)
        @test count(s -> s isa A.RecurrentState, unique(objectid, collect(values(base)))) == 2 + 4
        for k in 1:4
            mk = with_loops(m4, k)
            v = loop_state(st4, m4, mk)
            ls, ss = dory_layers(mk), dory_states(v, mk)
            @test all(((l, s),) -> s isa kind(l.op), zip(ls, ss))
            # Two layers read one state exactly when their keys are equal.
            @test all(((((l1, s1), (l2, s2)),) -> s1 isa Nothing || (s1 === s2) == (l1.key == l2.key)), Iterators.product(zip(ls, ss), zip(ls, ss)))
            # The last output layer (block 6, GDP) reads the base's output state, never a recurrent block's.
            @test ss[end] === base[(6, 0)] && all(i -> ss[end] !== base[(2, i)], 1:4)
            release!(v)
        end
        release!(st4)
        release!(m4)
    end
end

@testitem "views: trails grow on the base only, release! on a view leaves the base usable, and release! frees each array once" setup = [Dev, DoryRun] begin
    using AnviLLM, GGUFForge, KernelAbstractions
    A = AnviLLM

    f = read_gguf(A.dory2_synthetic(seed = 5))
    m4 = load_model(f, DevArray; warm = false, loop_kv = :per_loop)
    st4 = ModelState(m4, DevArray; nctx = 16)
    m2 = with_loops(m4, 2)
    v = loop_state(st4, m4, m2)
    # Growing a view's trail would free arrays the base and the other views hold.
    @test_throws "grow trails on the state the views were made from, then remake the views" A.enable_trail!(v, 3)
    A.enable_trail!(st4, 3)
    v = loop_state(st4, m4, m2)
    # The base holds 3 slots: the view's trails need not grow, and it keeps the base's states.
    @test A.enable_trail!(v, 3) === v
    @test A.enable_trail!(v, 2) === v
    base = keyed_states(st4, m4)
    @test all(((l, s),) -> s === base[l.key], zip(dory_layers(m2), dory_states(v, m2)))
    @test_throws "grow trails on the state the views were made from" A.enable_trail!(v, 4)
    # Releasing a view leaves the base usable.
    release!(v)
    forward!(st4, m4, 3, 0)
    @test all(isfinite, Array(st4.logits))
    release!(st4)
    release!(m4)

    # `release!` frees each distinct array of a last_loop state once, its shared KV cache too: `counted` places arrays
    # on the host and counts each one's frees.
    placed, freed = IdDict{Any, Int}(), IdDict{Any, Int}()
    struct Counted{T} <: DenseVector{T}
        a::Vector{T}
    end
    Base.size(c::Counted) = size(c.a)
    Base.getindex(c::Counted, i::Int) = c.a[i]
    Base.setindex!(c::Counted, x, i::Int) = (c.a[i] = x)
    Base.similar(::Counted, ::Type{T}, dims::Dims{1}) where {T} = (c = Counted(Vector{T}(undef, dims)); placed[c] = 1; c)
    KernelAbstractions.get_backend(::Counted) = KernelAbstractions.CPU()
    KernelAbstractions.unsafe_free!(c::Counted) = (freed[c] = get(freed, c, 0) + 1; nothing)
    # The empty arrays `build_state` asks the backend with are not part of the state.
    counted(x) = (c = Counted(collect(x)); isempty(x) || (placed[c] = 1); c)
    ml = load_model(f, DevArray; warm = false, loop_kv = :last_loop)
    st = ModelState(ml, counted; nctx = 8, graphs = false)
    @test length(unique(objectid, filter(s -> s isa A.KVCache, dory_states(st, ml)))) == 2
    release!(st)
    @test !isempty(placed) && freed == placed
    release!(ml)
end

@testitem "loops and loop_kv are refused for other architectures and out of range" setup = [Dev] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    q = first(A.synthetic_ggufs(Val(:qwen35)))
    @test_throws "loops applies to dory2" load_model(q, DevArray; warm = false, loops = 2)
    @test_throws "loop_kv applies to dory2" load_model(q, DevArray; warm = false, loop_kv = :per_loop)
    qm = load_model(q, DevArray; warm = false)
    @test_throws "with_loops needs a dory2 model" with_loops(qm, 1)
    release!(qm)

    f = read_gguf(A.dory2_synthetic(seed = 5))
    @test_throws "loops = 5 is outside 1:4" load_model(f, DevArray; warm = false, loops = 5)
    @test_throws "loops = 3 is outside 1:2" load_model(f, DevArray; warm = false, loops = 3, loops_max = 2)
    @test_throws "loop_kv must be :per_loop or :last_loop" load_model(f, DevArray; warm = false, loop_kv = :every_loop)
    @test_throws "loops_max = 5 exceeds dory2.loop_conditioning.max_loops = 4" load_model(f, DevArray; warm = false, loops_max = 5)
    m = load_model(f, DevArray; warm = false, loops = 2)
    @test_throws "loops = 5 is outside 1:4" with_loops(m, 5)
    @test_throws "loops = 0 is outside 1:4" with_loops(m, 0)
    st = ModelState(m, DevArray; nctx = 8)
    @test_throws "loop_count(mk) = 3 exceeds loop_count(m) = 2" loop_state(st, m, with_loops(m, 3))
    @test_throws "was not built for" loop_state(st, with_loops(m, 3), with_loops(m, 1))
    v = loop_state(st, m, with_loops(m, 1))
    @test_throws "make views from the base state" loop_state(v, m, with_loops(m, 1))
    other = load_model(f, DevArray; warm = false, loops = 2)
    @test_throws "is not a with_loops model of m" loop_state(st, m, other)
    # A state of the same layout whose shared buffers are narrower than the model's blocks need.
    nb = (; st.buf..., dory_h = similar(st.buf.dory_h, 128))
    narrow = ModelState(st.states, nb, st.x, st.h, st.o, st.logits, st.pos, st.row, st.bestv, st.besti, st.nctx, st.sync, st.graphs, st.pre, st.aux)
    @test_throws "its buffer dory_h holds 128 values; mk needs 256" loop_state(narrow, m, with_loops(m, 1))
    # A with_loops model shares m's weights: only m releases them.
    @test_throws "release! that one" release!(with_loops(m, 1))
    release!(v)
    release!(st)
    release!(other)
    release!(m)

    # Out-of-range loops are refused before the loop constants place anything on the device: as many device
    # placements as for a refused loop_kv, which is checked before them too.
    placed = Ref(0)
    counting(x) = (placed[] += 1; DevArray(x))
    @test_throws "loop_kv must be" load_model(f, counting; warm = false, loop_kv = :every_loop)
    before = placed[]
    placed[] = 0
    @test_throws "loops = 5 is outside 1:4" load_model(f, counting; warm = false, loops = 5)
    @test placed[] == before

    # Every tensor is read or refused, naming it and the pinned revision.
    g = A.dory2_synthetic_gguf(seed = 5)
    g.metadata["dory2.loop_adapter_rank"] = UInt32(0)
    @test_throws "does not read: blk.2.loop_adapter_down.weight" load_model(g, DevArray; warm = false)
    @test_throws A.DORY2_REVISION load_model(g, DevArray; warm = false)
    h = A.dory2_synthetic_gguf(seed = 5)
    filter!(t -> t.name != "blk.3.ffn_up.weight", h.tensor_infos)
    empty!(h.index)
    foreach(((i, t),) -> h.index[t.name] = i, pairs(h.tensor_infos))
    @test_throws "lacks the tensor blk.3.ffn_up.weight" load_model(h, DevArray; warm = false)
end

@testitem "dory2 decode with persistent = true equals decode without, bit for bit; a backend without device-scope atomics refuses it" setup = [Dev] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    # Dory blocks have no last matvec, so with a `GridSync` every junction runs as the separate launches it runs without
    # one: the same kernels on the same data, hence the same logits bit for bit.
    f = read_gguf(A.dory2_synthetic(seed = 5))
    m = load_model(f, DevArray; warm = false)
    if A.has_grid_sync(DEV_BACKEND)
        sp = ModelState(m, DevArray; nctx = 16, persistent = true)
        sd = ModelState(m, DevArray; nctx = 16, graphs = false)
        @test !isnothing(sp.sync)
        for (p, id) in enumerate(mod.(7 .* (1:12) .+ 3, 512))
            forward!(sp, m, id, p - 1)
            forward!(sd, m, id, p - 1)
            @test Array(sp.logits) == Array(sd.logits)
        end
        release!(sp)
        release!(sd)
    else
        @test_throws "persistent = true needs device-scope atomics" ModelState(m, DevArray; nctx = 16, persistent = true)
    end
    release!(m)
end

@testitem "per_loop prompt chunks of 1, 3 and 8 leave the state forward! would, within the chunk products' bound" setup = [Dev, Dory2F64, DoryRun] begin
    using AnviLLM, GGUFForge, LinearAlgebra
    A = AnviLLM

    # 12 tokens through `prefill!` in chunks of c = 1, 3 and 8 (F32 caches) against `forward!` one position at a time.
    # Under per_loop every virtual layer keeps its own cache and state, so the two compute the same values and differ
    # only in rounding. Each is within the bound of the "dory2 decode steps" item of its own Float64 pass:
    # ‖h − h64‖ / ‖h64‖ ≤ 2 b(p), b(p) the running maximum over q ≤ p of ‖h32 − h64‖ / ‖h64‖, h32 the Float32 pass with
    # the same chunk schedule (`forward!`: chunk = 1; `prefill!`: chunk = c). The per_loop Float64 pass does not depend
    # on the chunk (to 1e-12, the "Float64 dory2 pass" item), so both bounds are taken against h64 at chunk = 1, and the
    # triangle inequality gives ‖h_c − h_f‖ / ‖h64‖ ≤ 2 (b_1(p) + b_c(p)). The premise holds for the chunk path because
    # its products of at most COLS_MAX = 8 columns are Float32 column products (`cols_project!`, the `:cols` route of
    # every unmeasured shape, which this checks) on every backend, as `forward!`'s are.
    # The recurrent states after the 12 positions (each GDP layer's S and conv) of both runs are checked against the
    # Float64 pass's (`reference_hidden`'s `states`) by the same argument applied to the states: the Float32 pass with
    # the run's chunk schedule rounds the same operations, so its relative state error ‖S32 − S64‖ / ‖S64‖ (S per value
    # head, conv per layer) is the scale Float32 arithmetic reaches in that part of the state, and the run is held to
    # 2 times it (measured headroom, as in the decode item). As b(p) takes the running maximum along
    # positions, the scale of virtual layer il is the largest Float32 state error of the GDP layers up to il (for S, of
    # the same value head): errors carried into a layer's inputs build up along the layers. Under last_loop a chunk of
    # one position is per-token decoding, so c = 1 is checked there too.
    f = read_gguf(A.dory2_synthetic(seed = 5))
    p = A.dory2_params(f.metadata)
    order = A.dory2_conv_order(p)
    ids = mod.(7 .* (1:12) .+ 3, 512)
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    rel(X, h64) = [norm(X[:, t] .- h64[:, t]) / norm(h64[:, t]) for t in axes(h64, 2)]
    function run64(k, mode, c; T = Float64)
        states = Dict{Int, Any}()
        h = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = mode, chunk = c, T, verbose = false, states)
        return h, states
    end
    for mode in (:per_loop, :last_loop)
        m = load_model(f, DevArray; warm = false, loop_kv = mode)
        n = m.nembd
        for k in 1:4
            mk = with_loops(m, k)
            ws = [w for b in blocks(mk) for w in A.few_weights(b)]
            @test !isempty(ws) && all(((w, T),) -> A.product_route(w, T, DEV_BACKEND) === :cols, Iterators.product(ws, 1:(A.COLS_MAX)))
            ref = ModelState(mk, DevArray; nctx = 16, cache_k = F32Format(), cache_v = F32Format())
            Hf = zeros(Float32, n, length(ids))
            for (t, id) in enumerate(ids)
                forward!(ref, mk, id, t - 1)
                Hf[:, t] = Array(A.step_hidden(ref, mk))
            end
            h64, s64 = run64(k, mode, 1)
            h32, s32 = run64(k, mode, 1; T = Float32)
            b1 = accumulate(max, rel(h32, h64))
            fratio = state_ratio(gdp_states(ref, mk, p), s64, s32, order)
            @test fratio <= 1
            for c in (mode === :per_loop ? (1, 3, 8) : (1,))
                st = ModelState(mk, DevArray; nctx = 16, chunk = c, cache_k = F32Format(), cache_v = F32Format())
                Hc, _ = chunked_run(st, mk, ids)
                hc32, sc32 = run64(k, mode, c; T = Float32)
                bound = 2 .* (b1 .+ accumulate(max, rel(hc32, h64)))
                ratio = [norm(Hc[:, t] .- Hf[:, t]) / norm(h64[:, t]) for t in eachindex(ids)] ./ bound
                @test all(<=(1), ratio)
                sratio = state_ratio(gdp_states(st, mk, p), s64, sc32, order)
                @test sratio <= 1
                verbose && println("dory2 chunks $mode k = $k c = $c: hidden / bound up to $(maximum(ratio)), states $sratio (forward! $fratio)")
                release!(st)
            end
            release!(ref)
        end
        release!(m)
    end
end

@testitem "last_loop prompt chunks equal the Float64 pass run with the same chunk schedule" setup = [Dev, Dory2F64, DoryRun] begin
    using AnviLLM, GGUFForge, LinearAlgebra
    A = AnviLLM

    # 20 tokens through `prefill!` in chunks of c = 1, 3, 8, 16 and 64 (F32 caches, two-part chunk products) against the
    # Float64 pass with the state's chunk, which under last_loop is llama.cpp's graph at a ubatch of c: a chunk's loop-i keys
    # replace the cache's before its loop-(i + 1) attention. c = 16 runs 16 + 4 (two `attention!` groups of COLS_MAX
    # positions); c = 64 runs all 20 positions as one chunk where the backend has `has_chunk_matmul` (the tile products
    # and `chunk_attention!` past SHORT_MAX = 16), which is checked; without it the state's chunk is capped at 16.
    # The Float32 and Float64 passes take the state's chunk.
    # The bound is the "dory2 decode steps" item's, with the chunk schedule of the run:
    # - hidden state: ‖h − h64‖ / ‖h64‖ ≤ 2 f b(p), b(p) the running maximum over q ≤ p of ‖h32 − h64‖ / ‖h64‖, h32 the
    #   Float32 pass with the same chunk. f = 1 where every product of the run is a Float32 column product, as h32's are (up
    #   to COLS_MAX = 8 columns on every backend, and every chunk without `has_chunk_matmul`; the premise of the per_loop
    #   chunk item, checked there). Past COLS_MAX with `has_chunk_matmul` the products and `chunk_attention!` take their
    #   inputs as two `Float16` parts, 22 significant bits (`matmul!`, `mma_parts`): each input's rounding is at most
    #   2^-22 = 4u relative where h32 rounds it to u = 2^-24, and each sum's at most 2u (CUDA's tensor cores round
    #   toward zero) where h32's is u, so f = 4. (A second part
    #   below Float16's normal range keeps an absolute 2^-25 instead: this bound takes the relative 4u for every input,
    #   which holds for the normalized inputs of the products here.)
    # - logits (every position's, from `prefill!`'s `logits`): |logit_v − W_v ⋅ h64| ≤ Σ_k |W_vk| |h_k − h64_k| +
    #   γ Σ_k |W_vk h_k|, γ = γ(n + 8): the output head is a Float32 column product (`cols_project!` for a chunk of at
    #   most SHORT_MAX, `matvec!` per position beyond) for every chunk.
    # - `reference_forward`'s top token (`head_top2` of the same h64): the argmax of the run's logits wherever its margin
    #   over the second exceeds twice the logits bound; the guard is checked to admit positions.
    # per_loop, whose Float64 pass does not depend on the chunk, is checked the same way.
    f = read_gguf(A.dory2_synthetic(seed = 5))
    ids = mod.(7 .* (1:20) .+ 3, 512)
    u = 2.0^-24
    tiles = A.has_chunk_matmul(DEV_BACKEND)
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    rel(X, h64) = [norm(X[:, t] .- h64[:, t]) / norm(h64[:, t]) for t in axes(h64, 2)]
    guarded = Ref(0)
    for mode in (:last_loop, :per_loop)
        m = load_model(f, DevArray; warm = false, loop_kv = mode)
        n, nv = m.nembd, m.output.w.M
        W = Dory2F64.weight_rows(f, "output.weight", 0:(nv - 1))
        gamma = (n + 8) * u / (1 - (n + 8) * u)
        for k in 1:4
            mk = with_loops(m, k)
            for c in (1, 3, 8, 16, 64)
                st = ModelState(mk, DevArray; nctx = 32, chunk = c, prefill_parts = 2, cache_k = F32Format(), cache_v = F32Format())
                cs = st.pre.chunk
                @test cs == (tiles ? c : min(c, A.SHORT_MAX))
                H, L = chunked_run(st, mk, ids; logits = true)
                release!(st)
                fct = tiles && c > A.COLS_MAX ? 4 : 1
                h64 = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = mode, chunk = cs, verbose = false)
                h32 = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = mode, chunk = cs, T = Float32, verbose = false)
                ratio = rel(H, h64) ./ (2 .* fct .* accumulate(max, rel(h32, h64)))
                @test all(<=(1), ratio)
                want = W' * h64
                @test maximum(abs, want) > 0.1
                lb = abs.(W)' * abs.(H .- h64) .+ gamma .* (abs.(W)' * abs.(H))
                @test all(abs.(L .- want) .<= lb)
                best, _ = Dory2F64.head_top2(f, h64; targets = nothing)
                for t in eachindex(ids)
                    (i1, l1), (_, l2) = best[t]
                    if l1 - l2 > 2 * maximum(view(lb, :, t))
                        guarded[] += 1
                        @test argmax(view(L, :, t)) - 1 == i1
                    end
                end
                verbose && println("dory2 chunks vs Float64 $mode k = $k c = $c (f = $fct): hidden / bound up to $(maximum(ratio))")
            end
        end
        release!(m)
    end
    verbose && println("dory2 chunks vs Float64: top token checked at $(guarded[]) of $(2 * 4 * 5 * 20) positions")
    @test guarded[] > 0
end

@testitem "a trail rolls back dory2's states to a fresh chunked run's, bit for bit" setup = [Dev, Dory2F64, DoryRun] begin
    using AnviLLM, GGUFForge, LinearAlgebra
    A = AnviLLM

    # A view of a base state with a trail of 3 positions: 8 positions, then a chunk of 3 rolled back to its first j
    # (0 ≤ j ≤ 2), against a fresh state given the 8 positions and the first j of the chunk. Up to position 8 + j the two
    # run the same kernels on the same data: under last_loop a chunk's position attends only to the positions before
    # it, whose keys in the shared cache are the same in both. The next decode step then matches bit for bit.
    # That holds only where the chunk of 3 and the chunk of j run the same kernels in the same order
    # (`same_chunk_order`); the other j are not compared, and at least one j > 0 is.
    # The views made after `enable_trail!(base, 3)` serve a lookup `Speculator` with nmax = 2 (below).
    f = read_gguf(A.dory2_synthetic(seed = 6))
    ids = mod.(13 .* (1:12) .+ 1, 512)
    mk_state(m; nctx = 32) = ModelState(m, DevArray; nctx, chunk = 8, prefill_parts = 2, cache_k = F32Format(), cache_v = F32Format())
    # The speculator drafts from a static lookup cache (`ngram-cache`) made of the plain greedy run's tokens, each
    # two-token n-gram counted twice (the static table's threshold): where a pair of tokens has one follower in that run,
    # the draft is greedy's next token, so verification accepts drafts and later rows of a verification chunk decide
    # tokens.
    prompt = mod.(37 .* (0:31) .+ 5, 512)
    ngen = 16
    u = 2.0^-24
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    rel(X, h64) = [norm(X[:, t] .- h64[:, t]) / norm(h64[:, t]) for t in axes(h64, 2)]
    for mode in (:per_loop, :last_loop)
        m4 = load_model(f, DevArray; warm = false, loop_kv = mode)
        n, nv = m4.nembd, m4.output.w.M
        W = Dory2F64.weight_rows(f, "output.weight", 0:(nv - 1))
        gamma = (n + 8) * u / (1 - (n + 8) * u)
        base = mk_state(m4; nctx = length(prompt) + ngen + 8)
        A.enable_trail!(base, 3)
        @test any(j -> same_chunk_order(m4, 3, j), 1:2)
        for k in 1:4
            mk = with_loops(m4, k)
            v = loop_state(base, m4, mk)
            for j in filter(j -> iszero(j) || same_chunk_order(m4, 3, j), 0:2)
                reset!(v)
                prefill!(v, mk, ids[1:8])
                prefill!(v, mk, ids[9:11], 8)
                A.rollback!(v, j)
                ref = mk_state(mk)
                prefill!(ref, mk, ids[1:8])
                j > 0 && prefill!(ref, mk, ids[9:(8 + j)], 8)
                for (a, b) in zip(recurrent_states(v, mk), recurrent_states(ref, mk))
                    @test Array(a.s) == Array(b.s)
                    @test Array(a.conv) == Array(b.conv)
                end
                for (a, b) in zip(kv_caches(v, mk), kv_caches(ref, mk))
                    w = length(b.k) ÷ b.nslots
                    @test Array(a.k)[1:((8 + j) * w)] == Array(b.k)[1:((8 + j) * w)]
                    @test Array(a.v)[1:((8 + j) * w)] == Array(b.v)[1:((8 + j) * w)]
                end
                forward!(ref, mk, ids[12], 8 + j)
                forward!(v, mk, ids[12], 8 + j)
                @test Array(v.logits) == Array(ref.logits)
                release!(ref)
            end
            @test_throws "no trail slot 3" A.rollback!(v, 3)
            # Plain greedy decoding of the prompt on the view, then speculative decoding of it.
            reset!(v)
            prefill!(v, mk, prompt)
            plain = Int[]
            for pos in length(prompt):(length(prompt) + ngen - 1)
                greedy!(v)
                push!(plain, only(Array(v.row)))
                forward!(v, mk, pos)
            end
            table = A.NgramTable()
            seq = vcat(prompt, plain)
            foreach(_ -> A.ngram_cache_update!(table, seq, length(seq)), 1:2)
            path = joinpath(mktempdir(), "greedy.lcs")
            A.ngram_cache_save(path, table)
            lookup = A.Lookup(["ngram-cache"]; lookup_cache_static = path)
            sp = Speculator(mk, v; nmax = 2, lookup)
            out = [A.start!(sp, prompt)]
            while length(out) < ngen
                append!(out, A.cycle!(sp))
            end
            @test sp.drafted > 0
            mode === :per_loop && @test sp.accepted > 0
            if mode === :per_loop
                # Under per_loop a verification chunk computes what per-token decoding does, so the speculative tokens
                # are plain greedy's up to rounding: both runs' hidden states at the generated positions are within
                # 2 b(p) ‖h64‖ of the Float64 pass (the "dory2 decode steps" bound; b the running maximum of the Float32
                # passes' relative error over the prompt's chunk schedule and over one position at a time, the
                # schedules the two runs take, verification chunks of at most 3 included under per_loop's
                # chunk-independence). Where `greedy_safe` admits a position, both take the Float64 argmax; the
                # tokens are compared up to the first position it does not admit, which must be past half of them.
                seq = vcat(prompt, plain[1:(ngen - 1)])
                h64 = Dory2F64.reference_hidden(f, seq; loops = k, kv_mode = mode, chunk = 8, verbose = false)
                b = accumulate(
                    max, max.(
                        rel(Dory2F64.reference_hidden(f, seq; loops = k, kv_mode = mode, chunk = 1, T = Float32, verbose = false), h64),
                        rel(Dory2F64.reference_hidden(f, seq; loops = k, kv_mode = mode, chunk = 8, T = Float32, verbose = false), h64),
                    )
                )
                cols = length(prompt):length(seq)
                safe, top = greedy_safe(W, h64[:, cols], [2 * b[t] * norm(h64[:, t]) for t in cols]; gamma)
                npre = something(findfirst(!, safe), ngen + 1) - 1
                @test npre > ngen ÷ 2
                @test out[1:npre] == plain[1:npre] == top[1:npre]
                verbose && println("dory2 speculation k = $k: $(sp.drafted) drafted, $(sp.accepted) accepted, equal to greedy over $npre of $ngen")
            else
                # Under last_loop a verification chunk of 1 + d positions gives its later positions the earlier
                # positions' keys of each loop, where per-token decoding gives them the last loop's: the speculative
                # tokens legitimately differ from plain greedy's (as llama.cpp's do), so this only builds and runs.
                @test all(t -> 0 <= t < nv, out)
            end
            release!(sp)
            release!(v)
        end
        release!(base)
        release!(m4)
    end
end

@testitem "dory2 snapshot and restore! continue as an uninterrupted run, bit for bit" setup = [Dev, DoryRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    # A view of a base state: 5 positions, a snapshot, 7 other tokens (they move the recurrent states and overwrite the
    # caches past the snapshot), `restore!`, then 6 positions and a decode step, against the same without the detour.
    f = read_gguf(A.dory2_synthetic(seed = 5))
    ids = mod.(13 .* (1:12) .+ 1, 512)
    other = mod.(5 .* (1:7) .+ 2, 512)
    for mode in (:per_loop, :last_loop), c in (1, 3, 8)
        m4 = load_model(f, DevArray; warm = false, loop_kv = mode)
        base = ModelState(m4, DevArray; nctx = 16, chunk = c, prefill_parts = 2, cache_k = F32Format(), cache_v = F32Format())
        for k in 1:4
            mk = with_loops(m4, k)
            v = loop_state(base, m4, mk)
            reset!(v)
            prefill!(v, mk, ids[1:5])
            fresh = Array(prefill!(v, mk, ids[6:11], 5))
            @test maximum(abs, fresh) > 0.1
            forward!(v, mk, ids[12], 11)
            fresh_next = Array(v.logits)
            reset!(v)
            prefill!(v, mk, ids[1:5])
            snap = snapshot(v)
            prefill!(v, mk, other, 5)
            restore!(v, snap)
            @test Array(prefill!(v, mk, ids[6:11], 5)) == fresh
            forward!(v, mk, ids[12], 11)
            @test Array(v.logits) == fresh_next
            release!(v)
        end
        release!(base)
        release!(m4)
    end
end

@testitem "a dory2 snapshot transfers only to and from a state of its own loop count" setup = [Dev] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    f = read_gguf(A.dory2_synthetic(seed = 5))
    m4 = load_model(f, DevArray; warm = false, loop_kv = :per_loop)
    base = ModelState(m4, DevArray; nctx = 16, chunk = 8)
    v2, v3 = (loop_state(base, m4, with_loops(m4, k)) for k in (2, 3))
    # The arrays a snapshot of `st` copies, as they are now.
    contents(st) = (out = []; A.saved_state((st.states, st.aux), st.nctx, a -> (push!(out, Array(a)); a)); out)
    reset!(base)
    s4 = snapshot(base)
    prefill!(v2, with_loops(m4, 2), [3, 1, 4, 1, 5])
    s2 = snapshot(v2)
    before = contents(base)
    for (dst, src) in ((v2, s4), (base, s2), (v3, s2))
        @test_throws "a snapshot holds the state of one model and loop count" restore!(dst, src)
    end
    @test_throws "a snapshot holds the state of one model and loop count" snapshot!(s4, v2)
    @test_throws "a snapshot holds the state of one model and loop count" snapshot!(s2, v3)
    # A mismatch is found before anything is copied.
    @test contents(base) == before
    @test restore!(v2, s2) === v2 && snapshot!(s4, base) === s4
    foreach(release!, (s4, s2, v2, v3, base, m4))
    # Nothing is copied when a later part of the layout differs, though an earlier part matches.
    r(x) = A.RecurrentState(fill(Float32(x), 2), fill(Float32(x), 2))
    dst, src = ([r(0)], [r(0), r(0)]), ([r(1)], [r(1)])
    @test_throws "a snapshot holds the state of one model and loop count" A.transfer_state!(dst, src)
    @test dst[1][1].conv == zeros(Float32, 2)
end

@testitem "dory2 greedy decoding is deterministic and agrees across chunk sizes 1, 8 and 64 with two-part chunk products, over Float32 and Float16 caches" setup = [Dev, Dory2F64, DoryRun] begin
    using AnviLLM, GGUFForge, LinearAlgebra
    A = AnviLLM

    # A 20-token prompt prefilled in chunks of c on a fresh state (two-part chunk products, F32 and then F16 caches),
    # then 8 greedy decode steps, twice for each c: the tokens and the last logits repeat bit for bit. A chunk of 64
    # runs the prompt as one chunk of 20 positions where the backend has `has_chunk_matmul` (the tile products and
    # `chunk_attention!` past SHORT_MAX = 16, or `tensor_chunk_attention!` over F16 caches where the backend has it),
    # which is checked; without it the state's chunk is capped at 16, which runs it as 16 + 4.
    # Each run is compared with its own Float64 pass `h64′`: the run's tokens, with the keys and values its caches hold
    # in place of the pass's own (`reference_hidden`'s `cells`), so the cache's rounding is the run's and not a term of
    # the bound. The run's hidden state is then within E = 2 f b(p) ‖h64′‖ of it (the bound of the "last_loop prompt
    # chunks" item: b the running maximum of the relative error of the Float32 passes over Float32 cells, the prompt in
    # chunks of c and the decoded positions one at a time; f = 4 where a chunk's products take two `Float16` parts,
    # else 1), and each cached key and value within half a cache ulp plus 2 f b(p) ‖k64′‖ of the pass's (‖k64′‖ the
    # norm of its position's keys or values); as the Float64 pass follows the stored cells, that check is the only one
    # that sees a wrong stored cell, and a cell error below its tolerance is not detected. A position is admitted where
    # `greedy_safe` admits it for all three runs and their Float64 argmaxes agree; up to the first that is not, which
    # must be past half of them, every run takes its Float64 argmax.
    f = read_gguf(A.dory2_synthetic(seed = 7))
    d = Dory2F64.dory2_shape(f.metadata)
    prompt = mod.(11 .* (1:20) .+ 5, 512)
    ngen = 8
    N = length(prompt) + ngen - 1
    u = 2.0^-24
    tiles = A.has_chunk_matmul(DEV_BACKEND)
    fp = tiles ? 4 : 1
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    rel(X, h64) = [norm(X[:, t] .- h64[:, t]) / norm(h64[:, t]) for t in axes(h64, 2)]
    m = load_model(f, DevArray; warm = false, loop_kv = :per_loop)
    n, nv = m.nembd, m.output.w.M
    W = Dory2F64.weight_rows(f, "output.weight", 0:(nv - 1))
    gamma = (n + 8) * u / (1 - (n + 8) * u)
    # The virtual layer (0-based, `reference_hidden`'s cache slot under per_loop) of a layer's state key in a model of
    # k loops: `(L, 0)` for an input or output layer L, `(L, i)` for the recurrent layer L in loop i.
    function virtual_layer((L, i), k)
        L < d.ninput && return L
        L < d.ninput + d.nrec && return d.ninput + (i - 1) * d.nrec + L - d.ninput
        return d.ninput + k * d.nrec + L - d.ninput - d.nrec
    end
    # Whether a chunk of more than SHORT_MAX positions attends every cache of a state with `tensor_chunk_attention!`.
    takes_tc(st) = all(x -> !A.mma_products(DEV_BACKEND) && A.tensor_chunk_attention(DEV_BACKEND, x.k, x.v, 0, d.hd, d.nh, d.nkv, 2), kv_caches(st))
    kv_caches(st) = [x for ss in st.states for ls in ss for x in ls if x isa A.KVCache]
    function generate(mk, c, cache, k)
        st = ModelState(mk, DevArray; nctx = 32, chunk = c, prefill_parts = 2, cache_k = cache, cache_v = cache)
        @test st.pre.chunk == (tiles ? c : min(c, A.SHORT_MAX))
        @test takes_tc(st) == (get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") == "cuda" && cache isa F16Format)
        prefill!(st, mk, prompt)
        out = Int[]
        for p in length(prompt):(length(prompt) + ngen - 1)
            greedy!(st)
            push!(out, only(Array(st.row)))
            forward!(st, mk, p)
        end
        logits = Array(st.logits)
        w = d.hd * d.nkv
        cells = Dict{Int, Any}()
        for (layers, ss) in zip(mk.kinds, st.states), (layer, ls) in zip(layers, ss), (s, x) in zip(layer, ls)
            x isa A.KVCache || continue
            @test x.nslots >= N
            K, V = (reshape(Array(a)[1:(w * N)], w, N) for a in (x.k, x.v))
            cells[virtual_layer(A.state_key(s.block), k)] = (; K, V, K64 = zeros(w, N), V64 = zeros(w, N))
        end
        release!(st)
        return out, logits, cells
    end
    for cache in (F32Format(), F16Format()), k in 1:4
        mk = with_loops(m, k)
        runs = Dict{Int, Any}()
        for c in (1, 8, 64)
            out, logits, cells = generate(mk, c, cache, k)
            @test generate(mk, c, cache, k)[1:2] == (out, logits)
            @test all(t -> 0 <= t < nv, out)
            runs[c] = (; out, cells)
        end
        seq = vcat(prompt, runs[1].out[1:(ngen - 1)])
        h64 = Dory2F64.reference_hidden(f, seq; loops = k, kv_mode = :per_loop, chunk = 1, verbose = false)
        h32(c, ids) = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = :per_loop, chunk = c, T = Float32, verbose = false)
        e1 = rel(h32(1, seq), h64)
        b = accumulate(max, reduce((x, y) -> max.(x, y), (vcat(rel(h32(c, prompt), h64[:, eachindex(prompt)]), e1[(length(prompt) + 1):end]) for c in (8, 64)); init = e1))
        cols = length(prompt):N
        admitted = trues(length(cols))
        tops = Dict{Int, Vector{Int}}()
        for c in (1, 8, 64)
            (; out, cells) = runs[c]
            h64c = Dory2F64.reference_hidden(f, vcat(prompt, out[1:(ngen - 1)]); loops = k, kv_mode = :per_loop, chunk = 1, verbose = false, cells)
            within(X, X64, t) = all(abs(x - y) <= eps(eltype(X)(abs(y))) / 2 + 2 * fp * b[t] * norm(view(X64, :, t)) for (x, y) in zip(view(X, :, t), view(X64, :, t)))
            @test all(within(X, X64, t) for e in values(cells) for (X, X64) in ((e.K, e.K64), (e.V, e.V64)) for t in 1:N)
            safe, tops[c] = greedy_safe(W, h64c[:, cols], [2 * fp * b[t] * norm(h64c[:, t]) for t in cols]; gamma)
            admitted .&= safe
        end
        admitted .&= tops[1] .== tops[8] .== tops[64]
        npre = something(findfirst(!, admitted), ngen + 1) - 1
        @test npre > ngen ÷ 2
        @test all(runs[c].out[1:npre] == tops[c][1:npre] for c in (1, 8, 64))
        verbose && println("dory2 greedy across chunks, $cache, k = $k: compared $npre of $ngen tokens, $(length(unique(runs[1].out))) distinct")
    end
    release!(m)
end

@testitem "a dory2 prompt chunk of 260 positions on CUDA's default takes the int8 product for the weights prompt_route names, each within int8_bound of the Float64 product of its activations" setup = [Dev, ProductBound, DoryRun] skip = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu") != "cuda" begin
    using AnviLLM, GGUFForge
    A = AnviLLM
    PB = ProductBound
    ext = Base.get_extension(A, :AnviLLMCUDAExt)

    # Runs `f()` with `hook(y, w, x, pair, fmt, K, M, T, ldy, yoff)` called after every int8 product: CUDA's method of
    # `packed_int8_matmul!` is redefined from its source text with the call added, and again from the text afterwards.
    function with_int8_hook(f, hook)
        text = read(joinpath(pkgdir(A), "ext", "AnviLLMCUDAExt.jl"), String)
        def = Meta.parse(only(collect(eachmatch(r"^AnviLLM\.packed_int8_matmul!\(.*?\) =\n.*?$"ms, text))).match)
        body = quote
            r = $(def.args[2])
            $hook(y, w, x, pair, fmt, K, M, T, ldy, yoff)
            r
        end
        Core.eval(ext, Expr(:(=), def.args[1], body))
        try
            return Base.invokelatest(f)
        finally
            Core.eval(ext, def)
        end
    end

    # Under per_loop, 260 tokens as one chunk of a state made with the defaults. The weights take Q4_K, Q6_K, Q8_0 and
    # Q5_K in turn: `int8_shape` takes the products of more than 256 rows and 16 blocks at 260 columns (the MLPs' `up`
    # of 512 rows and the delta layers' key and value projections of 384), and Q5_K has no int8 product.
    f = read_gguf(A.dory2_synthetic(seed = 5, formats = (:Q4_K, :Q6_K, :Q8_0, :Q5_K)))
    m = load_model(f, DevArray; warm = false)
    T = 260
    ids = mod.(7 .* (1:T) .+ 3, 512)
    st = ModelState(m, DevArray; nctx = 512, chunk = T)
    @test st.pre.int8 && st.pre.parts == 1 && st.pre.chunk == T
    ws = unique(w -> pointer(w.data), [w for b in blocks(m) for w in A.few_weights(b)])
    named = Set(pointer(w.data) for w in ws if A.prompt_route(st.pre, w, T) === :tile8)
    @test all(w -> w.M > 256, filter(w -> pointer(w.data) in named, ws))
    @test Set(nameof(typeof(w.fmt)) for w in ws if pointer(w.data) in named) == Set((:Q4KFormat, :Q6KFormat, :Q8_0Format))
    @test any(w -> w.M > 256 && w.fmt isa A.Q5KFormat, ws)
    recs = []
    record(y, w, x, pair, fmt, K, M, Tw, ldy, yoff) =
        push!(recs, PB.product_record(length(recs) + 1, y, A.QWeight(w, fmt, K, M), x, Tw, :tile8, pair, ldy, yoff, 1))
    with_int8_hook(() -> prefill!(st, m, ids), record)
    # Every loop runs the recurrent layers' products again: more products than weights, all of the whole chunk.
    @test Set(pointer(r.w.data) for r in recs) == named
    @test length(recs) > length(named) && all(r -> r.T == T, recs)
    ratios = map(PB.product_check, recs)
    @info "dory2 prompt chunk: int8 products, and the largest error / int8_bound" length(recs) maximum(ratios)
    @test all(<=(1), ratios)
    @test maximum(ratios) >= 0.1
    release!(st)
    release!(m)
end

@testsnippet LoopDraftRun begin
    using AnviLLM

    # A per_loop dory2 model of 4 loops, its state with chunk 8, and a `LoopDraft` on it for `nmax` drafts.
    function loop_draft_setup(f, nctx, nmax)
        m = load_model(f, DevArray; warm = false, loop_kv = :per_loop)
        st = ModelState(m, DevArray; nctx, chunk = 8)
        return m, st, LoopDraft(m, st; nmax)
    end
    # `ngen` tokens of plain greedy decoding after `prompt` on a state of its own.
    function plain_greedy(m, prompt, ngen, nctx)
        st = ModelState(m, DevArray; nctx, chunk = 8)
        prefill!(st, m, prompt)
        out = Int[]
        for pos in length(prompt):(length(prompt) + ngen - 1)
            greedy!(st)
            push!(out, only(Array(st.row)))
            forward!(st, m, pos)
        end
        release!(st)
        return out
    end
    # Every recurrent state, and the first `npos` positions of every cache.
    function state_values(st, m, npos)
        rs = [(Array(r.conv), Array(r.s)) for r in recurrent_states(st, m)]
        kv = [(Array(c.k)[1:(npos * (length(c.k) ÷ c.nslots))], Array(c.v)[1:(npos * (length(c.v) ÷ c.nslots))]) for c in kv_caches(st, m)]
        return rs, kv
    end
end

@testitem "a LoopDraft speculator decodes plain greedy's tokens for 1 to 4 drafts, and its chunks and states equal a run without the drafter, bit for bit" setup = [Dev, DoryRun, LoopDraftRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    # The drafts are steps of the one-loop model on the target's own states. What a cycle leaves must not depend on
    # them: each verification chunk's logits, and the recurrent states and caches at the end, are those of a state that
    # ran the same chunks and rollbacks and no draft step (data movement, so bit for bit). The seeded model rejects
    # drafts; the unseeded one (zero weights, every logit equal) chooses token 0 at every loop count and keeps them all.
    # A context that ends with the last decoded position (`tight`) leaves the last cycles fewer positions than `nmax`
    # drafts and the token after them: they draft what fits.
    prompt = mod.(37 .* (0:31) .+ 5, 512)
    ngen = 24
    for (seed, all_kept) in ((6, false), (nothing, true))
        f = read_gguf(A.dory2_synthetic(; seed))
        for (nmax, tight) in ((1, false), (2, false), (3, false), (4, false), (4, true))
            nctx = length(prompt) + ngen + (tight ? 0 : 8)
            clipped = false
            m, st, head = loop_draft_setup(f, nctx, nmax)
            V = m.output.w.M
            plain = plain_greedy(m, prompt, ngen, nctx)
            sp = Speculator(m, head, st; nmax)
            ref = ModelState(m, DevArray; nctx, chunk = 8)
            A.enable_trail!(ref, nmax + 1)
            lbuf = DevArray(zeros(Float32, V * (nmax + 1)))
            out = [A.start!(sp, prompt)]
            prefill!(ref, m, prompt)
            last_end = length(prompt)
            while length(out) < ngen
                n, drafted, accepted, last_token = sp.n, sp.drafted, sp.accepted, sp.rows[end]
                append!(out, A.cycle!(sp))
                k, a = sp.drafted - drafted, sp.accepted - accepted
                @test k == min(nmax, nctx - 1 - n)
                clipped |= k < nmax
                chunk = [last_token; Int.(Array(sp.drafts)[1:k])]
                prefill!(ref, m, chunk, n; logits = lbuf)
                @test Array(sp.logits)[1:(V * (k + 1))] == Array(lbuf)[1:(V * (k + 1))]
                a < k && A.rollback!(ref, a + 1)
                last_end = n + k + 1
            end
            @test out[1:ngen] == plain
            @test sp.drafted > 0
            @test clipped == tight
            all_kept ? (@test sp.accepted == sp.drafted) : (@test sp.accepted < sp.drafted)
            A.settle!(sp, sp.n)
            @test state_values(st, m, last_end) == state_values(ref, m, last_end)
            foreach(release!, (sp, head, ref, st, m))
        end
    end
end

@testitem "LoopDraft speculation at 2, 3 and 4 loops leaves the tokens, the settled states and the next step's logits of stepped decoding, within the Float32 rounding of the Float64 pass" setup = [Dev, Dory2F64, DoryRun] begin
    using AnviLLM, GGUFForge, LinearAlgebra
    A = AnviLLM

    # `generate!` with a `LoopDraft` on the target of k loops (the views of 2 and 3 loops and the state's own 4), settled
    # at all but the last token (`settle!`), then one `forward!` of that token; against `forward!` of the same tokens
    # one position at a time on a state of its own, and against the Float64 pass of those tokens (F32 caches).
    #
    # Every value the settled state holds was written by `prefill!` chunks of at most `nmax + 1 ≤ COLS_MAX` positions
    # (the prompt's chunks of 8 and the cycles' chunks; the drafter's steps are undone or overwritten, which is data
    # movement and checked bit for bit by the item above). Such a chunk computes per position what `forward!` computes,
    # in Float32 with its sums in another order, so both runs round the operations of the Float32 pass h32
    # (`reference_hidden` with `T = Float32`), which under per_loop is the same for every chunk schedule. By the
    # argument of the "dory2 decode steps" and "per_loop prompt chunks" items each run is then within 2 b(p) of the
    # Float64 pass, b(p) the running maximum over q ≤ p of ‖h32 − h64‖ / ‖h64‖ (2 is those items' measured headroom):
    # - tokens: where the Float64 logits' top-two margin exceeds what an error of 2 b(p) ‖h64‖ in the hidden state can
    #   move them (`greedy_safe`), the speculator and the stepped run both choose the Float64 argmax;
    # - the hidden state h of the step after the settled state: ‖h − h64‖ / ‖h64‖ ≤ 2 b for each run, so
    #   ‖h_spec − h_step‖ / ‖h64‖ ≤ 4 b by the triangle inequality;
    # - its logits: the head's product of the hidden state the run produced,
    #   |logit_v − W_v ⋅ h64| ≤ Σ_k |W_vk| |h_k − h64_k| + γ Σ_k |W_vk h_k|, γ = γ(n + 8), for each run, so
    #   |logit_spec − logit_step| ≤ Σ_k |W_vk| |h_spec − h_step|_k + γ Σ_k |W_vk| (|h_spec| + |h_step|)_k;
    # - the recurrent states after that step (each GDP layer's S per value head and conv): within 2 times the Float32
    #   pass's own relative state error, taken as the largest over the layers up to the state's (`state_ratio`).
    # The caches have no Float64 counterpart here; the step's attention reads every position of them.
    # With this seed and prompt each count keeps some drafts and rejects others.
    f = read_gguf(A.dory2_synthetic(seed = 3))
    p = A.dory2_params(f.metadata)
    order = A.dory2_conv_order(p)
    prompt = mod.(37 .* (0:15) .+ 5, 512)
    ngen, nctx = 16, 40
    u = 2.0^-24
    verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1"
    m = load_model(f, DevArray; warm = false, loop_kv = :per_loop)
    st = ModelState(m, DevArray; nctx, chunk = 8, cache_k = F32Format(), cache_v = F32Format())
    head = LoopDraft(m, st; nmax = 3)
    n, nv = m.nembd, m.output.w.M
    W = Dory2F64.weight_rows(f, "output.weight", 0:(nv - 1))
    gamma = (n + 8) * u / (1 - (n + 8) * u)
    for (k, nmax) in ((2, 1), (3, 2), (4, 3))
        mk = k == 4 ? m : with_loops(m, k)
        sk = k == 4 ? st : loop_state(st, m, mk)
        ws = [w for b in blocks(mk) for w in A.few_weights(b)]
        @test all(((w, T),) -> A.product_route(w, T, DEV_BACKEND) === :cols, Iterators.product(ws, 1:(A.COLS_MAX)))
        sp = Speculator(mk, head, sk; nmax)
        out = generate!(sp, prompt, ngen)
        @test length(out) == ngen && 0 < sp.accepted < sp.drafted
        ids = [prompt; out]
        T = length(ids)
        A.settle!(sp, T - 1)
        forward!(sk, mk, ids[T], T - 1)
        hs, ls, ss = Float64.(Array(A.step_hidden(sk, mk))), Float64.(Array(sk.logits)), gdp_states(sk, mk, p)

        ref = ModelState(mk, DevArray; nctx, cache_k = F32Format(), cache_v = F32Format())
        picks = map(enumerate(ids)) do (t, id)
            forward!(ref, mk, id, t - 1)
            argmax(Array(ref.logits)) - 1
        end
        hf, lf, sf = Float64.(Array(A.step_hidden(ref, mk))), Float64.(Array(ref.logits)), gdp_states(ref, mk, p)

        s64, s32 = Dict{Int, Any}(), Dict{Int, Any}()
        h64 = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = :per_loop, chunk = 1, verbose = false, states = s64)
        h32 = Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = :per_loop, chunk = 1, T = Float32, verbose = false, states = s32)
        @test h32 == Dory2F64.reference_hidden(f, ids; loops = k, kv_mode = :per_loop, chunk = nmax + 1, T = Float32, verbose = false)
        b = accumulate(max, [norm(h32[:, t] .- h64[:, t]) / norm(h64[:, t]) for t in 1:T])

        # The hidden state at position t chooses token t + 1: `out` is the choices at the prompt's end and after.
        chosen = length(prompt):(T - 1)
        safe, top = greedy_safe(W, h64[:, chosen], [2 * b[t] * norm(h64[:, t]) for t in chosen]; gamma)
        @test count(safe) > ngen ÷ 2
        @test all(i -> !safe[i] || out[i] == top[i] == picks[chosen[i]], eachindex(out))

        x64 = h64[:, T]
        hidden = [norm(h .- x64) / norm(x64) / (2 * b[T]) for h in (hs, hf)]
        @test all(<=(1), hidden)
        between = norm(hs .- hf) / norm(x64) / (4 * b[T])
        @test between <= 1
        aW = abs.(W)'
        @test all(l -> all(abs.(l[1] .- W' * x64) .<= aW * abs.(l[2] .- x64) .+ gamma .* (aW * abs.(l[2]))), ((ls, hs), (lf, hf)))
        @test all(abs.(ls .- lf) .<= aW * abs.(hs .- hf) .+ gamma .* (aW * (abs.(hs) .+ abs.(hf))))
        states = [state_ratio(s, s64, s32, order) for s in (ss, sf)]
        @test all(<=(1), states)
        verbose && println("loop draft k = $k: $(sp.accepted) of $(sp.drafted) drafts kept, $(count(safe)) of $ngen tokens safe, hidden / bound $hidden, between the runs $between, states $states")
        foreach(release!, (sp, ref))
        k == 4 || release!(sk)
    end
    foreach(release!, (head, st, m))
end

@testitem "a sampled LoopDraft speculator repeats from its seed and equals the rejection rule applied by hand to the one-loop model's steps" setup = [Dev, DoryRun, LoopDraftRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    f = read_gguf(A.dory2_synthetic(seed = 6))
    prompt = mod.(37 .* (0:31) .+ 5, 512)
    ngen, nmax, seed = 20, 2, 11
    nctx = length(prompt) + ngen + 8
    sampling = SamplingParams(temperature = 0.7, top_k = 0, top_p = 1, min_p = 0)
    function speculated()
        m, st, head = loop_draft_setup(f, nctx, nmax)
        sp = Speculator(m, head, st; nmax, sampling, seed)
        out = generate!(sp, prompt, ngen)
        stats = (sp.drafted, sp.accepted)
        foreach(release!, (sp, head, st, m))
        return out, stats
    end
    out, stats = speculated()
    @test speculated() == (out, stats)
    @test stats[1] > 0

    # By hand: the first token from the target's sampler, then per cycle the proposals of the one-loop view
    # (`propose!`), the target's chunk and `verify!`, with the streams of a `Rejection` of the same seed.
    m, st, head = loop_draft_setup(f, nctx, nmax)
    V = m.output.w.M
    r = Rejection(sampling, st.logits, nmax; seed)
    lbuf, next = DevArray(zeros(Float32, V * (nmax + 1))), DevArray(zeros(Int32, nmax + 1))
    prefill!(st, m, prompt)
    sample!(st.row, st.logits, r.target, prompt)
    want = [Int(only(Array(st.row)))]
    history = [Int.(prompt); want]
    let n = length(prompt)
        while length(want) < ngen
            A.save_trail!(head.st, 0)
            drafts = Int[]
            for i in 1:nmax
                forward!(head.st, head.model, isone(i) ? want[end] : drafts[end], n + i - 1)
                propose!(head.st.row, r, i, head.st.logits, history)
                push!(drafts, Int(only(Array(head.st.row))))
            end
            A.rollback!(head.st, 0)
            prefill!(st, m, [want[end]; drafts], n; logits = lbuf)
            a, extra = verify!(next, r, lbuf, drafts, history)
            a < nmax && A.rollback!(st, a + 1)
            new = [drafts[1:a]; extra]
            append!(want, new)
            append!(history, new)
            n += a + 1
        end
    end
    @test out == want[1:ngen]
    foreach(release!, (head, st, m))
end

@testitem "LoopDraft and its Speculator refuse last_loop, a one-loop target, another model's drafter, a state without chunk buffers, a stale view and a trail too short; save_trail! and rollback! restore a view's states bit for bit" setup = [Dev, DoryRun, LoopDraftRun] begin
    using AnviLLM, GGUFForge
    A = AnviLLM

    f = read_gguf(A.dory2_synthetic(seed = 6))
    ml = load_model(f, DevArray; warm = false, loop_kv = :last_loop)
    sl = ModelState(ml, DevArray; nctx = 32, chunk = 8)
    @test_throws "a loop draft needs loop_kv = :per_loop" LoopDraft(ml, sl)
    foreach(release!, (sl, ml))

    m, st, head = loop_draft_setup(f, 32, 2)
    @test_throws "nmax = 0 must be at least 1" LoopDraft(m, st; nmax = 0)
    @test_throws "st is a view" LoopDraft(m, head.st)
    @test_throws "draft_max = 3 must be between 0 and nmax = 2" Speculator(m, head, st; nmax = 2, draft_max = 3)
    @test_throws "nmax = -1 must not be negative" Speculator(m, head, st; nmax = -1)
    bare = ModelState(m, DevArray; nctx = 32)
    @test_throws "the target's state has no chunk buffers: make it with ModelState(m, to_device; chunk)" Speculator(m, head, bare; nmax = 2)
    release!(bare)
    @test_throws "do not fit the state's chunk of 8" Speculator(m, head, st; nmax = 8)
    @test_throws "the loop draft's trail is shorter than nmax + 1 = 5 slots" Speculator(m, head, st; nmax = 4)
    @test_throws "the target runs one loop, as the loop draft does" Speculator(head.model, head, head.st; nmax = 2)
    other = load_model(f, DevArray; warm = false, loop_kv = :per_loop)
    so = ModelState(other, DevArray; nctx = 32, chunk = 8)
    @test_throws "the loop draft was made for another model" Speculator(other, head, so; nmax = 2)
    foreach(release!, (so, other))

    # The states a draft step changes are exactly those `rollback!` on the view puts back.
    ids = mod.(13 .* (1:9) .+ 1, 512)
    prefill!(st, m, ids[1:8])
    before = state_values(st, m, 8)
    A.save_trail!(head.st, 0)
    forward!(head.st, head.model, ids[9], 8)
    changed = state_values(st, m, 8)
    @test changed[1] != before[1]
    @test changed[2] == before[2]
    A.rollback!(head.st, 0)
    @test state_values(st, m, 8) == before
    @test_throws "no trail slot 3: the trail holds 3 slots" A.save_trail!(st, 3)

    # A trail grown after the drafter was made replaces the states its view holds.
    A.enable_trail!(st, 6)
    @test_throws "the loop draft's state is not a view of the target's state as it is now" Speculator(m, head, st; nmax = 2)
    foreach(release!, (head, st, m))
end
