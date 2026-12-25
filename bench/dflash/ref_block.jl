# A Float64 host reference of one DFlash drafter block from a llama-server dump of the injected target features, with
# every intermediate tensor written for comparison with llama.cpp's and AnviLLM's.
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/ref_block.jl TARGET DRAFTER
#
# DUMP is the dump directory (features.bin, lattice.bin; teacher_features.jl describes them). The weights come from
# the GGUF files through ggml's own dequantizers (test/ggml_ref.jl); the graph is test/dflash_tests.jl's `DFlashRef`
# transcription, evaluated layer by layer with its intermediates kept. The block is `[anchor; mask × n]` at
# `pos0 .. pos0 + n` (lattice.bin's header), attending to the features of positions `0 .. pos0 - 1` injected at their
# positions. No GPU package is loaded.
#
# Writes REF (DUMP/ref by default)/NAME.bin for each tensor, named as llama.cpp's graph names them (`noise_norm-0`,
# `Qcur-0` normed and rotated, `kqv_out-0`, `l_out-4`, `result_norm`, `result_output`, `dflash2_lattice`, ...): four
# Int32 dimensions, then the values as Float32 in that column-major shape. Prints the reference walk and, per lattice
# row, the shared candidates and the largest score difference against llama.cpp's lattice.
using AnviLLM, GGUFForge, LinearAlgebra, Printf
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "ggml_ref.jl"))

# test/dflash_tests.jl's `DFlashRef` test module, evaluated as a plain module.
let ex = Meta.parseall(read(joinpath(@__DIR__, "..", "..", "test", "dflash_tests.jl"), String))
    i = findfirst(e -> Meta.isexpr(e, :macrocall) && e.args[1] === Symbol("@testmodule") && e.args[3] === :DFlashRef, ex.args)
    Core.eval(Main, Expr(:module, true, :DFlashRef, ex.args[i].args[4]))
end
const R = DFlashRef

const DUMP = ENV["DUMP"]
const REF = get(ENV, "REF", joinpath(DUMP, "ref"))

# Rows `rows` (0-based) of weight `name` of `f` as a Float64 `length(rows) × K` matrix, from ggml's dequantizer.
function weight_rows(f, name, rows)
    raw = GGUFForge.raw_tensor_bytes(f, name)
    meta = GGUFForge.tensor_meta(f, name)
    K = meta.dims[end]
    fmt = AnviLLM.quant_format(meta.dtype)
    # A BF16 row may be shorter than the format's block of 32 values (the selector tables' rank).
    rowbytes = meta.dtype === Symbol("Core.BFloat16") ? 2K : K ÷ AnviLLM.block_elems(fmt) * AnviLLM.block_bytes(fmt)
    W = Matrix{Float64}(undef, length(rows), K)
    for (i, r) in enumerate(rows)
        W[i, :] .= ggml_row(raw, meta.dtype, r * rowbytes, K, rowbytes)
    end
    return W
end
nrows(f, name) = GGUFForge.tensor_meta(f, name).dims[end - 1]
weight(f, name) = weight_rows(f, name, 0:(nrows(f, name) - 1))
# `tensor_data` is shaped with the dimensions reversed (its first is ggml's last): permuting back gives the file's
# element order, the one llama.cpp indexes. With CONV_BASE_ORDER=tensor_data the conv bases take the order of
# `vec(collect(tensor_data))` instead.
vec64(f, name) = (a = GGUFForge.tensor_data(f, name); Float64.(vec(permutedims(a, ndims(a):-1:1))))
base64(f, name) = get(ENV, "CONV_BASE_ORDER", "file") == "tensor_data" ? Float64.(vec(collect(GGUFForge.tensor_data(f, name)))) : vec64(f, name)

function save(name, A)
    d = Int32[size(A)...; ones(Int32, 4 - ndims(A))]
    open(joinpath(REF, name * ".bin"), "w") do io
        write(io, d)
        write(io, Float32.(vec(A)))
    end
    return A
end

function main(target, drafter)
    mkpath(REF)
    tf, df = read_gguf(target), read_gguf(drafter)
    md = df.metadata
    key(k) = md["dflash." * k]
    E, hd, nh, nkv = Int(key("embedding_length")), Int(key("attention.key_length")), Int(key("attention.head_count")), Int(key("attention.head_count_kv"))
    eps, base, window = Float64(key("attention.layer_norm_rms_epsilon")), Float64(key("rope.freq_base")), Int(key("attention.sliding_window"))
    group, kernel, k = Int(key("conv_group_size")), Int(key("conv_kernel_size")), Int(key("selector_top_k"))
    causal = Bool(key("attention.causal"))
    nl = Int(key("block_count"))
    mask = Int(md["tokenizer.ggml.mask_token_id"])
    L = read_lattice(joinpath(DUMP, "lattice.bin"))
    pos0, n = L.pos0, L.n
    T = n + 1
    F = Float64.(llama_features(joinpath(DUMP, "features.bin"), GGUFForge.tensor_meta(df, "fc.weight").dims[end], pos0))
    @printf("REF block at pos0 %d, anchor %d, mask %d, %d masks; %d context positions\n", pos0, L.anchor, mask, n, pos0)
    flush(stdout)

    t0 = time()
    G = weight(df, "fc.weight") * F
    G = reduce(hcat, R.rmsnorm(c, vec64(df, "enc.output_norm.weight"), eps) for c in eachcol(G))
    GC.gc()
    emb = weight_rows(tf, "token_embd.weight", [L.anchor, mask])
    x = save("inp_noise_embd", hcat(emb[1, :], repeat(emb[2, :], 1, n)))
    bpos = pos0 .+ (0:n)
    cpos = 0:(pos0 - 1)
    for il in 0:(nl - 1)
        p = "blk.$il."
        W(s) = weight(df, p * s * ".weight")
        Wk, Wv, qn, kn = W("attn_k"), W("attn_v"), vec64(df, p * "attn_q_norm.weight"), vec64(df, p * "attn_k_norm.weight")
        # The injected cells: keys normed per head and rotated at their position, values as they are.
        Kc = reshape(R.headnorm(Wk * G, kn, hd, eps), hd, nkv, pos0)
        for t in 1:pos0, j in 1:nkv
            Kc[:, j, t] = R.rope_neox(Kc[:, j, t], cpos[t], base)
        end
        Vc = reshape(Wv * G, hd, nkv, pos0)
        if iszero(il)
            save("ctx_K-0", Kc)
            save("ctx_V-0", Vc)
        end
        cbase = reshape(base64(df, p * "attn_conv_base"), E, kernel, 2)
        h = save("noise_norm-$il", reduce(hcat, R.rmsnorm(c, vec64(df, p * "attn_norm.weight"), eps) for c in eachcol(x)))
        dyn = W("attn_conv_proj") * h
        h = save("attn_conv_in-$il", R.conv(h, dyn, cbase, 0, group))
        Q = reshape(R.headnorm(W("attn_q") * h, qn, hd, eps), hd, nh, T)
        Kb = reshape(R.headnorm(Wk * h, kn, hd, eps), hd, nkv, T)
        Vb = save("Vcur-$il", reshape(Wv * h, hd, nkv, T))
        for t in 1:T
            for hh in 1:nh
                Q[:, hh, t] = R.rope_neox(Q[:, hh, t], bpos[t], base)
            end
            for j in 1:nkv
                Kb[:, j, t] = R.rope_neox(Kb[:, j, t], bpos[t], base)
            end
        end
        save("Qcur-$il", Q)
        save("Kcur-$il", Kb)
        kpos = [collect(cpos); collect(bpos)]
        Kall, Vall = cat(Kc, Kb; dims = 3), cat(Vc, Vb; dims = 3)
        att = zeros(hd * nh, T)
        for t in 1:T, hh in 1:nh
            j = (hh - 1) ÷ (nh ÷ nkv) + 1
            keep = findall(kp -> !(window > 0 && bpos[t] - kp >= window) && (!causal || kp <= bpos[t]), kpos)
            s = [dot(Q[:, hh, t], Kall[:, j, c]) / sqrt(hd) for c in keep]
            w = exp.(s .- maximum(s))
            w ./= sum(w)
            att[((hh - 1) * hd + 1):(hh * hd), t] = sum(w[i] * Vall[:, j, c] for (i, c) in enumerate(keep))
        end
        save("kqv_out-$il", att)
        a = save("attn_conv_out-$il", R.conv(W("attn_output") * att, dyn, cbase, 1, group))
        hres = save("ffn_inp-$il", a + x)
        fbase = reshape(base64(df, p * "ffn_conv_base"), E, kernel, 2)
        m = save("ffn_norm-$il", reduce(hcat, R.rmsnorm(c, vec64(df, p * "ffn_norm.weight"), eps) for c in eachcol(hres)))
        dynf = W("ffn_conv_proj") * m
        m = save("ffn_conv_in-$il", R.conv(m, dynf, fbase, 0, group))
        gt = W("ffn_gate") * m
        m = save("ffn_out-$il", W("ffn_down") * ((gt ./ (1 .+ exp.(-gt))) .* (W("ffn_up") * m)))
        m = save("ffn_conv_out-$il", R.conv(m, dynf, fbase, 1, group))
        x = save("l_out-$il", m + hres)
        GC.gc()
        @printf("REF layer %d done at %.0f s\n", il, time() - t0)
        flush(stdout)
    end
    res = save("result_norm", reduce(hcat, R.rmsnorm(c, vec64(df, "output_norm.weight"), eps) for c in eachcol(x)))
    V = nrows(tf, "output.weight")
    logits = zeros(V, T)
    for r in Iterators.partition(0:(V - 1), 8192)
        logits[r .+ 1, :] = weight_rows(tf, "output.weight", r) * res
    end
    save("result_output", logits)
    cand, score = R.selector_lattice(logits, res, L.anchor, weight(df, "selector_hidden.weight"), permutedims(weight(df, "selector_predecessor.weight")), permutedims(weight(df, "selector_successor.weight")), k)
    lat = reduce(vcat, [Float64.(cand[i]); vec(permutedims(score[i]))] for i in 1:n)
    save("dflash2_lattice", reshape(lat, k + k * k, n))
    drafts = R.walk_drafts(cand, score)
    ref = walk_margins(L.lat, L.k, L.n)[1]
    rows = lattice_rows(Float32.(lat), L.lat, k, n)
    @printf("REF done at %.0f s\n", time() - t0)
    println("REF walk:       [$(ids_string(drafts))]; common prefix with llama.cpp's $(leading_count(drafts, ref)) of $n")
    println("llama.cpp walk: [$(ids_string(ref))]")
    println("REF vs llama.cpp lattice rows, shared candidates of $k: ", join((r.shared for r in rows), ' '))
    println("REF vs llama.cpp lattice rows, max |score difference| over shared pairs: ", join((round(r.dmax; sigdigits = 3) for r in rows), ' '))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
