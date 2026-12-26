# dory2 (`general.architecture`; NVIDIA Nemotron-Labs Dory2.0-4B): llama.cpp's `src/models/dory2.cpp`. A looped hybrid:
# `input_layer_count` blocks, then `recurrent_layer_count` blocks run `num_loops` times, then `output_layer_count` blocks.
# `layer_pattern` gives each physical block's kind: `M` gated delta product net, `*` attention, `-` MLP.
#
# The file's metadata is the contract of `DORY2_REVISION`: a `dory2.*` key outside `DORY2_KEYS`, a missing required key
# and an invalid value are an `ArgumentError` that names the key and the revision.

# The llama.cpp revision whose `dory2` loader and graph this recipe follows.
const DORY2_REVISION = "957aeb2e512bf105175ef5992d61d4e1842c9755"

# Every `dory2.*` key the pinned loader reads, and `vocab_size`, which the file may add.
const DORY2_KEYS = [
    "dory2.block_count", "dory2.context_length", "dory2.embedding_length", "dory2.feed_forward_length",
    "dory2.attention.head_count", "dory2.attention.head_count_kv", "dory2.attention.layer_norm_rms_epsilon",
    "dory2.attention.key_length", "dory2.attention.value_length",
    "dory2.input_layer_count", "dory2.recurrent_layer_count", "dory2.output_layer_count",
    "dory2.num_loops", "dory2.layer_pattern", "dory2.recurrent_kv_cache_mode",
    "dory2.loop_conditioning.hidden_size", "dory2.loop_conditioning.max_loops", "dory2.loop_adapter_rank", "dory2.loop_input_mixing",
    "dory2.ssm.conv_kernel", "dory2.ssm.inner_size", "dory2.ssm.state_size", "dory2.ssm.time_step_rank",
    "dory2.ssm.group_count", "dory2.ssm.householder_count",
    "dory2.vocab_size",
]

# llama.cpp's `LLAMA_MAX_LAYERS`: the most virtual layers a model has.
const DORY2_MAX_LAYERS = 512

dory2_fail(msg) = throw(ArgumentError("$msg (dory2 contract of llama.cpp $DORY2_REVISION)"))

"""
    Dory2Params

The shape of a dory2 file: `n` the embedding width, `nvocab`, the layer counts `ninput`, `nrec`, `nout`, `pattern`,
`physical` (the physical block of each virtual layer, 0-based, at `loops_default` loops), `loops_default` (the file's
`num_loops`), `max_loops`, `kv_mode` (`:per_loop` or `:last_loop`), the loop conditioning width `ncond`, `adapter_rank`,
`input_mixing`, `eps`, the attention shape `hd`, `nh`, `nkv`, the MLP width `ff`, and `hdn`, the spec of the delta product
layers.
"""
struct Dory2Params
    n::Int
    nvocab::Int
    ninput::Int
    nrec::Int
    nout::Int
    pattern::String
    physical::Vector{Int}
    loops_default::Int
    max_loops::Int
    kv_mode::Symbol
    ncond::Int
    adapter_rank::Int
    input_mixing::Bool
    eps::Float32
    hd::Int
    nh::Int
    nkv::Int
    ff::Int
    hdn::HDNSpec
end

dory2_virtual(ninput, nrec, nout, k) = vcat(0:(ninput - 1), repeat(ninput:(ninput + nrec - 1), k), (ninput + nrec):(ninput + nrec + nout - 1))

# The 0-based physical block of each virtual layer when the recurrent blocks run `k` times.
dory2_virtual(p::Dory2Params, k::Integer) = dory2_virtual(p.ninput, p.nrec, p.nout, k)

# The cache slot of the 0-based virtual layer `il` at `k` loops (llama.cpp's `cache_layer`): the physical block for an
# attention layer of the recurrent blocks under `:last_loop`, so every loop shares its KV, else `il` itself.
function dory2_cache_slot(p::Dory2Params, k::Integer, il::Integer, kv_mode::Symbol)
    kv_mode in (:per_loop, :last_loop) || throw(ArgumentError(lazy"kv_mode is $(repr(kv_mode)); expected :per_loop or :last_loop"))
    virt = dory2_virtual(p, k)
    phys = virt[firstindex(virt) + il]
    # The pattern holds ASCII only (checked when it is read), so a byte offset indexes a block.
    recurrent_attn = p.pattern[phys + 1] == '*' && p.ninput <= phys < p.ninput + p.nrec
    return recurrent_attn && kv_mode === :last_loop ? phys : il
end

# The file's channel of each `HouseholderDeltaNet` convolution channel: the file orders them [v | k | q] (`build_gdp`
# concatenates the projections so), the layer [q | k | v], each part in the same order inside. The layer's taps are
# `w[:, dory2_conv_order(p)]` of the file's `conv × channels` matrix `w`.
function dory2_conv_order(p::Dory2Params)
    S = p.hdn
    vd, kd = S.heads * S.dv, S.kheads * S.dk
    return vcat(S.r * (vd + kd) .+ (1:kd), S.r * vd .+ (1:(S.r * kd)), 1:(S.r * vd))
end

# The pinned loader's checks, in its order. `md` is a file's metadata.
function dory2_params(md::AbstractDict)
    get(md, "general.architecture", nothing) == "dory2" || dory2_fail("general.architecture is $(repr(get(md, "general.architecture", nothing))), not \"dory2\"")
    unknown = sort!(filter(k -> startswith(k, "dory2.") && k ∉ DORY2_KEYS, collect(String, keys(md))))
    isempty(unknown) || dory2_fail("the file has the key $(first(unknown)), which this recipe does not know")
    function value(key)
        haskey(md, key) || dory2_fail("the file lacks the required key $key")
        return md[key]
    end
    function uint(key; positive = false)
        v = value(key)
        (v isa Integer && !(v isa Bool) && 0 <= v <= typemax(UInt32)) || dory2_fail("$key = $(repr(v)) is not an unsigned 32-bit integer")
        positive && iszero(v) && dory2_fail("$key must not be zero")
        return Int(v)
    end
    # The attention shape is one value for every layer; `default` stands for a key the file lacks.
    function scalar(key, default = nothing)
        isnothing(default) || haskey(md, key) || return default
        v = value(key)
        v isa AbstractVector && dory2_fail("$key has $(length(v)) values; this recipe reads one value for all layers")
        return uint(key)
    end

    ninput, nrec, nout = uint("dory2.input_layer_count"), uint("dory2.recurrent_layer_count"), uint("dory2.output_layer_count")
    loops, max_loops = uint("dory2.num_loops"), uint("dory2.loop_conditioning.max_loops")
    ncond, rank = uint("dory2.loop_conditioning.hidden_size"), uint("dory2.loop_adapter_rank")
    nall, n = uint("dory2.block_count"), uint("dory2.embedding_length")
    uint("dory2.context_length")
    pattern = value("dory2.layer_pattern")
    pattern isa AbstractString || dory2_fail("dory2.layer_pattern = $(repr(pattern)) is not a string")
    mixing = value("dory2.loop_input_mixing")
    mixing isa Bool || dory2_fail("dory2.loop_input_mixing = $(repr(mixing)) is not a boolean")
    mode = value("dory2.recurrent_kv_cache_mode")
    mode in ("per_loop", "last_loop") || dory2_fail("dory2.recurrent_kv_cache_mode = $(repr(mode)) must be per_loop or last_loop")

    iszero(nrec) && dory2_fail("dory2.recurrent_layer_count must not be zero")
    iszero(loops) && dory2_fail("dory2.num_loops must not be zero")
    iszero(max_loops) && dory2_fail("dory2.loop_conditioning.max_loops must not be zero")
    nphys = ninput + nrec + nout
    nvirtual = Int128(ninput) + Int128(nrec) * loops + nout
    nvirtual <= DORY2_MAX_LAYERS || dory2_fail("dory2.num_loops = $loops gives $nvirtual virtual layers; at most $DORY2_MAX_LAYERS")
    nphys == nall || dory2_fail("dory2.input_layer_count + dory2.recurrent_layer_count + dory2.output_layer_count = $nphys, dory2.block_count = $nall")
    length(pattern) == nphys || dory2_fail("dory2.layer_pattern has $(length(pattern)) characters; the layer counts give $nphys")
    bad = findfirst(c -> c ∉ "M*-", pattern)
    isnothing(bad) || dory2_fail("dory2.layer_pattern has the character $(repr(pattern[bad])) at position $bad; only M, * and - are valid")
    (iszero(ncond) || isodd(ncond)) && dory2_fail("dory2.loop_conditioning.hidden_size = $ncond must be even and not zero")
    ncond <= n || dory2_fail("dory2.loop_conditioning.hidden_size = $ncond exceeds dory2.embedding_length = $n")
    rank <= n || dory2_fail("dory2.loop_adapter_rank = $rank exceeds dory2.embedding_length = $n")

    # Like llama.cpp, head_count_kv defaults to head_count and key_length and value_length to embedding_length ÷ head_count.
    nh, ff = scalar("dory2.attention.head_count"), scalar("dory2.feed_forward_length")
    nkv = scalar("dory2.attention.head_count_kv", nh)
    hd, hdv = scalar("dory2.attention.key_length", iszero(nh) ? 0 : n ÷ nh), scalar("dory2.attention.value_length", iszero(nh) ? 0 : n ÷ nh)
    hv, hk, sk = uint("dory2.ssm.time_step_rank"), uint("dory2.ssm.group_count"), uint("dory2.ssm.state_size")
    inner, m, conv = uint("dory2.ssm.inner_size"), uint("dory2.ssm.householder_count"), uint("dory2.ssm.conv_kernel")
    eps = value("dory2.attention.layer_norm_rms_epsilon")
    (eps isa AbstractFloat && eps > 0 && isfinite(eps)) || dory2_fail("dory2.attention.layer_norm_rms_epsilon = $(repr(eps)) must be positive and finite")
    (iszero(nh) || iszero(nkv)) && dory2_fail("dory2.attention.head_count and head_count_kv must not be zero")
    iszero(nh % nkv) || dory2_fail("dory2.attention.head_count = $nh is not a multiple of head_count_kv = $nkv")
    iszero(ff) && dory2_fail("dory2.feed_forward_length must not be zero")
    (iszero(hd) || hd != hdv) && dory2_fail("dory2.attention.key_length = $hd and value_length = $hdv must be equal and not zero")
    (iszero(hv) || iszero(hk)) && dory2_fail("dory2.ssm.time_step_rank and ssm.group_count must not be zero")
    iszero(hv % hk) || dory2_fail("dory2.ssm.time_step_rank = $hv is not a multiple of ssm.group_count = $hk")
    (iszero(inner) || !iszero(inner % hv)) && dory2_fail("dory2.ssm.inner_size = $inner must be a nonzero multiple of ssm.time_step_rank = $hv")
    iszero(sk) && dory2_fail("dory2.ssm.state_size must not be zero")
    (iszero(m) || m > 16) && dory2_fail("dory2.ssm.householder_count = $m must be in 1:16")
    conv >= 2 || dory2_fail("dory2.ssm.conv_kernel = $conv must be at least 2")
    # Wide arithmetic: the products of 32-bit values must not wrap before they are compared.
    conv_dim = Int128(m) * inner + Int128(m + 1) * hk * sk
    conv_dim <= typemax(UInt32) ÷ (conv - 1) || dory2_fail("the convolution state overflows 32 bits: ssm.householder_count = $m, ssm.inner_size = $inner, ssm.group_count = $hk, ssm.state_size = $sk, ssm.conv_kernel = $conv")
    Int128(sk) * inner <= typemax(UInt32) || dory2_fail("the recurrent state overflows 32 bits: ssm.state_size = $sk, ssm.inner_size = $inner")

    nvocab = if haskey(md, "dory2.vocab_size")
        uint("dory2.vocab_size"; positive = true)
    else
        tokens = get(md, "tokenizer.ggml.tokens", nothing)
        isnothing(tokens) && dory2_fail("the file has neither dory2.vocab_size nor tokenizer.ggml.tokens")
        length(tokens)
    end
    dv = inner ÷ hv
    hdn = HDNSpec(; heads = hv, kheads = hk, dk = sk, dv, r = m, conv, eps_norm = Float32(eps), norm_group = (hv ÷ hk) * dv)
    return Dory2Params(
        n, nvocab, ninput, nrec, nout, String(pattern), dory2_virtual(ninput, nrec, nout, loops), loops, max_loops, Symbol(mode), ncond, rank, mixing,
        Float32(eps), hd, nh, nkv, ff, hdn,
    )
end

# --- A synthetic model -----------------------------------------------------------------------

# The first of `formats`, from position `i` on and wrapping, that holds rows of `K` values.
function dory2_format(formats, i, K)
    for j in 0:(length(formats) - 1)
        fmt = formats[mod1(i + j, length(formats))]
        iszero(K % block_elems(quant_format(fmt))) && return fmt
    end
    throw(ArgumentError(lazy"none of the formats $formats holds rows of $K values"))
end

"""
    dory2_synthetic_gguf(; ninput = 2, nrec = 3, nout = 2, pattern = "M*M-*-M", loops = 4, max_loops = 4,
        kv_mode = "per_loop", ncond = 32, formats = SYNTHETIC_FORMATS, cond_format = :Q8_0, seed = nothing) -> GGUFFile

A small dory2 model with every tensor of the pinned layout: width 256, vocabulary 512, adapter rank 32, attention of 4 query
heads on 2 key/value heads of 64, MLP width 512, and delta product layers of 4 value heads on 2 key heads (key size 64, value
size 32, 3 updates, convolution width 4). The weights take the `formats` in turn (a weight whose rows the next format cannot
hold takes the next one that can); the conditioning weights (`loop_cond_*`, `loop_entry_*`, `loop_exit_gate`,
`loop_input_mix` and the layers' `loop_gamma`, `loop_beta`, `loop_gate` and `loop_adapter_gate`) take `cond_format`, whose
block size must divide `ncond` and `2 * ncond`. With a `seed`, the weights are random (see `randomize_nemochonk!`); else the
quantized ones are zeros and the `Float32` ones ones.
"""
function dory2_synthetic_gguf(;
        ninput::Integer = 2, nrec::Integer = 3, nout::Integer = 2, pattern::AbstractString = "M*M-*-M", loops::Integer = 4,
        max_loops::Integer = 4, kv_mode::AbstractString = "per_loop", ncond::Integer = 32, formats = SYNTHETIC_FORMATS,
        cond_format::Symbol = :Q8_0, seed = nothing,
    )
    arch = "dory2"
    n, nvocab, rank, nh, nkv, hd, ff = 256, 512, 32, 4, 2, 64, 512
    hv, hk, sk, dv, m, kw = 4, 2, 64, 32, 3, 4
    nall = ninput + nrec + nout
    length(pattern) == nall || throw(ArgumentError(lazy"the pattern has $(length(pattern)) characters; the layer counts give $nall"))
    inner, key_dim = hv * dv, hk * sk
    ch = m * inner + (m + 1) * key_dim
    md = Dict{String, Any}(
        "general.architecture" => arch,
        "$arch.block_count" => UInt32(nall), "$arch.context_length" => UInt32(1 << 18), "$arch.embedding_length" => UInt32(n),
        "$arch.vocab_size" => UInt32(nvocab), "$arch.feed_forward_length" => UInt32(ff),
        "$arch.attention.head_count" => UInt32(nh), "$arch.attention.head_count_kv" => UInt32(nkv),
        "$arch.attention.layer_norm_rms_epsilon" => 1.0f-5, "$arch.attention.key_length" => UInt32(hd), "$arch.attention.value_length" => UInt32(hd),
        "$arch.input_layer_count" => UInt32(ninput), "$arch.recurrent_layer_count" => UInt32(nrec), "$arch.output_layer_count" => UInt32(nout),
        "$arch.num_loops" => UInt32(loops), "$arch.layer_pattern" => String(pattern), "$arch.recurrent_kv_cache_mode" => String(kv_mode),
        "$arch.loop_conditioning.hidden_size" => UInt32(ncond), "$arch.loop_conditioning.max_loops" => UInt32(max_loops),
        "$arch.loop_adapter_rank" => UInt32(rank), "$arch.loop_input_mixing" => true,
        "$arch.ssm.conv_kernel" => UInt32(kw), "$arch.ssm.inner_size" => UInt32(inner), "$arch.ssm.state_size" => UInt32(sk),
        "$arch.ssm.time_step_rank" => UInt32(hv), "$arch.ssm.group_count" => UInt32(hk), "$arch.ssm.householder_count" => UInt32(m),
    )
    ts = Tuple{String, Symbol, Vector{Int}}[]
    wi = 0
    # A weight of `K` inputs and `M` outputs in the next format of `formats`; a conditioning one in `cond_format`.
    function w(name, K, M)
        push!(ts, (name, dory2_format(formats, wi += 1, K), [K, M]))
        return nothing
    end
    function cw(name, K, M)
        cond_format === :Float32 || iszero(K % block_elems(quant_format(cond_format))) || throw(ArgumentError(lazy"cond_format $cond_format does not hold rows of $K values: ncond = $ncond"))
        push!(ts, (name, cond_format, [K, M]))
        return nothing
    end
    f32(name, dims...) = push!(ts, (name, :Float32, collect(Int, dims)))
    lin(name, K, M) = (cw(name * ".weight", K, M); f32(name * ".bias", M))
    lin("loop_cond_up", 2ncond, ncond)
    lin("loop_cond_down", ncond, ncond)
    for name in ("loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix")
        lin(name, ncond, n)
    end
    w("state_update.weight", n, n)
    f32("state_update.bias", n)
    f32("loop_entry_norm.weight", n)
    f32("state_alpha.weight", n)
    for L in 0:(nall - 1)
        p = "blk.$L."
        kind = pattern[L + 1]
        f32(p * "attn_norm.weight", n)
        if L >= ninput
            for name in ("loop_gamma", "loop_beta", "loop_gate")
                lin(p * name, ncond, n)
            end
            lin(p * "loop_adapter_gate", ncond, rank)
            w(p * "loop_adapter_down.weight", n, rank)
            w(p * "loop_adapter_up.weight", rank, n)
        end
        if kind == '-'
            w(p * "ffn_up.weight", n, ff)
            w(p * "ffn_down.weight", ff, n)
        elseif kind == '*'
            w(p * "attn_q.weight", n, nh * hd)
            w(p * "attn_k.weight", n, nkv * hd)
            w(p * "attn_v.weight", n, nkv * hd)
            w(p * "attn_output.weight", nh * hd, n)
        else
            w(p * "attn_q.weight", n, key_dim)
            w(p * "attn_k.weight", n, m * key_dim)
            w(p * "attn_v.weight", n, m * inner)
            w(p * "attn_gate.weight", n, inner)
            w(p * "ssm_alpha.weight", n, hv)
            w(p * "ssm_beta.weight", n, m * hv)
            w(p * "ssm_out.weight", inner, n)
            f32(p * "ssm_conv1d.weight", kw, ch)
            f32(p * "ssm_dt.bias", hv)
            f32(p * "ssm_norm.weight", inner)
            f32(p * "ssm_a", hv)
        end
    end
    f32("output_norm.weight", n)
    w("token_embd.weight", n, nvocab)
    w("output.weight", n, nvocab)
    f = synthetic_gguf(md, ts)
    isnothing(seed) || randomize_nemochonk!(f, seed)
    return f
end
@strict_exempt dory2_synthetic_gguf reason = "writes test model files"

synthetic_ggufs(::Val{:dory2}) = [dory2_synthetic_gguf()]

"""
    dory2_synthetic(; kwargs...) -> String

The path of a synthetic dory2 GGUF file in a new temporary directory (see `dory2_synthetic_gguf`).
"""
function dory2_synthetic(; kwargs...)
    path = joinpath(mktempdir(), "dory2-synthetic.gguf")
    return write_synthetic_gguf(path, dory2_synthetic_gguf(; kwargs...))
end
@strict_exempt dory2_synthetic reason = "writes test model files"
