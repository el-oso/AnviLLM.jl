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

# --- Loop conditioning -----------------------------------------------------------------------

const LoopVectors = Vector{Vector{Vector{Float32}}}
const BlockVectors = Vector{Vector{Dict{Int, Vector{Float32}}}}

"""
    LoopConstants

The loop conditioning of a dory2 model (llama.cpp's `build_condition` and the heads that read its result) for every loop
count `k` up to a `loops_max`, in host `Vector{Float32}`s indexed `[k][i]` for loop `i` of `k`, `c = cond[k][i]`:
- `cond[k][i]`: the condition of loop `i`, `ncond` values;
- `scale[k][i][p] = 1 .+ loop_gamma(c)`, `shift[k][i][p] = loop_beta(c)`, `gate[k][i][p] = 1 .+ loop_gate(c)` and
  `agate[k][i][p] = loop_adapter_gate(c)` of the physical block `p` (0-based): every recurrent block at every loop, the
  output blocks at `i = k` only, since they read the last loop's condition. `agate` is `nothing` when `adapter_rank` is 0;
- `entry_scale[k][i] = 1 .+ loop_entry_gamma(c)`, `entry_shift[k][i] = loop_entry_beta(c)` and
  `mix[k][i] = loop_input_mix(c)` (`nothing` without `input_mixing`), which loop 1 does not apply;
  `exit_gate[k][i] = loop_exit_gate(c) .+ (i == 1)`;
- `alpha = softplus.(state_alpha)`.

Each head `h` is `W c + b` of the tensors `h.weight` and `h.bias`.
"""
struct LoopConstants{G <: Union{Nothing, BlockVectors}, M <: Union{Nothing, LoopVectors}}
    cond::LoopVectors
    scale::BlockVectors
    shift::BlockVectors
    gate::BlockVectors
    agate::G
    entry_scale::LoopVectors
    entry_shift::LoopVectors
    mix::M
    exit_gate::LoopVectors
    alpha::Vector{Float32}
end

# The input of `build_condition`'s `cond_up` for loop `i` of `k`, in `Float32` in ggml's order: the embeddings
# `[cos(a); sin(a)]`, `a = freq * (100 value)` with `freq = exp.(arange(ncond ÷ 2) * (-log(100) / (ncond ÷ 2)))`, of the
# progress `i / k` and of the budget `min(k, max_loops) / max_loops`.
function dory2_embedding(ncond, k, i, max_loops)
    half = ncond ÷ 2
    c0 = -log(100.0f0) / Float32(half)
    freq = [exp(Float32(j) * c0) for j in 0:(half - 1)]
    embed(v) = (a = freq .* (100.0f0 * v); vcat(cos.(a), sin.(a)))
    return vcat(embed(Float32(i) / Float32(k)), embed(Float32(min(k, max_loops)) / Float32(max_loops)))
end
@strict_exempt :noalloc dory2_embedding reason = "builds the conditioning input once at load"

# `W x + b` of the tensors `name.weight` and `name.bias` of `f` for each `x` of `xs`, the products by `matvec!` on the
# device; what it places on the device is freed before it returns or throws.
function dory2_linear(f::GGUFForge.GGUFFile, name, xs, to_device, ids)
    b = float_tensor(f, name * ".bias")
    K, M = tensor_layout(f, name * ".weight")[4:5]
    (M == length(b) && all(v -> length(v) == K, xs)) ||
        dory2_fail("$name.weight takes $K values to $M, its bias has $(length(b)) and its input $(length(first(xs)))")
    w = QWeight(f, name * ".weight", to_device)
    held = Any[w.data]
    try
        x = to_device(zeros(Float32, K))
        push!(held, x)
        y = to_device(zeros(Float32, M))
        push!(held, y)
        return [(copyto!(x, v); matvec!(y, w, x, ids); Array(y) .+ b) for v in xs]
    finally
        foreach(free_arrays!, held)
        settle_frees!(get_backend(w.data))
    end
end
@strict_exempt :typestable :noalloc dory2_linear reason = "runs once at load; the weight's format comes from the file"

"""
    loop_constants(f::GGUFForge.GGUFFile, p::Dory2Params, loops_max, to_device) -> LoopConstants

The [`LoopConstants`](@ref) of the dory2 file `f` for `k` = 1 to `loops_max` loops. The conditions are computed in
`Float32` as llama.cpp's `build_condition` computes them, the products by `matvec!` with each weight placed on the device
by `untracked(to_device)` and freed after its use, also when it throws; only the host values are kept. A `loops_max`
above the file's `dory2.loop_conditioning.max_loops` is an `ArgumentError`.
"""
function loop_constants(f::GGUFForge.GGUFFile, p::Dory2Params, loops_max::Integer, to_device)
    loops_max >= 1 || throw(ArgumentError(lazy"loops_max = $loops_max must be at least 1"))
    loops_max <= p.max_loops || throw(ArgumentError(lazy"loops_max = $loops_max exceeds dory2.loop_conditioning.max_loops = $(p.max_loops)"))
    # Every array placed here is freed here, so none goes to a `Tracked` or `WeightLoader` to free again on a failed
    # load, and a deferred loader's copy, made after the products, is never waited for.
    dev = untracked(to_device)
    # Loop `i` of `k` is entry `k (k - 1) / 2 + i` of `loops`.
    loops = [(k, i) for k in 1:loops_max for i in 1:k]
    nest(v) = [v[(k * (k - 1)) ÷ 2 .+ (1:k)] for k in 1:loops_max]
    E = [dory2_embedding(p.ncond, k, i, p.max_loops) for (k, i) in loops]
    ids = dev(Int32[0])
    try
        linear(name, xs) = dory2_linear(f, name, xs, dev, ids)
        cond = linear("loop_cond_down", [silu.(h) for h in linear("loop_cond_up", E)])

        rec = p.ninput:(p.ninput + p.nrec - 1)
        out = (p.ninput + p.nrec):(p.ninput + p.nrec + p.nout - 1)
        lastloop = [j for (j, (k, i)) in pairs(loops) if i == k]
        function per_block(head, offset)
            d = [Dict{Int, Vector{Float32}}() for _ in loops]
            for q in rec, (j, y) in zip(eachindex(loops), linear("blk.$q.$head", cond))
                d[j][q] = y .+ offset
            end
            for q in out, (j, y) in zip(lastloop, linear("blk.$q.$head", cond[lastloop]))
                d[j][q] = y .+ offset
            end
            return nest(d)
        end
        per_loop(name, offset = 0.0f0) = nest([y .+ offset for y in linear(name, cond)])
        exit_gate = nest([y .+ Float32(i == 1) for (y, (k, i)) in zip(linear("loop_exit_gate", cond), loops)])
        return LoopConstants(
            nest(cond), per_block("loop_gamma", 1.0f0), per_block("loop_beta", 0.0f0), per_block("loop_gate", 1.0f0),
            iszero(p.adapter_rank) ? nothing : per_block("loop_adapter_gate", 0.0f0),
            per_loop("loop_entry_gamma", 1.0f0), per_loop("loop_entry_beta"),
            p.input_mixing ? per_loop("loop_input_mix") : nothing, exit_gate,
            softplus.(float_tensor(f, "state_alpha.weight")),
        )
    finally
        free_arrays!(ids)
        settle_frees!(get_backend(ids))
    end
end
@strict_exempt :typestable :noalloc loop_constants reason = "runs once at load; the result's type follows the file's adapter rank and input mixing"

# --- The recipe and the models of each loop count ----------------------------------------------

"""
    DoryLoops

The host part of a dory2 [`Model`](@ref): `layers[k]`, the layer list of each loop count `k` up to `loops_max`, which
share the physical blocks' ops and weights and hold the loop constants of `k`; the model's own count `loops`;
`kv_mode`; and `base`, whether the model owns the weights (the recipe's model does, a [`with_loops`](@ref) model
does not).
"""
struct DoryLoops
    layers::Vector{Vector{Any}}
    loops::Int
    kv_mode::Symbol
    base::Bool
end

check_state!(::DoryLoops, nctx) = nothing
before_step!(::DoryLoops, st, m, pos, token) = nothing
before_chunk!(::DoryLoops, st, m, tokens, p) = nothing
make_aux(::DoryLoops, m, to_device, nctx) = nothing

check_release(h::DoryLoops) =
    h.base || throw(ArgumentError("this model is a with_loops model and shares the weights of the model it was made from: release! that one"))

dory_loops(m::Model) = m.host isa DoryLoops ? m.host : throw(ArgumentError("with_loops needs a dory2 model; this model's host part is $(typeof(m.host))"))

"""
    loop_count(m::Model) -> Int
    max_loops(m::Model) -> Int
    loop_kv(m::Model) -> Symbol

A dory2 model's loop count, the largest count [`with_loops`](@ref) gives (`loops_max`), and its recurrent attention's
cache mode, `:per_loop` or `:last_loop`.
"""
loop_count(m::Model) = dory_loops(m).loops
max_loops(m::Model) = length(dory_loops(m).layers)
loop_kv(m::Model) = dory_loops(m).kv_mode

"""
    with_loops(m::Model, k::Integer) -> Model

The dory2 model `m` with its recurrent blocks run `k` times: the same weights and loop constants (nothing is placed
on the device), `k` from 1 to `max_loops(m)`, else an `ArgumentError`. The result shares `m`'s weights and does not
own them: `release!` on it throws, and `release!(m)` frees them for both, after which neither may be used.
"""
function with_loops(m::Model, k::Integer)
    h = dory_loops(m)
    k in eachindex(h.layers) || throw(ArgumentError(lazy"loops = $k is outside 1:$(length(h.layers))"))  # noidiom
    return Model(
        h.layers[k]; embed = m.embed, embed_scale = m.embed_scale, embed_norm = m.embed_norm, output = m.output, eps = m.eps,
        ids0 = m.ids0, host = DoryLoops(h.layers, Int(k), h.kv_mode, false),
    )
end

"""
    LoopView(base)

The `aux` of a state made by [`loop_state`](@ref): it marks the state as a view of `base`.
"""
struct LoopView{S}
    base::S
end

const LoopViewState = ModelState{<:Tuple, <:NamedTuple, <:Any, <:Any, <:Any, <:Any, <:Any, <:LoopView}

saved_state(::LoopView, nctx, dup) = nothing
transfer_state!(::LoopView, ::Nothing) = nothing
transfer_state!(::Nothing, ::LoopView) = nothing
sequence_state(::LoopView, nctx, len, take) = nothing
restore_sequence!(::LoopView, ::Nothing) = nothing

"""
    loop_state(st::ModelState, m::Model, mk::Model) -> ModelState

A view of the state `st`, built for the dory2 model `m`, for `mk`, a [`with_loops`](@ref) model of `m` with no more
loops: it shares `st`'s buffers, hidden vectors, logits, positions, prompt-chunk buffers and the states of every layer
key (`state_key`), and records its own steps where `st` records them. Its `aux` is a [`LoopView`](@ref).

Views follow the base: trails are grown on `st` only (`enable_trail!` on a view throws when its states would grow),
and views made before are made again afterwards; `release!` on a view frees only its recorded steps, and releasing
`st` invalidates its views. Anything but a base state of `m` and a model of `m` with as many loops or fewer is an
`ArgumentError` naming the mismatch.
"""
function loop_state(st::ModelState, m::Model, mk::Model)
    st.aux isa LoopView && throw(ArgumentError("st is a view: make views from the base state"))
    h, hk = dory_loops(m), dory_loops(mk)
    hk.layers === h.layers || throw(ArgumentError("mk is not a with_loops model of m"))
    hk.loops <= h.loops || throw(ArgumentError(lazy"loop_count(mk) = $(hk.loops) exceeds loop_count(m) = $(h.loops)"))
    built = length(st.states) == length(m.kinds) && all(((ss, ls),) -> length(ss) == length(ls), zip(st.states, m.kinds))
    built || throw(ArgumentError("st was not built for m: its states do not match m's layers"))
    keyed = Dict{Any, Any}()
    for (layers, ss) in zip(m.kinds, st.states), (layer, ls) in zip(layers, ss), (s, x) in zip(layer, ls)
        key = state_key(s.block)
        isnothing(key) && continue
        get!(keyed, key, x) === x || throw(ArgumentError(lazy"st was not built for m: layers of key $key hold different states"))
    end
    function lookup(b)
        key = state_key(b)
        isnothing(key) && return nothing
        haskey(keyed, key) || throw(ArgumentError(lazy"st was not built for m: it holds no state of key $key"))
        return keyed[key]
    end
    states = map(layers -> [map(s -> lookup(s.block), layer) for layer in layers], mk.kinds)
    # The shared buffers must be as wide as mk's blocks need: a state of another file with the same layout and another
    # width passes the checks above.
    width(name, have, need) = have >= need || throw(ArgumentError(lazy"st was not built for m: its $name holds $have values; mk needs $need"))
    for (layers, ss) in zip(mk.kinds, states), (layer, ls) in zip(layers, ss), (s, x) in zip(layer, ls)
        for (name, spec) in pairs(buffers(s.block, x))
            need = spec isa Integer ? Int(spec) : Int(spec[2])
            hasproperty(st.buf, name) || throw(ArgumentError(lazy"st was not built for m: it has no buffer $name"))
            width("buffer $name", length(getproperty(st.buf, name)), need)
        end
    end
    width("x", length(st.x), mk.streams * mk.nembd)
    width("logits", length(st.logits), mk.output.w.M)
    graphs = isnothing(st.graphs) ? nothing : StepGraphs(mk, get_backend(mk.ids0))
    return ModelState(
        states, st.buf, st.x, st.h, st.o, st.logits, st.pos, st.row, st.bestv, st.besti, st.nctx, st.sync, graphs, st.pre, LoopView(st),
    )
end

const VIEW_TRAIL = "grow trails on the state the views were made from, then remake the views"

function enable_trail!(st::LoopViewState, n::Integer)
    n > 0 || throw(ArgumentError(lazy"n = $n must be positive"))
    trail_bytes(st.states, n) > 0 && throw(ArgumentError(VIEW_TRAIL))
    return st
end

function release!(st::LoopViewState)
    g = st.graphs
    isnothing(g) && return nothing
    for r in (g, g.chunks...)
        exec, r.exec = r.exec, nothing
        isnothing(exec) || finalize(exec)
    end
    # A destroyed graph may give device memory back to the backend, where a later upload can land.
    settle_frees!(get_backend(st.x))
    return nothing
end

"""
    recipe(::Val{:dory2}, f, to_device) -> Model

The dory2 model of `f` (see the top of this file) at `loops` loops, with the layer lists of every count up to
`loops_max` in its [`DoryLoops`](@ref) (`loop_options(to_device)`; defaults the file's `num_loops`,
`loop_conditioning.max_loops` and `recurrent_kv_cache_mode`). Each physical block's op and weights are loaded once and
shared by every loop and count; the loop constants ([`loop_constants`](@ref)) are placed per `(k, i)`, the layer
scales folded into the norm weights and the entry scales into the entry norm. A tensor the recipe does not read, or
one it needs and the file lacks, is an `ArgumentError` naming it.
"""
function recipe(::Val{:dory2}, f::GGUFForge.GGUFFile, to_device)
    p = dory2_params(f.metadata)
    opts = loop_options(to_device)
    loops_max = something(opts.loops_max, p.max_loops)
    loops = something(opts.loops, p.loops_default)
    kv_mode = something(opts.loop_kv, p.kv_mode)
    kv_mode in (:per_loop, :last_loop) || throw(ArgumentError(lazy"loop_kv must be :per_loop or :last_loop, not $(repr(kv_mode))"))
    1 <= loops <= loops_max || throw(ArgumentError(lazy"loops = $loops is outside 1:$loops_max"))
    c = loop_constants(f, p, loops_max, to_device)

    used = Set{String}()
    tensor(name) = (haskey(f.index, name) || dory2_fail("the file lacks the tensor $name"); push!(used, name); name)
    q(name) = QWeight(f, tensor(name), to_device; products = true)
    host(name) = float_tensor(f, tensor(name))
    dev(name) = to_device(host(name))
    rec = p.ninput:(p.ninput + p.nrec - 1)
    out = (p.ninput + p.nrec):(p.ninput + p.nrec + p.nout - 1)
    conditioned = p.ninput:(p.ninput + p.nrec + p.nout - 1)
    # The conditioning tensors `loop_constants` has read.
    linear(name) = (tensor(name * ".weight"); tensor(name * ".bias"))
    foreach(linear, ("loop_cond_up", "loop_cond_down", "loop_entry_gamma", "loop_entry_beta", "loop_exit_gate"))
    p.input_mixing && linear("loop_input_mix")
    tensor("state_alpha.weight")
    for L in conditioned
        foreach(h -> linear("blk.$L.$h"), ("loop_gamma", "loop_beta", "loop_gate"))
        iszero(p.adapter_rank) || linear("blk.$L.loop_adapter_gate")
    end

    S = p.hdn
    sp = AttentionSpec(p.hd, p.nh, p.nkv, 0, false, 1.0f0; rot = 0, vnorm = false, scale = 1.0f0 / sqrt(Float32(p.hd)))
    order = dory2_conv_order(p)
    function op(L)
        b = "blk.$L."
        kind = p.pattern[L + 1]
        kind == '-' && return ReluSqFFN(q(b * "ffn_up.weight"), q(b * "ffn_down.weight"), relu_sq)
        kind == '*' && return Attention{sp}(
            projections(f, tensor.(b .* ["attn_q.weight", "attn_k.weight", "attn_v.weight"]), to_device), q(b * "attn_output.weight"),
            nothing, nothing, nothing,
        )
        taps = host(b * "ssm_conv1d.weight")
        length(taps) == S.conv * hdn_channels(S) || dory2_fail("$(b)ssm_conv1d.weight has $(length(taps)) values; $(hdn_channels(S)) channels of $(S.conv) taps need $(S.conv * hdn_channels(S))")
        return HouseholderDeltaNet(
            S, q(b * "attn_q.weight"), q(b * "attn_k.weight"), q(b * "attn_v.weight"), q(b * "attn_gate.weight"),
            q(b * "ssm_alpha.weight"), q(b * "ssm_beta.weight"), to_device(vec(reshape(taps, S.conv, :)[:, order])),
            dev(b * "ssm_dt.bias"), dev(b * "ssm_a"), dev(b * "ssm_norm.weight"), q(b * "ssm_out.weight"),
        )
    end
    nphys = p.ninput + p.nrec + p.nout
    ops = [op(L) for L in 0:(nphys - 1)]
    norms = [host("blk.$L.attn_norm.weight") for L in 0:(nphys - 1)]
    adapters = Dict(L => (q("blk.$L.loop_adapter_down.weight"), q("blk.$L.loop_adapter_up.weight")) for L in conditioned if !iszero(p.adapter_rank))
    input_pre = [to_device(norms[L + 1]) for L in 0:(p.ninput - 1)]
    entry_norm = host("loop_entry_norm.weight")
    update, update_bias, alpha = q("state_update.weight"), dev("state_update.bias"), to_device(c.alpha)

    # The recurrent attention of every loop shares the key of loop 0 under :last_loop, and with it one cache.
    rec_key(L, i) = (L, kv_mode === :last_loop && p.pattern[L + 1] == '*' ? 0 : i)
    function conditioned_layer(k, i, L, key)
        ad = haskey(adapters, L) ? LoopAdapter(adapters[L]..., to_device(c.agate[k][i][L])) : nothing
        film = LoopFiLM(to_device(c.shift[k][i][L]), to_device(c.gate[k][i][L]), ad)
        return DoryLayer(ops[L + 1], to_device(norms[L + 1] .* c.scale[k][i][L]), film, key)
    end
    function entry(k, i)
        isone(i) && return LoopEntry(1, nothing, nothing, nothing)
        mix = isnothing(c.mix) ? nothing : to_device(c.mix[k][i])
        return LoopEntry(i, to_device(entry_norm .* c.entry_scale[k][i]), to_device(c.entry_shift[k][i]), mix)
    end
    layers = map(1:loops_max) do k
        blocks = Any[DoryLayer(ops[L + 1], input_pre[L + 1], nothing, (L, 0)) for L in 0:(p.ninput - 1)]
        push!(blocks, LoopBegin(p.n))
        for i in 1:k
            push!(blocks, entry(k, i))
            append!(blocks, [conditioned_layer(k, i, L, rec_key(L, i)) for L in rec])
            push!(blocks, LoopExit(update, update_bias, alpha, to_device(c.exit_gate[k][i]), i == k))
        end
        append!(blocks, [conditioned_layer(k, k, L, (L, 0)) for L in out])
        return Any[(Sublayer(b, (), nothing, 1.0f0),) for b in blocks]
    end

    # llama.cpp ties the output projection to the embedding when the file has no `output.weight`.
    tied = !haskey(f.index, "output.weight")
    embd = QWeight(f, tensor("token_embd.weight"), to_device; products = tied)
    head = tied ? embd : q("output.weight")
    output = OutputHead(head, dev("output_norm.weight"), 0.0f0)
    unread = sort!(filter(name -> name ∉ used, GGUFForge.tensor_names(f)))
    isempty(unread) || dory2_fail("the file has tensors that the dory2 recipe does not read: $(join(first(unread, 8), ", "))$(length(unread) > 8 ? ", ..." : "")")
    return Model(
        layers[loops]; embed = embd, embed_scale = 1, output, eps = p.eps, ids0 = to_device(Int32[0]),
        host = DoryLoops(layers, loops, kv_mode, true),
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
        kv_mode = "per_loop", ncond = 32, adapter_rank = 32, input_mixing = true, formats = SYNTHETIC_FORMATS,
        cond_format = :Q8_0, seed = nothing) -> GGUFFile

A small dory2 model with every tensor of the pinned layout: width 256, vocabulary 512, adapter rank `adapter_rank` (no adapter
tensors when it is 0), `loop_input_mix` only with `input_mixing`, attention of 4 query
heads on 2 key/value heads of 64, MLP width 512, and delta product layers of 4 value heads on 2 key heads (key size 64, value
size 32, 3 updates, convolution width 4). The weights take the `formats` in turn (a weight whose rows the next format cannot
hold takes the next one that can); the conditioning weights (`loop_cond_*`, `loop_entry_*`, `loop_exit_gate`,
`loop_input_mix` and the layers' `loop_gamma`, `loop_beta`, `loop_gate` and `loop_adapter_gate`) take `cond_format`, whose
block size must divide `ncond` and `2 * ncond`. With a `seed`, the weights are random (see `randomize_nemochonk!`); else the
quantized ones are zeros and the `Float32` ones ones.
"""
function dory2_synthetic_gguf(;
        ninput::Integer = 2, nrec::Integer = 3, nout::Integer = 2, pattern::AbstractString = "M*M-*-M", loops::Integer = 4,
        max_loops::Integer = 4, kv_mode::AbstractString = "per_loop", ncond::Integer = 32, adapter_rank::Integer = 32,
        input_mixing::Bool = true, formats = SYNTHETIC_FORMATS, cond_format::Symbol = :Q8_0, seed = nothing,
    )
    arch = "dory2"
    n, nvocab, rank, nh, nkv, hd, ff = 256, 512, Int(adapter_rank), 4, 2, 64, 512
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
        "$arch.loop_adapter_rank" => UInt32(rank), "$arch.loop_input_mixing" => input_mixing,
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
    for name in ("loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", (input_mixing ? ("loop_input_mix",) : ())...)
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
            if rank > 0
                lin(p * "loop_adapter_gate", ncond, rank)
                w(p * "loop_adapter_down.weight", n, rank)
                w(p * "loop_adapter_up.weight", rank, n)
            end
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
