# Router mode: every model in a directory behind one server, one of them on the device at a time.

# --- device memory of a model's state -------------------------------------------------------

"""
    MemoryLayout(weights, per_position, fixed, snapshot = 0)

The device memory, in bytes, that serving a model takes: `weights` for the tensors (of the
model's file and of a separate draft file; the files' sizes, an upper bound), and for the
sequence states (the model's and the draft head's) `per_position` for each position of
context plus `fixed` for the rest. `snapshot` is the bytes of one copy of the state's
non-rollbackable parts (`AnviLLM.Snapshot`); the engine's context checkpoints keep copies in host
memory ([`checkpoint_host_bytes`](@ref)), which `fixed` does not count.
"""
struct MemoryLayout
    weights::Int
    per_position::Int
    fixed::Int
    snapshot::Int
end
MemoryLayout(weights, per_position, fixed) = MemoryLayout(weights, per_position, fixed, 0)

state_bytes(l::MemoryLayout, ctx::Integer) = l.fixed + l.per_position * ctx

"""
    checkpoint_host_bytes(l, ctx, ctx_checkpoints, checkpoint_min_step, cache_ram_mib = -1) -> Int

The most host memory the context checkpoints of an engine with a context of `ctx` take ([`checkpoint_count`](@ref) of them);
with `cache_ram_mib`, the budget they share with the prompt cache, they stay within it.
"""
checkpoint_host_bytes(l::MemoryLayout, ctx::Integer, ctx_checkpoints::Integer, checkpoint_min_step::Integer, cache_ram_mib::Integer = -1) =
    l.snapshot * checkpoint_count(l.snapshot, ctx, ctx_checkpoints, checkpoint_min_step, cache_ram_mib)

# Cache types by llama.cpp's `--cache-type-k`/`--cache-type-v` names.
const CACHE_TYPES = Dict(
    "f32" => AnviLLM.F32Format(), "f16" => AnviLLM.F16Format(), "bf16" => AnviLLM.BF16Format(),
    "q8_0" => AnviLLM.Q8_0Format(), "q4_0" => AnviLLM.Q4_0Format(), "q4_1" => AnviLLM.Q4_1Format(),
    "iq4_nl" => AnviLLM.IQ4_NLFormat(), "q5_0" => AnviLLM.Q5_0Format(), "q5_1" => AnviLLM.Q5_1Format(),
    "f8_e4m3" => AnviLLM.F8E4M3Format(),
)

"""
    cache_format(name) -> AnviLLM.KVFormat

The cache storage format llama.cpp calls `name` (`f16`, `q8_0`, ...). Throws `ArgumentError`
for other names.
"""
cache_format(name::AbstractString) =
    get(() -> throw(ArgumentError("unknown cache type \"$name\" (known: $(join(sort!(collect(keys(CACHE_TYPES))), ", ")))")), CACHE_TYPES, name)

# An attention layer as its cache sees it: head size, query and key/value heads, sliding
# window (0 for full attention).
const AttentionShape = @NamedTuple{hd::Int, nh::Int, nkv::Int, window::Int}

"""
    layer_shapes(md; loops_max = nothing, loop_kv = nothing) -> (attention::Vector{AttentionShape}, recurrent::Vector{Int})

The attention layers of the main model in GGUF metadata `md`, and the bytes of each
recurrent layer's state (convolution inputs and delta-rule state, `Float32`). Throws
`ArgumentError` for an architecture whose layers it does not know.

A dory2 model is sized for the state of `loops_max` loops (default: the file's `loop_conditioning.max_loops`, as
`load_model` loads it), which also holds the state of every smaller count: an attention cache per virtual layer, or with
`loop_kv = :last_loop` (default: the file's `recurrent_kv_cache_mode`) one per physical attention block of the loop, and
a recurrent state per virtual delta product layer. `loops_max` and `loop_kv` are an `ArgumentError` for any other
architecture.
"""
function layer_shapes(md::AbstractDict; loops_max::Union{Nothing, Integer} = nothing, loop_kv::Union{Nothing, Symbol} = nothing)
    arch = String(md["general.architecture"])
    arch == "dory2" || isnothing(loops_max) && isnothing(loop_kv) ||
        throw(ArgumentError("loops_max and loop_kv apply to dory2 models; the architecture is $arch"))
    key(k) = md["$arch.$k"]
    key(k, default) = get(md, "$arch.$k", default)
    at(v, L) = Int(v isa AbstractVector ? v[L + 1] : v)
    nh = key("attention.head_count")
    nkv = key("attention.head_count_kv")
    attention, recurrent = AttentionShape[], Int[]
    if arch in ("qwen35", "qwen35moe", "qwen4exp")
        hd = Int(key("attention.key_length"))
        rec = AnviLLM.qwen35_recurrent(md)
        nv, nk, dk = Int(key("ssm.time_step_rank")), Int(key("ssm.group_count")), Int(key("ssm.state_size"))
        dv, kw = Int(key("ssm.inner_size")) ÷ nv, Int(key("ssm.conv_kernel"))
        rbytes = 4 * ((kw - 1) * (2nk * dk + nv * dv) + nv * dk * dv)
        for L in 0:(Int(key("block_count")) - Int(key("nextn_predict_layers", 0)) - 1)
            rec[L + 1] ? push!(recurrent, rbytes) : push!(attention, (; hd, nh = at(nh, L), nkv = at(nkv, L), window = 0))
        end
        # qwen4exp's per-layer embedding keeps the history of its convolution (`Float32`) beside the layers' states.
        arch == "qwen4exp" && haskey(md, "qwen4exp.ple.layers") &&
            push!(recurrent, 4 * (Int(key("ple.conv_kernel")) - 1) * Int(key("ple.ngram_size")) * Int(key("hyper_connection.count")) * Int(key("embedding_length")))
    elseif arch in ("gemma4", "muse-glimmer")
        swa = key("attention.sliding_window_pattern")
        window = Int(key("attention.sliding_window"))
        for L in 0:(Int(key("block_count")) - 1)
            sliding = Bool(swa[L + 1])
            hd = Int(sliding && arch == "gemma4" ? key("attention.key_length_swa") : key("attention.key_length"))
            push!(attention, (; hd, nh = at(nh, L), nkv = at(nkv, L), window = sliding ? window : 0))
        end
    elseif arch == "dory2"
        p = AnviLLM.dory2_params(md)
        k = something(loops_max, p.max_loops)
        1 <= k <= p.max_loops || throw(ArgumentError("loops_max = $k is outside 1:$(p.max_loops) (dory2.loop_conditioning.max_loops)"))
        kv_mode = something(loop_kv, p.kv_mode)
        rbytes = 4 * sum(AnviLLM.hdn_state_lengths(p.hdn))
        slots = Set{Int}()
        virtual = AnviLLM.dory2_virtual(p, k)
        for (i, phys) in pairs(virtual)
            kind = p.pattern[phys + 1]
            kind == 'M' && push!(recurrent, rbytes)
            kind == '*' || continue
            # Virtual layers that share a cache slot (llama.cpp's `cache_layer`) share one cache.
            slot = AnviLLM.dory2_cache_slot(p, k, i - firstindex(virtual), kv_mode)
            slot in slots && continue
            push!(slots, slot)
            push!(attention, (; p.hd, p.nh, p.nkv, window = 0))
        end
    elseif arch == "nemochonk"
        # A block whose `head_count_kv` is 0 is a Householder delta net, the others indexed attention.
        rbytes = 4 * sum(AnviLLM.hdn_state_lengths(AnviLLM.nemochonk_hdn_spec(md)))
        hd = Int(key("attention.key_length"))
        for L in 0:(Int(key("block_count")) - Int(key("nextn_predict_layers", 0)) - 1)
            iszero(at(nkv, L)) ? push!(recurrent, rbytes) : push!(attention, (; hd, nh = at(nh, L), nkv = at(nkv, L), window = 0))
        end
    else
        throw(ArgumentError("no memory layout for architecture $arch"))
    end
    return attention, recurrent
end

# Scores scratch of attention over `ns` positions, as `buffers(::Attention, ...)` sizes it.
scores_bytes(a::AttentionShape, ns) = 4 * AnviLLM.attention_scratch_length(ns, a.nh, a.hd; tokens = AnviLLM.COLS_MAX)

# Prompt attention's staging of block caches, as `ModelState` allocates it with one part.
function staging_bytes(attention, chunk, cache_k, cache_v)
    chunk > AnviLLM.COLS_MAX && !isempty(attention) && (cache_k isa AnviLLM.KVBlockFormat || cache_v isa AnviLLM.KVBlockFormat) || return 0
    return 2 * 2 * AnviLLM.STAGE_POSITIONS * maximum(a -> a.hd * a.nkv, attention) +
        4 * maximum(a -> AnviLLM.chunk_acc_length(chunk, a.nh, a.hd), attention)
end

# The bytes of one copy of the state's non-rollbackable parts: the recurrent states and the
# sliding-window rings of `window + chunk - 1` positions, keys in `cache_k` and values in `cache_v`.
function snapshot_bytes(attention, recurrent, chunk; cache_k = AnviLLM.F16Format(), cache_v = AnviLLM.F16Format())
    kv(a) = a.nkv * (AnviLLM.kv_row_bytes(cache_k, a.hd) + AnviLLM.kv_row_bytes(cache_v, a.hd))
    return sum(recurrent; init = 0) + sum(a -> kv(a) * (a.window + chunk - 1), filter(a -> !iszero(a.window), attention); init = 0)
end

# Per-position and fixed bytes of one `ModelState` over `attention` and `recurrent` layers
# with prompt chunks of `chunk` positions, for any context of at least the longest window
# plus `chunk`: full-attention caches grow with the context, sliding-window rings hold
# `window + chunk - 1` positions. The shared scores scratch is bounded by the sum of the
# largest full-attention one (linear in the context, one chunk of rounding included) and
# the largest windowed one. The recurrent states and rings are held `copies` times (the
# state, its snapshots, a speculator's trail). Keys are stored in format `cache_k` and values
# in `cache_v`, both `Float16` by default as the engine's `ModelState` holds them.
#
# With `reach`, the full-attention layers attend densely over at most that many positions (a
# QSA model's `dense_until`), so their scores scratch does not grow with the context.
function state_layout(attention, recurrent, chunk, copies; cache_k = AnviLLM.F16Format(), cache_v = AnviLLM.F16Format(), reach = nothing)
    full = filter(a -> iszero(a.window), attention)
    ring = filter(a -> !iszero(a.window), attention)
    kv(a) = a.nkv * (AnviLLM.kv_row_bytes(cache_k, a.hd) + AnviLLM.kv_row_bytes(cache_v, a.hd))
    per_position = sum(kv, full; init = 0)
    fixed = copies * snapshot_bytes(attention, recurrent, chunk; cache_k, cache_v)
    if !isempty(full) && !isnothing(reach)
        fixed += maximum(a -> scores_bytes(a, reach), full)
    elseif !isempty(full)
        a = full[argmax([a.nh * (a.hd + 2) for a in full])]
        # attention_scratch_length is linear in cld(ns, ATTN_CHUNK); per position its slope.
        slope = scores_bytes(a, 2AnviLLM.ATTN_CHUNK) - scores_bytes(a, AnviLLM.ATTN_CHUNK)
        per_position += cld(slope, AnviLLM.ATTN_CHUNK)
        fixed += slope
    end
    fixed += maximum(a -> scores_bytes(a, a.window + chunk - 1), ring; init = 0)
    fixed += staging_bytes(attention, chunk, cache_k, cache_v)
    return per_position, fixed
end

# The most positions a QSA model's attention layers attend densely (`dense_until`), or `nothing`
# when the model has no indexer or a full-attention layer without one.
function dense_reach(md::AbstractDict)
    arch = String(md["general.architecture"])
    haskey(md, "$arch.attention.indexer.top_k") || return nothing
    # nemochonk's attention layers attend to the `top_k` cells their indexer chooses.
    arch == "nemochonk" && return Int(md["$arch.attention.indexer.top_k"])
    ratios = Int.(md["$arch.attention.compress_ratios"])
    rec = AnviLLM.qwen35_recurrent(md)
    layers = [r for (r, recurrent) in zip(ratios, rec) if !recurrent]
    (isempty(layers) || any(iszero, layers)) && return nothing
    return Int(md["$arch.attention.indexer.top_k"]) + maximum(layers) - 1
end

# The bytes per position of the indexers of a QSA model's attention layers (their raw and block keys
# in the key cache's format `cache_k`, and the chunk's scores of every block), and zero for any other architecture; with `head`,
# of the draft head's one layer only.
function indexer_bytes(md::AbstractDict, chunk; head::Bool = false, cache_k = AnviLLM.F16Format())
    arch = String(md["general.architecture"])
    haskey(md, "$arch.attention.indexer.key_length") || return 0
    key(k) = Int(md["$arch.$k"])
    if arch == "nemochonk"
        # Each attention layer's indexer keys, and the scores (`Int32`) of every cell in the step's and the chunk's
        # scratch, which hold one token's beyond `indexer_fixed_bytes`.
        layers = head ? 1 : length(first(layer_shapes(md)))
        return layers * AnviLLM.kv_row_bytes(cache_k, key("attention.indexer.key_length")) + 2 * 4
    end
    ratios = Int.(md["$arch.attention.compress_ratios"])
    rec = AnviLLM.qwen35_recurrent(md)
    layers = [r for (r, recurrent) in zip(ratios, rec) if r > 0 && !recurrent]
    isempty(layers) && return 0
    head && (layers = layers[1:1])
    dim = key("attention.indexer.key_length")
    row = AnviLLM.kv_row_bytes(cache_k, dim)
    return sum(r -> row + cld(row, r), layers) + cld(4chunk, minimum(layers))
end

# The bytes of one state's indexer scratch that do not grow with the context: nemochonk's chunk scores hold at most
# `TI_SCORE_BUDGET` (token, cell) pairs, or one token's cells; zero for any other architecture. The bound holds while every
# `indexed_attention!` scratch is sized with the default `budget` (`indexed_buffers`).
indexer_fixed_bytes(md::AbstractDict) = md["general.architecture"] == "nemochonk" ? 4 * AnviLLM.TI_SCORE_BUDGET : 0

# Prompt-chunk buffers, logits and the speculator's rows: an estimate from the model's widths
# (the residual stream and its normalized copies, the widest projection) for `chunk` rows.
function scratch_bytes(md::AbstractDict, chunk, draft_max)
    arch = String(md["general.architecture"])
    # A key that is an array has a value per layer (nemochonk's widths): the widest counts.
    key(k) = (v = get(md, "$arch.$k", 0); Int(v isa AbstractVector ? maximum(v) : v))
    n = key("embedding_length") * max(key("hyper_connection.count"), 1)
    wide = max(2key("feed_forward_length"), key("expert_used_count") * 2key("expert_feed_forward_length"), 4n)
    vocab = length(md["tokenizer.ggml.tokens"])
    row = 8n + 2wide
    # dory2's delta product layers and the seams of its loop keep chunk buffers of their own beside those widths.
    arch == "dory2" && (row += sum(AnviLLM.hdn_buffers(AnviLLM.dory2_params(md).hdn)) + sum(AnviLLM.chunk_seam_buffers(n, 1)))
    return 4 * (chunk * row + vocab * (draft_max + 3))
end

# The bytes a file's tensors take on the device: the per-layer embedding table stays in host memory.
tensor_bytes(f) = sum(t -> t.name == "per_layer_token_embd.weight" ? 0 : length(GGUFForge.raw_tensor_bytes(f, t.name)), f.tensor_infos; init = 0)

# The bytes of the expert tensors of the model's own layers, which `load_model` keeps in host memory when given an
# `expert_cache_mib`; with `mtp`, those of the next-token-prediction block too, which it keeps there with `expert_mtp`.
function expert_bytes(f; mtp::Bool = false)
    md = f.metadata
    nmain = Int(arch_key(md, "block_count", typemax(Int32))) - Int(arch_key(md, "nextn_predict_layers"))
    return sum(f.tensor_infos; init = 0) do t
        m = match(r"^blk\.(\d+)\..*_exps\.weight$", t.name)
        !isnothing(m) && (mtp || parse(Int, m[1]) < nmain) ? length(GGUFForge.raw_tensor_bytes(f, t.name)) : 0
    end
end

"""
    dory2_host_bytes(f) -> Int

The bytes of the tensors of the dory2 file `f` that the recipe reads on the host and does not place as they are: the
loop conditioning's heads (`loop_*` and the conditioned blocks' `loop_gamma`, `loop_beta`, `loop_gate` and
`loop_adapter_gate`, weights and biases), `state_alpha`, `loop_entry_norm` and the conditioned blocks' `attn_norm`. The
device holds what is computed from them instead ([`loop_constant_bytes`](@ref)).
"""
function dory2_host_bytes(f)
    p = AnviLLM.dory2_params(f.metadata)
    heads = ["loop_cond_up", "loop_cond_down", "loop_entry_gamma", "loop_entry_beta", "loop_exit_gate"]
    p.input_mixing && push!(heads, "loop_input_mix")
    norms = ["state_alpha.weight", "loop_entry_norm.weight"]
    for L in p.ninput:(p.ninput + p.nrec + p.nout - 1)
        append!(heads, ["blk.$L.loop_gamma", "blk.$L.loop_beta", "blk.$L.loop_gate"])
        iszero(p.adapter_rank) || push!(heads, "blk.$L.loop_adapter_gate")
        push!(norms, "blk.$L.attn_norm.weight")
    end
    names = [[h * ".weight" for h in heads]; [h * ".bias" for h in heads]; norms]
    for name in names
        haskey(f.index, name) || AnviLLM.dory2_fail("the file lacks the tensor $name")
    end
    return sum(name -> length(GGUFForge.raw_tensor_bytes(f, name)), names)
end

"""
    loop_constant_bytes(f, loops_max) -> Int

The device bytes of the loop constants the dory2 recipe places for every loop count up to `loops_max` (`Float32`): per
loop and conditioned layer (each recurrent block at every loop, each output block at the last), its scaled norm, shift,
gate and adapter gate; per loop after the first, the entry's scaled norm, shift and input mix (with input mixing); per
loop, the exit gate; and once, `softplus` of `state_alpha`.
"""
function loop_constant_bytes(f, loops_max::Integer)
    p = AnviLLM.dory2_params(f.metadata)
    layer = 3p.n + p.adapter_rank
    entry = (2 + p.input_mixing) * p.n
    per_count(k) = k * (p.nrec * layer + p.n) + (k - 1) * entry + p.nout * layer
    return 4 * (p.n + sum(per_count, 1:loops_max; init = 0))
end

"""
    loop_settings(md, loops, loops_max, loop_kv) -> (loops, loops_max, loop_kv)

The loop options of the model with GGUF metadata `md`, as `--loops`, `--loops-max` and `--loop-kv` (or an override
file's `loops`, `loops_max` and `loop_kv`) give them, each `nothing` when not given. For a dory2 model, the defaults are
the file's `num_loops`, then `loops`, then the file's `recurrent_kv_cache_mode`, and `1 ≤ loops ≤ loops_max ≤
dory2.loop_conditioning.max_loops`. For any other architecture all three are `nothing`. Anything else is an
`ArgumentError`.
"""
function loop_settings(md::AbstractDict, loops, loops_max, loop_kv)
    arch = String(md["general.architecture"])
    if arch != "dory2"
        isnothing(loops) && isnothing(loops_max) && isnothing(loop_kv) && return nothing, nothing, nothing
        throw(ArgumentError("loops, loops_max and loop_kv (--loops, --loops-max, --loop-kv) apply to dory2 models; the architecture is $arch"))
    end
    p = AnviLLM.dory2_params(md)
    range = "1:$(p.max_loops) (dory2.loop_conditioning.max_loops)"
    from = isnothing(loops) ? " (the file's dory2.num_loops)" : ""
    loops = Int(something(loops, p.loops_default))
    1 <= loops <= p.max_loops || throw(ArgumentError("loops = $loops$from is outside $range"))
    loops_max = Int(something(loops_max, loops))
    1 <= loops_max <= p.max_loops || throw(ArgumentError("loops_max = $loops_max is outside $range"))
    loops <= loops_max || throw(ArgumentError("loops = $loops$from exceeds loops_max = $loops_max"))
    loop_kv = something(loop_kv, p.kv_mode)
    loop_kv in (:per_loop, :last_loop) || throw(ArgumentError("loop_kv must be per_loop or last_loop, not $loop_kv"))
    return loops, loops_max, loop_kv
end

loop_draft_loops(loops_max) = "--spec-type draft-loop drafts with one loop and needs loops_max of at least 2, not $loops_max"

"""
    memory_layout(f; chunk = 512, snapshots = 4, draft = nothing, draft_max = 0, head = draft_max > 0,
                  cache_k = AnviLLM.F16Format(), cache_v = AnviLLM.F16Format(), expert_cache_mib = nothing,
                  expert_static_mib = 0, loops_max = nothing, loop_kv = nothing, draft_vocab = nothing) -> MemoryLayout

What serving the model in GGUF file `f` takes, with prompt chunks of `chunk` positions, the
engine's `snapshots` and key and value caches stored in formats `cache_k` and `cache_v`.
With `draft_max > 0`, decoding is speculative: the state keeps a trail of `draft_max + 1` copies of the recurrent states.
With `head` (default: when `draft_max > 0`), the draft head of `draft` (a GGUF file, or `nothing` for `f`'s own) adds its weights
(if a separate file), its one attention layer's cache and its chunk buffers; a DFlash drafter (`draft` of architecture `dflash`)
adds its weights and what [`dflash_layout`](@ref) counts; the head of `f`'s own file, for an architecture whose store serves the head's experts, adds what
[`mtp_state_layout`](@ref) counts, with its output rows of the token ids `draft_vocab` (`AnviLLM.read_draft_vocab`) when given. Without a head the drafts come from n-gram lookups alone.
With `expert_cache_mib`, the experts of the model's own layers stay in host memory: the weights count
the cache's `expert_cache_mib` MiB of device slots in place of them, and in place of the experts of `f`'s next-token-prediction
block too where the store serves a head's experts (`AnviLLM.mtp_in_store`: nemochonk).
`expert_static_mib` MiB of further device slots hold the experts that stay on the device (`AnviLLM.load_model`); a head whose
experts the store serves takes its device bytes out of them, which the state counts as well, so the weights are an upper bound.
A dory2 model is sized for `loops_max` loops with its recurrent attention's caches kept as `loop_kv` says ([`layer_shapes`](@ref));
its weights count the loop constants of every count up to `loops_max` ([`loop_constant_bytes`](@ref)) in place of the tensors
they are computed from ([`dory2_host_bytes`](@ref)), and with `draft_max > 0` its state adds the buffers of a speculator for each
loop count below `loops_max`. Under `last_loop` the engine keeps no snapshots or checkpoints, so none are counted
whatever `snapshots` says.
"""
function memory_layout(
        f; chunk::Integer = 512, snapshots::Integer = 4, draft = nothing, draft_max::Integer = 0, head::Bool = draft_max > 0,
        cache_k = AnviLLM.F16Format(), cache_v = AnviLLM.F16Format(),
        expert_cache_mib::Union{Nothing, Integer} = nothing,
        expert_static_mib::Integer = 0,
        loops_max::Union{Nothing, Integer} = nothing, loop_kv::Union{Nothing, Symbol} = nothing, draft_vocab = nothing,
    )
    md = f.metadata
    attention, recurrent = layer_shapes(md; loops_max, loop_kv)
    # Under `last_loop` the engine keeps no snapshots or checkpoints.
    last_loop = md["general.architecture"] == "dory2" && something(loop_kv, AnviLLM.dory2_params(md).kv_mode) === :last_loop
    last_loop && (snapshots = 0)
    drafting = draft_max > 0
    per_position, fixed = state_layout(attention, recurrent, chunk, 1 + snapshots + (drafting ? draft_max + 1 : 0); cache_k, cache_v, reach = dense_reach(md))
    per_position += indexer_bytes(md, chunk; cache_k)
    fixed += scratch_bytes(md, chunk, drafting ? draft_max : 0) + indexer_fixed_bytes(md)
    weights = tensor_bytes(f)
    # The main model's `token_embd` stays in host memory when its recipe says so.
    AnviLLM.keeps_embedding_on_host(f) && (weights -= length(GGUFForge.raw_tensor_bytes(f, "token_embd.weight")))
    # Where the store serves the head's experts (`Engine`'s `expert_mtp`), the device holds none of the file's head experts:
    # they are in the store with the head, and not read without it.
    isnothing(expert_cache_mib) || (weights += (Int(expert_cache_mib) << 20) - expert_bytes(f; mtp = AnviLLM.mtp_in_store(f)))
    weights += Int(expert_static_mib) << 20
    if md["general.architecture"] == "dory2"
        counts = something(loops_max, AnviLLM.dory2_params(md).max_loops)
        weights += loop_constant_bytes(f, counts) - dory2_host_bytes(f)
        # Each loop count below `loops_max` drafts with a speculator of its own, beside the one `scratch_bytes` counts.
        drafting && (fixed += (counts - 1) * AnviLLM.speculator_buffer_bytes(length(md["tokenizer.ggml.tokens"]), 0, draft_max))
    end
    snapshot = last_loop ? 0 : snapshot_bytes(attention, recurrent, chunk; cache_k, cache_v)
    if head && !isnothing(draft) && get(draft.metadata, "general.architecture", nothing) == "dflash"
        dp, df, ds = dflash_layout(draft, f, chunk, snapshots)
        per_position += dp
        fixed += df
        snapshot += ds
        weights += tensor_bytes(draft)
    elseif head && isnothing(draft) && AnviLLM.store_serves_head(Val(Symbol(md["general.architecture"])))
        hp, hf, rows = mtp_state_layout(f, chunk, max(draft_max, 1); cache_k, cache_v, vocab = draft_vocab)
        per_position += hp
        fixed += hf
        weights += rows
    elseif head
        # The head is one full-attention layer of the target's shape (the nextn block of qwen35, qwen4exp and nemochonk).
        hp, hf = state_layout(filter(a -> iszero(a.window), attention)[1:1], Int[], chunk, 1; cache_k, cache_v, reach = dense_reach(md))
        per_position += hp + indexer_bytes(md, chunk; head = true, cache_k)
        fixed += hf + scratch_bytes(md, chunk, 0) + indexer_fixed_bytes(md)
        isnothing(draft) || (weights += tensor_bytes(draft))
    end
    return MemoryLayout(weights, per_position, fixed, snapshot)
end

"""
    mtp_state_layout(f, chunk, nmax; cache_k, cache_v, vocab = nothing) -> (per_position, fixed, rows)

The device bytes of the `DraftState` of the head in `f`'s own file, for an architecture whose store serves the head's
experts, as `AnviLLM.mtp_device_bytes` counts them for `load_model`'s `expert_mtp` (every such architecture defines it),
with prompt chunks of `chunk` and up to `nmax` drafts per cycle, the store's layers predicting `expert_used_count` experts.
With `vocab`, the token ids the head may propose (`AnviLLM.read_draft_vocab`), the state scores those tokens only and
`rows` is the head's copy of their output rows and their ids; without, `rows` is 0.

The indexer's chunk scratch is sized by the tokens whose scores it holds at once (`AnviLLM.ti_group`): every token of a
chunk up to `TI_SCORE_BUDGET ÷ chunk` positions, fewer above, one past `TI_SCORE_BUDGET`. `per_position` is the slope
where it holds one token's; `fixed` is the rest at `top_k` positions, where the buffers sized by that group are at their
largest and the attention scratch at its full `top_k`, plus the scores' bound of `TI_SCORE_BUDGET` pairs. Throws
`ArgumentError` with [`head_chunk_error`](@ref)'s message when a chunk's tokens at `top_k` positions are more than
`TI_SCORE_BUDGET` pairs. The alignment a device gives each cache array (`cache_alloc_len`, at most 512 bytes on ROCm) is
left out, as in every layout.
"""
function mtp_state_layout(f, chunk::Integer, nmax::Integer; cache_k = AnviLLM.F16Format(), cache_v = AnviLLM.F16Format(), vocab = nothing)
    md = f.metadata
    arch = md["general.architecture"]
    msg = head_chunk_error(md, chunk)
    isnothing(msg) || throw(ArgumentError(msg))
    npred = Int(md["$arch.expert_used_count"])
    bytes(nctx) = AnviLLM.mtp_device_bytes(f, AnviLLM.KernelAbstractions.CPU(); nmax, nctx, chunk, cache_k, cache_v, npred, vocab)
    N = AnviLLM.TI_SCORE_BUDGET
    top = Int(md["$arch.attention.indexer.top_k"])
    at_top = bytes(top)
    per_position = cld(bytes(2N).state - bytes(N).state, N)
    return per_position, at_top.state - per_position * top + indexer_fixed_bytes(md), at_top.vocab
end

# Why `mtp_state_layout` cannot bound the head state of the model with metadata `md` for prompt chunks of `chunk`, or
# `nothing`: the indexer's chunk scores must hold a whole chunk's tokens at `top_k` positions within `TI_SCORE_BUDGET`.
function head_chunk_error(md::AbstractDict, chunk::Integer)
    arch = md["general.architecture"]
    AnviLLM.store_serves_head(Val(Symbol(arch))) || return nothing
    N = AnviLLM.TI_SCORE_BUDGET
    top = Int(md["$arch.attention.indexer.top_k"])
    top * chunk <= N && return nothing
    return "chunk = $chunk tokens at top_k = $top positions exceed the indexer's score budget of $N pairs; the draft head needs a chunk of at most $(N ÷ top)"
end

"""
    dflash_layout(draft, f, chunk, snapshots) -> (per_position, fixed, snapshot)

The device bytes the DFlash drafter file `draft` adds to serving the target file `f` (its weights
aside): its Float16 keys and values (a full layer's per position; a sliding layer's ring of
`window + chunk - 1` positions in the state and in each of the `snapshots`), the target's capture of
the drafter's target layers, the inject buffers for `chunk` positions and the draft block's buffers,
each set with the Float16 scratch of its widest matrix product. `snapshot` is what one snapshot
adds: the rings and their records.
"""
function dflash_layout(draft, f, chunk::Integer, snapshots::Integer)
    variant = AnviLLM.dflash_variant(draft)
    variant === :DFLASH2 || throw(ArgumentError(lazy"the DFlash drafter is the $variant variant; only DFLASH2 is supported"))
    dm, md = draft.metadata, f.metadata
    key(k) = Int(dm["dflash.$k"])
    E, nl, hd = key("embedding_length"), key("block_count"), key("attention.key_length")
    nq, nk = key("attention.head_count") * hd, key("attention.head_count_kv") * hd
    window = Int(get(dm, "dflash.attention.sliding_window", 0))
    sliding = window > 0 ? count(Bool, dm["dflash.attention.sliding_window_pattern"]) : 0
    kv, ring = 2 * 2 * nk, window + chunk - 1
    per_position = kv * (nl - sliding)
    snapshot = sliding * (kv + sizeof(Int)) * ring
    capture = 4 * chunk * length(dm["dflash.target_layers"]) * Int(md["$(md["general.architecture"]).embedding_length"])
    inject = 4 * chunk * (E + 2nk + 1)
    T, k, r = Int(get(dm, "dflash.block_size", 16)), key("selector_top_k"), key("selector_rank")
    n, V = T - 1, length(md["tokenizer.ggml.tokens"])
    cd = 2 * key("conv_kernel_size") * (E ÷ key("conv_group_size"))
    npred = 1 + (n - 1) * k
    block = 4 * (T * (2 + 3E + cd + 2nq + 2nk + 2key("feed_forward_length")) + n * (E + V + 3k + r + r * k + k + k^2) + npred * (1 + r))
    # The packed matmul operands: the inject's products over `chunk` columns, the block's over `T`.
    fmt(g, name) = (AnviLLM.quant_format(GGUFForge.tensor_meta(g, name).dtype), Int(GGUFForge.tensor_meta(g, name).dims[end]))
    packed(T, ws) = 2 * maximum(((fm, K),) -> AnviLLM.matmul_scratch_length(fm, K, T), ws)
    mats(s) = [fmt(draft, "blk.$L.$s.weight") for L in 0:(nl - 1)]
    injected = [fmt(draft, "fc.weight"); mats("attn_k"); mats("attn_v")]
    inject += packed(chunk, injected)
    output = haskey(f.index, "output.weight") ? "output.weight" : "token_embd.weight"
    names = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "attn_conv_proj", "ffn_conv_proj")
    weights = [fmt(f, output); fmt(draft, "selector_hidden.weight"); reduce(vcat, mats.(names))]
    block += packed(T, weights)
    # The feed-forward activations the down product reads, and the few-column scratch of any product.
    few(T, ws) = AnviLLM.few_scratch([(; fmt = fm, K) for (fm, K) in ws], T)
    block += 4 * T * maximum(last, mats("ffn_down")) + max(few(T, weights), few(min(chunk, last(AnviLLM.FEW_COLS)), injected))
    # The best `k` of each span of the vocabulary, as ids and values.
    block += 2 * 4 * k * n * cld(V, AnviLLM.TOPK_SPAN)
    return per_position, sliding * kv * ring * (1 + snapshots) + capture + inject + block, snapshot
end

# Context lengths are multiples of this: fewer distinct cache sizes to tune attention for.
const CTX_STEP = 4096

"""
    fit_context(free, layout; margin, trained, loaded = false) -> Int

The largest context, a multiple of $CTX_STEP up to `trained` (the model's `context_length`),
whose states fit in `free` bytes of device memory beside `margin`, and beside the weights
unless they are already `loaded` (counted as the files' size plus [`WEIGHTS_SLACK`](@ref)).
Throws `ArgumentError` when not even $CTX_STEP positions fit.
"""
function fit_context(free::Integer, l::MemoryLayout; margin::Integer, trained::Integer, loaded::Bool = false)
    avail = free - margin - l.fixed - (loaded ? 0 : l.weights + WEIGHTS_SLACK)
    n = fld(max(avail, 0), l.per_position)
    ctx = n >= trained ? Int(trained) : n ÷ CTX_STEP * CTX_STEP
    ctx >= min(CTX_STEP, trained) || throw(
        ArgumentError(
            "the model does not fit: $(gib(free)) GiB of device memory are free; $(loaded ? "" : "its weights take $(gib(l.weights)) GiB, ")" *
                "its state $(gib(state_bytes(l, CTX_STEP))) GiB at $CTX_STEP positions, with $(gib(margin)) GiB kept free"
        )
    )
    return ctx
end

gib(b) = round(b / 2^30; digits = 2)

"""
    check_state_fits(layout, ctx, free; margin) -> ctx

`ctx`, when the states for `ctx` positions ([`state_bytes`](@ref)) and `margin` fit in `free`
bytes of device memory beside the loaded weights; else throws `ArgumentError`. Device memory
over-subscribed this way is not refused by the driver: buffers are evicted to host memory
and every step slows to a crawl.
"""
function check_state_fits(l::MemoryLayout, ctx::Integer, free::Integer; margin::Integer)
    need = state_bytes(l, ctx) + margin
    need <= free ||
        throw(ArgumentError("ctx $ctx needs $(gib(need)) GiB of device memory beside the weights, with $(gib(margin)) GiB kept free; $(gib(free)) GiB are free"))
    return Int(ctx)
end

# The most device memory a served model takes beyond its layout's states once its weights are
# on the device: workspace and pool overhead the layout leaves out. Measured on the R9700 with
# requests of 32K and 105K–189K tokens: Qwen3.8-27B-TurboFCFusion (own block, 3 drafts, 131072
# positions) 0.81 GiB, Qwen3.8-27B-pi (3 drafts, 131072) 0.38, Muse Glimmer 30B (131072) 0.31,
# Ornith-1.5-35B-A3B (1 draft, 262144) 0.12.
const STATE_SLACK = 2^30

# Device memory left unused beyond `STATE_SLACK`, for the desktop and other processes: a
# model's peak stays this far below the device's memory (29.86 of 31.86 GiB on the R9700).
const DEVICE_RESERVE = 2^31

# Device memory kept free beyond the computed states.
const MARGIN = STATE_SLACK + DEVICE_RESERVE

# What the weights take on the device beyond the files' tensor bytes, counted before they are
# loaded (measured 0.12 GiB for Qwen3.8-27B-pi with its draft file, 0.11 for
# Qwen3.8-27B-TurboFCFusion, 0.58 for Ornith-1.5-35B-A3B, 0.31 for Muse Glimmer 30B; 0.3–0.8 GiB
# stays in use by the process after the model is freed).
const WEIGHTS_SLACK = 2^30

# --- model discovery ------------------------------------------------------------------------

"""
    ModelEntry

A model the router serves: its `id` in the API, other `aliases` that select it, the GGUF
`path`, the `draft` file of its next-token-prediction block (`nothing`: no drafting) with
`draft_max` proposals per step, a context `ctx` set by its override file (`nothing`: the
largest that fits), its trained context, the [`MemoryLayout`](@ref), the sampling defaults
of its override file, `error`, a problem with its override file reported when the model
is requested, the key and value cache formats, `draft_vocab`, the token id list the draft
head is limited to (`nothing`: the whole vocabulary), the `context_shift`, `keep`, `expert_cache_mib`, `ctx_checkpoints`,
`checkpoint_min_step` and `cache_ram_mib` settings, and the expert store options `expert_static_mib`, `expert_host_mib`
and `expert_calibration`, of [`Engine`](@ref), the `draft_options` that go with a DFlash `draft`, a dory2 model's `loops`,
`loops_max` and `loop_kv` ([`loop_settings`](@ref); `nothing` for other architectures), and `expert_disk_cache_mib`.
"""
struct ModelEntry
    id::String
    aliases::Vector{String}
    path::String
    arch::String
    draft::Union{Nothing, String}
    draft_max::Int
    ctx::Union{Nothing, Int}
    trained::Int
    layout::MemoryLayout
    sampling::Dict{String, Any}
    error::Union{Nothing, String}
    cache_k::AnviLLM.KVFormat
    cache_v::AnviLLM.KVFormat
    draft_vocab::Union{Nothing, String}
    context_shift::Bool
    keep::Int
    expert_cache_mib::Union{Nothing, Int}
    rope::AnviLLM.RopeScaling
    spec_type::Union{Nothing, String}   # llama.cpp's `--spec-type` list, as the override file gives it
    lookup_options::NamedTuple          # keywords of `AnviLLM.Lookup`
    ctx_checkpoints::Int
    checkpoint_min_step::Int
    cache_ram_mib::Int
    expert_static_mib::Int
    expert_host_mib::Int
    expert_calibration::Union{Nothing, String}
    draft_options::NamedTuple           # `draft_min`, `draft_p_min`, `draft_p_cum` and `draft_sampling` of `Engine`, as the override file gives them
    loops::Union{Nothing, Int}
    loops_max::Union{Nothing, Int}
    loop_kv::Union{Nothing, Symbol}
    expert_disk_cache_mib::Int
    override_kv::Vector{Pair{String, Any}}  # llama.cpp's `--override-kv`, from the override file
end
ModelEntry(args::Vararg{Any, 17}) = ModelEntry(args..., AnviLLM.NO_ROPE_SCALING, nothing, (;))
ModelEntry(args::Vararg{Any, 18}) = ModelEntry(args..., nothing, (;))
ModelEntry(args::Vararg{Any, 20}) = ModelEntry(args..., DEFAULT_CTX_CHECKPOINTS, DEFAULT_CHECKPOINT_MIN_STEP, DEFAULT_CACHE_RAM_MIB)
ModelEntry(args::Vararg{Any, 23}) = ModelEntry(args..., 0, 0, nothing)
ModelEntry(args::Vararg{Any, 26}) = ModelEntry(args..., (;))
ModelEntry(args::Vararg{Any, 27}) = ModelEntry(args..., nothing, nothing, nothing)
ModelEntry(args::Vararg{Any, 30}) = ModelEntry(args..., AnviLLM.DEFAULT_DISK_CACHE_MIB)
ModelEntry(args::Vararg{Any, 31}) = ModelEntry(args..., Pair{String, Any}[])

# Proposals per step without an override, by architecture: the fastest measured
# (docs/src/server.md, "Speculative decoding").
const DEFAULT_DRAFT_MAX = Dict("qwen35" => 3, "qwen35moe" => 1, "qwen4exp" => 2)

# The proposals per step of a model with a draft in router mode: the override file's `draft_max`, else the architecture's
# `DEFAULT_DRAFT_MAX`, else the CLI's 2 for a `draft` the override file names and 0 (no drafting) for one found by discovery.
router_draft_max(o::AbstractDict, arch::AbstractString) = get(o, "draft_max", get(DEFAULT_DRAFT_MAX, arch, haskey(o, "draft") ? 2 : 0))

# The proposals per step of `serve` and `Engine` when `draft_max` is not given: 1 for a nemochonk model's own head,
# which decodes slower than plain decoding at 2 (bench/nano/speed_mtp.jl), else 2.
function cli_draft_max(model_path, draft; override_kv = ())
    (isnothing(draft) || !isfile(draft) || !samefile(draft, model_path)) && return 2
    f = AnviLLM.read_split_gguf(model_path; override_kv)
    try
        return get(f.metadata, "general.architecture", "") == "nemochonk" ? 1 : 2
    finally
        unmap!(f)
    end
end

archs_of(f) = [m.sig.parameters[2].parameters[1] for m in methods(f) if m.sig isa DataType]

arch_key(md, k, default = 0) = get(md, String(md["general.architecture"]) * "." * k, default)

# Whether the file holds its own next-token-prediction block, as `load_draft_head` reads it.
function has_draft_block(f)
    md = f.metadata
    Int(arch_key(md, "nextn_predict_layers")) >= 1 || return false
    return haskey(f.index, "blk.$(Int(arch_key(md, "block_count")) - 1).nextn.eh_proj.weight")
end

"""
    gguf_role(name, f) -> (role, reason)

What the GGUF file `f` (named `name`) is to the router: `:main`, a model it can serve;
`:draft`, a file that holds only next-token-prediction blocks (every block is one, or block
0 is missing); or `:skip`, with `reason`. Projector files (`mmproj*` names, `general.type`
`mmproj`, architecture `clip`) are skipped, as are files without a chat template and
architectures AnviLLM has no recipe for.
"""
function gguf_role(name::AbstractString, f)
    md = f.metadata
    arch = get(md, "general.architecture", nothing)
    arch isa AbstractString || return :skip, "no general.architecture"
    (startswith(name, "mmproj") || get(md, "general.type", "") == "mmproj" || arch == "clip") && return :skip, "a multimodal projector"
    blocks = Int(arch_key(md, "block_count"))
    if Int(arch_key(md, "nextn_predict_layers")) >= max(blocks, 1) || !any(t -> startswith(t.name, "blk.0."), f.tensor_infos)
        return :draft, "holds only next-token-prediction blocks"
    end
    haskey(md, "tokenizer.chat_template") || return :skip, "no chat template"
    Symbol(arch) in archs_of(AnviLLM.recipe) || return :skip, "no recipe for architecture $arch"
    return :main, ""
end

# The file name without `.gguf` and without a trailing quantization tag (`-Q4_K_M`,
# `-UD-Q4_K_XL`, `-Q8_0`, `-BF16`).
function base_name(path)
    stem = model_stem(path)
    return replace(stem, r"-(UD-)?(I?Q\d\w*|BF16|F16|F32|MXFP4\w*)$"i => "")
end

"""
    sidecar_draft(main, drafts) -> Union{Nothing, String}

The draft file among `drafts` (path => GGUF file pairs of draft-only files) for the main
model `main` (a path => file pair): one whose architecture, number of main layers,
embedding width and vocabulary match, and whose `general.name` is the model's or whose
name is `mtp-` and the model's, quantization tags aside (`mtp-Qwen3.8-27B-pi-Q8_0.gguf` for
`Qwen3.8-27B-pi-Q4_K_M.gguf`). `nothing` when no file matches, and also when several do.
"""
function sidecar_draft(main, drafts)
    mpath, mf = main
    m = mf.metadata
    layers(md) = Int(arch_key(md, "block_count")) - Int(arch_key(md, "nextn_predict_layers"))
    named(md) = String(get(md, "general.name", ""))
    matches = String[]
    for (dpath, df) in drafts
        d = df.metadata
        d["general.architecture"] == m["general.architecture"] && has_draft_block(df) || continue
        layers(d) == layers(m) && arch_key(d, "embedding_length") == arch_key(m, "embedding_length") || continue
        length(d["tokenizer.ggml.tokens"]) == length(m["tokenizer.ggml.tokens"]) || continue
        same_name = !isempty(named(m)) && named(d) == named(m)
        (same_name || base_name(dpath) == "mtp-" * base_name(mpath)) && push!(matches, dpath)
    end
    return length(matches) == 1 ? only(matches) : nothing
end

# An override file's RoPE keys: the command-line options' names with `_` for `-`, without the dashes.
const ROPE_OVERRIDE_KEYS = (
    "rope_scaling", "rope_scale", "rope_freq_base", "rope_freq_scale", "yarn_orig_ctx", "yarn_ext_factor", "yarn_attn_factor",
    "yarn_beta_slow", "yarn_beta_fast",
)

# The RoPE settings of a model: `base` (the command line's) with the override file's `o` set over them.
function entry_rope(o, base::AnviLLM.RopeScaling)
    args = Dict{Symbol, Any}(f => getfield(base, f) for f in fieldnames(AnviLLM.RopeScaling))
    for k in ROPE_OVERRIDE_KEYS
        haskey(o, k) && rope_option!(args, "--" * replace(k, "_" => "-"), string(o[k]))
    end
    return AnviLLM.RopeScaling(; args...)
end
# The n-gram options of `AnviLLM.Lookup` by their llama.cpp flag names with underscores (`spec_ngram_mod_n_match`), and its cache files.
const LOOKUP_INT_KEYS = Tuple(replace(n[3:end], '-' => '_') for n in LOOKUP_INT_FLAGS)
const LOOKUP_FILE_KEYS = ("lookup_cache_static", "lookup_cache_dynamic")
const OVERRIDE_KEYS = ("alias", "ctx", "draft", "draft_max", "draft_min", "draft_p_min", "draft_p_cum", "draft_sampling", "draft_vocab", "spec_type", LOOKUP_INT_KEYS..., LOOKUP_FILE_KEYS..., "sampling", "cache_type_k", "cache_type_v", "context_shift", "keep", "expert_cache_mib", "expert_static_mib", "expert_host_mib", "expert_disk_cache_mib", "expert_calibration", "ctx_checkpoints", "checkpoint_min_step", "cache_ram_mib", "reasoning_budget", "reasoning_budget_message", "loops", "loops_max", "loop_kv", "override_kv", ROPE_OVERRIDE_KEYS...)
# The request fields an override file's `sampling` table sets, and those of them that are counts.
const SAMPLING_COUNT_KEYS = ("repeat_last_n", "dry_allowed_length", "dry_penalty_last_n", "min_keep")
const SAMPLING_KEYS = (
    "temperature", "top_k", "top_p", "min_p", "repeat_penalty", "frequency_penalty", "presence_penalty", "typical_p", "top_n_sigma",
    "xtc_probability", "xtc_threshold", "dynatemp_range", "dynatemp_exponent", "dry_multiplier", "dry_base", "mirostat", "mirostat_tau",
    "mirostat_eta", "samplers", "dry_sequence_breakers", SAMPLING_COUNT_KEYS...,
)

"""
    read_override(path) -> Dict{String, Any}

The settings in the override file `path`, read with the TOML standard library: `alias`
(the model's id in the API; the file name stays an alias), `ctx`, `draft` (a GGUF file,
relative to the override file's directory, or `false` for no drafting), `draft_max`,
`draft_min` (an integer of at least 0), `draft_p_min` (a number from 0 to 1) and `draft_sampling` (`"greedy"` or `"probabilistic"`), as
`--spec-draft-n-min`, `--spec-draft-p-min` and `--spec-draft-sampling` for a DFlash `draft`, and `draft_p_cum` (a number from 0
to 1) as `--spec-draft-p-cum`,
`draft_vocab` (a token id list file for `AnviLLM.read_draft_vocab`, relative to the same
directory), a `sampling` table of request defaults, `cache_type_k`/`cache_type_v` (names as
[`cache_format`](@ref) takes them), and `context_shift` (a boolean) and `keep` (an integer of at
least -1) as [`Engine`](@ref) takes them, and `expert_cache_mib` (a positive integer: the MiB of device slots for experts kept in
host memory, as `--expert-cache-mib`), `expert_static_mib` and `expert_host_mib` (integers of at least 0: MiB of device slots and of pinned host memory for the
experts the calibration ranks highest, as `--expert-static-mib` and `--expert-host-mib`), `expert_disk_cache_mib` (an integer of at least 0, as
`--expert-disk-cache-mib`), `expert_calibration` (a file, relative to the override file's
directory, that must exist; `--expert-calibration`), `spec_type` (llama.cpp's `--spec-type` list; without `draft-mtp` the model runs without its
draft head), the n-gram options named as the flags with underscores (`spec_ngram_mod_n_match`, `spec_ngram_simple_size_m`, ...; integers),
`lookup_cache_static` / `lookup_cache_dynamic` (files, relative to the override file's directory; the static one must exist), and
`ctx_checkpoints`, `checkpoint_min_step` (integers of at least 0) and `cache_ram_mib` (an integer of at least -1), as `--ctx-checkpoints`,
`--checkpoint-min-step` and `--cache-ram`, and `reasoning_budget` (an integer of at least -1) and `reasoning_budget_message` (a string), as
`--reasoning-budget` and `--reasoning-budget-message`, and a dory2 model's `loops`, `loops_max` (positive integers) and `loop_kv`
(`"per_loop"` or `"last_loop"`), as `--loops`, `--loops-max` and `--loop-kv`, and `override_kv` (a string or an array of strings, as
`--override-kv` takes them; the result holds the `key => value` pairs of `AnviLLM.parse_override_kv`). Throws `ArgumentError` for other keys, values of the
wrong type, unknown cache types, and a `draft` or `draft_vocab` file that does not exist.
"""
function read_override(path::AbstractString)
    t = try
        TOML.parsefile(path)
    catch e
        e isa TOML.ParserError || rethrow()
        throw(ArgumentError("$path: " * sprint(showerror, e)))
    end
    bad(msg) = throw(ArgumentError("$path: $msg"))
    for k in keys(t)
        k in OVERRIDE_KEYS || bad("unknown key $k (known: $(join(OVERRIDE_KEYS, ", ")))")
    end
    haskey(t, "alias") && !(t["alias"] isa String && !isempty(t["alias"])) && bad("alias must be a non-empty string")
    haskey(t, "draft_max") && !(t["draft_max"] isa Integer && t["draft_max"] >= 0) && bad("draft_max must be a non-negative integer (0: no speculation)")
    for k in ("ctx", "expert_cache_mib", "loops", "loops_max")
        haskey(t, k) && !(t[k] isa Integer && t[k] >= 1) && bad("$k must be a positive integer")
    end
    if haskey(t, "draft")
        d = t["draft"]
        if d isa String
            t["draft"] = d = abspath(dirname(path), d)
            isfile(d) || bad("the draft file $d does not exist")
        elseif d !== false
            bad("draft must be a file name or false")
        end
    end
    haskey(t, "draft_min") && !(t["draft_min"] isa Integer && t["draft_min"] >= 0) && bad("draft_min must be a non-negative integer")
    haskey(t, "draft_p_min") && !(t["draft_p_min"] isa Real && !(t["draft_p_min"] isa Bool) && 0 <= t["draft_p_min"] <= 1) && bad("draft_p_min must be a number from 0 to 1")
    haskey(t, "draft_p_cum") && !(t["draft_p_cum"] isa Real && !(t["draft_p_cum"] isa Bool) && 0 <= t["draft_p_cum"] <= 1) && bad("draft_p_cum must be a number from 0 to 1")
    haskey(t, "draft_sampling") && !(t["draft_sampling"] in ("greedy", "probabilistic")) && bad("draft_sampling must be \"greedy\" or \"probabilistic\"")
    for k in ("draft_min", "draft_p_min", "draft_p_cum", "draft_sampling")
        haskey(t, k) && get(t, "draft", nothing) === false && bad("$k needs a draft file")
    end
    for k in ("expert_static_mib", "expert_host_mib", "expert_disk_cache_mib")
        haskey(t, k) && !(t[k] isa Integer && t[k] >= 0) && bad("$k must be a non-negative integer")
    end
    if haskey(t, "expert_calibration")
        t["expert_calibration"] isa String || bad("expert_calibration must be a file name")
        t["expert_calibration"] = d = abspath(dirname(path), t["expert_calibration"])
        isfile(d) || bad("the expert calibration file $d does not exist")
    end
    if haskey(t, "draft_vocab")
        t["draft_vocab"] isa String || bad("draft_vocab must be a file name")
        t["draft_vocab"] = d = abspath(dirname(path), t["draft_vocab"])
        isfile(d) || bad("the draft vocabulary file $d does not exist")
    end
    for k in ROPE_OVERRIDE_KEYS
        haskey(t, k) || continue
        try
            rope_option!(Dict{Symbol, Any}(), "--" * replace(k, "_" => "-"), string(t[k]))
        catch e
            e isa ArgumentError || rethrow()
            bad("$k: " * e.msg)
        end
    end
    haskey(t, "rope_scale") && haskey(t, "rope_freq_scale") && bad("rope_scale and rope_freq_scale set the same value; give one")
    haskey(t, "context_shift") && !(t["context_shift"] isa Bool) && bad("context_shift must be true or false")
    haskey(t, "keep") && !(t["keep"] isa Integer && t["keep"] >= -1) && bad("keep must be an integer of at least -1")
    for k in ("ctx_checkpoints", "checkpoint_min_step")
        haskey(t, k) && !(t[k] isa Integer && t[k] >= 0) && bad("$k must be a non-negative integer")
    end
    haskey(t, "cache_ram_mib") && !(t["cache_ram_mib"] isa Integer && t["cache_ram_mib"] >= -1) && bad("cache_ram_mib must be an integer of at least -1")
    haskey(t, "reasoning_budget") && !(t["reasoning_budget"] isa Integer && -1 <= t["reasoning_budget"] <= typemax(Int32)) && bad("reasoning_budget must be an integer of at least -1")
    haskey(t, "reasoning_budget_message") && !(t["reasoning_budget_message"] isa String) && bad("reasoning_budget_message must be a string")
    haskey(t, "loop_kv") && !(t["loop_kv"] in ("per_loop", "last_loop")) && bad("loop_kv must be \"per_loop\" or \"last_loop\"")
    if haskey(t, "override_kv")
        v = t["override_kv"]
        v isa String || v isa AbstractVector && all(x -> x isa String, v) || bad("override_kv must be a string or an array of strings such as \"tokenizer.ggml.pre=str:inkling2\"")
        t["override_kv"] = try
            reduce(vcat, map(AnviLLM.parse_override_kv, v isa String ? [v] : v); init = Pair{String, Any}[])
        catch e
            e isa ArgumentError || rethrow()
            bad("override_kv: " * e.msg)
        end
    end
    for k in ("cache_type_k", "cache_type_v")
        haskey(t, k) || continue
        t[k] isa String || bad("$k must be a string")
        haskey(CACHE_TYPES, t[k]) || bad("unknown $k \"$(t[k])\" (known: $(join(sort!(collect(keys(CACHE_TYPES))), ", ")))")
    end
    if haskey(t, "spec_type")
        t["spec_type"] isa String || bad("spec_type must be a string such as \"ngram-mod,draft-mtp\"")
        try
            AnviLLM.spec_types_from_names(t["spec_type"])
        catch e
            e isa ArgumentError || rethrow()
            bad("spec_type: " * e.msg)
        end
    end
    for k in LOOKUP_INT_KEYS
        haskey(t, k) || continue
        t[k] isa Integer && !(t[k] isa Bool) || bad("$k must be an integer")
        haskey(t, "spec_type") || bad("$k needs spec_type")
    end
    for k in LOOKUP_FILE_KEYS
        haskey(t, k) || continue
        t[k] isa String || bad("$k must be a file name")
        haskey(t, "spec_type") || bad("$k needs spec_type")
        t[k] = abspath(dirname(path), t[k])
        k == "lookup_cache_static" && !isfile(t[k]) && bad("the static lookup cache $(t[k]) does not exist")
    end
    s = get(t, "sampling", Dict{String, Any}())
    s isa AbstractDict || bad("sampling must be a table")
    for (k, v) in s
        k in SAMPLING_KEYS || bad("unknown sampling key $k (known: $(join(SAMPLING_KEYS, ", ")))")
        if k == "samplers"
            v isa AbstractString || v isa AbstractVector && all(x -> x isa AbstractString, v) || bad("sampling.samplers must be a string or an array of strings")
        elseif k == "dry_sequence_breakers"
            v isa AbstractVector && !isempty(v) && all(x -> x isa AbstractString, v) || bad("sampling.dry_sequence_breakers must be a non-empty array of strings")
        else
            v isa Real && !(v isa Bool) || bad("sampling.$k must be a number")
            k in SAMPLING_COUNT_KEYS && !(v isa Integer && 0 <= v <= typemax(Int32)) && bad("sampling.$k must be an integer from 0 to $(typemax(Int32))")
            k == "mirostat" && !(v isa Integer && 0 <= v <= 2) && bad("sampling.mirostat must be 0, 1 or 2")
        end
    end
    msg = penalty_error(get(s, "repeat_penalty", 1), get(s, "frequency_penalty", 0), get(s, "presence_penalty", 0))
    isnothing(msg) || bad("sampling: $msg")
    return t
end

# The shard number and count of a file named `<prefix>-0000K-of-0000N.gguf`, else `nothing`.
split_shard(name) = (m = match(r"-(\d{5})-of-(\d{5})\.gguf$"i, name); isnothing(m) ? nothing : (parse(Int, m[1]), parse(Int, m[2])))

# The file name without `.gguf` and, for a split model, without the shard suffix.
model_stem(path) = replace(first(splitext(basename(path))), r"-\d{5}-of-\d{5}$"i => "")

override_path(model_path) = joinpath(dirname(model_path), model_stem(model_path) * ".anvillm.toml")

"""
    discover_models(dir; chunk = 512, snapshots = 4, cache_type_k = "f16", cache_type_v = "f16",
                    log = devnull) -> Vector{ModelEntry}

The models under `dir` (searched recursively, in name order): every GGUF file
[`gguf_role`](@ref) calls `:main`, with id the file name without `.gguf`. A split model
(`NAME-00001-of-0000N.gguf` ...) is one entry, id `NAME`, read from all its shards
(`AnviLLM.read_split_gguf`); its other shards are skipped. A model's draft
head is its own next-token-prediction block when the file has one, else a matching
draft-only file ([`sidecar_draft`](@ref)), used with [`DEFAULT_DRAFT_MAX`](@ref) proposals;
architectures without a draft recipe, or without a default, decode without one. A file
`NAME.anvillm.toml` beside `NAME.gguf` overrides these and the cache types
`cache_type_k`/`cache_type_v` ([`read_override`](@ref)); a broken one is kept as the entry's
`error`. Skipped files and the choices made are written to `log`.
Throws `ArgumentError` when two models would answer to the same name.
"""
function discover_models(dir::AbstractString; kw...)
    files = GGUFForge.GGUFFile[]
    try
        return discover_models!(files, dir; kw...)
    finally
        # The files were read for their metadata and sizes only; their mappings go now, not when the garbage
        # collector gets to them.
        foreach(unmap!, files)
    end
end

function discover_models!(
        files, dir::AbstractString; chunk::Integer = 512, snapshots::Integer = 4,
        cache_type_k::AbstractString = "f16", cache_type_v::AbstractString = "f16", log::IO = devnull,
        rope::AnviLLM.RopeScaling = AnviLLM.NO_ROPE_SCALING,
        ctx_checkpoints::Integer = DEFAULT_CTX_CHECKPOINTS, checkpoint_min_step::Integer = DEFAULT_CHECKPOINT_MIN_STEP, cache_ram_mib::Integer = DEFAULT_CACHE_RAM_MIB,
        host_budget_mib::Integer = DEFAULT_HOST_BUDGET_MIB,
    )
    read_mapped(p) = (f = AnviLLM.read_split_gguf(p); push!(files, f); f)
    isdir(dir) || throw(ArgumentError("no such directory: $dir"))
    cache_format(cache_type_k), cache_format(cache_type_v) # fail before reading the models
    paths = String[]
    for (root, _, files) in walkdir(dir), name in files
        endswith(lowercase(name), ".gguf") && push!(paths, joinpath(root, name))
    end
    sort!(paths)
    mains, drafts = Pair{String, Any}[], Pair{String, Any}[]
    overrides = Dict{String, Tuple{Dict{String, Any}, Union{Nothing, String}}}()
    for p in paths
        shard = split_shard(basename(p))
        if !isnothing(shard) && first(shard) != 1
            println(log, "skipping $p: shard $(first(shard)) of a split model, listed by its first shard")
            continue
        end
        f = try
            read_mapped(p)
        catch e
            println(log, "skipping $p: ", sprint(showerror, e))
            continue
        end
        # The override file is read here so that its `override_kv` reaches the metadata before anything reads it; a
        # broken one becomes the entry's error.
        overrides[p] = if isfile(override_path(p))
            try
                read_override(override_path(p)), nothing
            catch e
                e isa ArgumentError || rethrow()
                Dict{String, Any}(), e.msg
            end
        else
            Dict{String, Any}(), nothing
        end
        try
            AnviLLM.apply_override_kv!(f.metadata, get(first(overrides[p]), "override_kv", ()))
        catch e
            e isa ArgumentError || rethrow()
            overrides[p] = (Dict{String, Any}(), something(last(overrides[p]), e.msg))
        end
        role, reason = gguf_role(basename(p), f)
        role === :main && push!(mains, p => f)
        role === :draft && push!(drafts, p => f)
        role === :skip && println(log, "skipping $p: ", reason)
    end
    draftable = archs_of(AnviLLM.draft_recipe)
    entries = ModelEntry[]
    for (p, f) in mains
        md = f.metadata
        arch = String(md["general.architecture"])
        id = model_stem(p)
        o, err = overrides[p]
        entry_rp = entry_rope(o, rope)
        trained = try
            something(AnviLLM.rope_trained_ctx(md, entry_rp), 4096)
        catch e
            e isa ArgumentError || rethrow()
            err = something(err, e.msg)
            4096
        end
        own = Symbol(arch) in draftable && has_draft_block(f)
        draft = get(o, "draft", own ? p : Symbol(arch) in draftable ? sidecar_draft(p => f, drafts) : nothing)
        draft === false && (draft = nothing)
        draft_max = isnothing(draft) ? 0 : router_draft_max(o, arch)
        iszero(draft_max) && (draft = nothing)
        # `spec_type` picks the sources of drafts as `--spec-type` does: the head only with `draft-mtp`.
        spec_type = get(o, "spec_type", nothing)
        lookup_options = (; (Symbol(k) => o[k] for k in (LOOKUP_INT_KEYS..., LOOKUP_FILE_KEYS...) if haskey(o, k))...)
        # `draft_max = 0` turns speculation off: the keys that configure it are logged and dropped.
        speculation_off = iszero(get(o, "draft_max", 1))
        if speculation_off
            ignored = [k for k in ("spec_type", LOOKUP_INT_KEYS..., LOOKUP_FILE_KEYS..., "draft_min", "draft_p_min", "draft_p_cum", "draft_sampling") if haskey(o, k)]
            isempty(ignored) || println(log, "model ", id, ": draft_max = 0 turns speculation off; ignoring ", join(ignored, ", "), " in ", override_path(p))
            spec_type, lookup_options = nothing, (;)
        end
        lookup_max = 0
        # `draft-loop` drafts without a draft file: `draft_max` (default 2) is its drafts per step.
        loop_draft = !isnothing(spec_type) && AnviLLM.spec_loop_draft(spec_type)
        loop_draft && arch != "dory2" && (err = something(err, "spec_type draft-loop applies to dory2 models; the architecture of $p is $arch"))
        if !isnothing(spec_type)
            types, mtp, dflash = AnviLLM.spec_types_from_names(spec_type)
            kind = draft_kind(draft; override_kv = same_file_overrides(draft, p, get(o, "override_kv", ())))
            if (mtp || !isnothing(dflash)) && isnothing(draft)
                err = something(err, "spec_type names $(mtp ? "draft-mtp" : "a DFlash drafter"), but $p has no draft $(mtp ? "head" : "file") (set draft in the override file)")
            elseif !(kind === :dflash ? !isnothing(dflash) : mtp)
                draft = nothing
                draft_max = loop_draft ? Int(get(o, "draft_max", 2)) : 0
            else
                try
                    spec_lookup(spec_type, draft, (;); override_kv = same_file_overrides(draft, p, get(o, "override_kv", ())))
                catch e
                    e isa ArgumentError || rethrow()
                    err = something(err, e.msg)
                end
            end
            if !isempty(types) && isnothing(err)
                try
                    options = (; (k => v for (k, v) in pairs(lookup_options) if !startswith(String(k), "lookup_cache"))...)
                    lookup_max = AnviLLM.lookup_limit(AnviLLM.Lookup(types; options...))
                catch e
                    e isa ArgumentError || rethrow()
                    err = e.msg
                end
            end
        end
        draft_max = clamp_draft_max(draft, draft_max, haskey(o, "draft_max") ? "draft_max in the override file of model $id" : "the default draft_max of model $id"; override_kv = same_file_overrides(draft, p, get(o, "override_kv", ())))
        draft_options = (; (Symbol(k) => (k == "draft_sampling" ? Symbol(o[k]) : o[k]) for k in ("draft_min", "draft_p_min", "draft_p_cum", "draft_sampling") if haskey(o, k) && !speculation_off)...)
        draft_kind(draft; override_kv = same_file_overrides(draft, p, get(o, "override_kv", ()))) === :dflash || isempty(draft_options) ||
            (err = something(err, "draft_min, draft_p_min, draft_p_cum and draft_sampling apply to a DFlash drafter; $id has $(isnothing(draft) ? "none" : "a draft head")"))
        cache_k = cache_format(get(o, "cache_type_k", cache_type_k))
        cache_v = cache_format(get(o, "cache_type_v", cache_type_v))
        expert_cache_mib = get(o, "expert_cache_mib", nothing)
        expert_static_mib, expert_host_mib = Int(get(o, "expert_static_mib", 0)), Int(get(o, "expert_host_mib", 0))
        expert_disk_cache_mib = Int(get(o, "expert_disk_cache_mib", AnviLLM.DEFAULT_DISK_CACHE_MIB))
        expert_calibration = get(o, "expert_calibration", nothing)
        entry_cache_ram = Int(get(o, "cache_ram_mib", cache_ram_mib))
        loops, loops_max, loop_kv = try
            loop_settings(md, get(o, "loops", nothing), get(o, "loops_max", nothing), haskey(o, "loop_kv") ? Symbol(o["loop_kv"]) : nothing)
        catch e
            e isa ArgumentError || rethrow()
            err = something(err, e.msg)
            nothing, nothing, nothing
        end
        # A last_loop dory2 model keeps no checkpoints or prompt cache, so its cache_ram_mib takes no host memory.
        isnothing(err) && (err = host_budget_error(expert_host_mib, loop_kv === :last_loop ? 0 : entry_cache_ram, host_budget_mib, disk_cache_mib(f, expert_static_mib, expert_host_mib, expert_host_mib > 0 || !isnothing(expert_calibration), expert_disk_cache_mib)))
        loop_kv === :last_loop && (lookup_max > 0 || !isnothing(draft) || loop_draft) && (err = something(err, "speculative decoding needs --loop-kv per_loop for dory2"))
        loop_draft && !isnothing(loops_max) && loops_max < 2 && (err = something(err, loop_draft_loops(loops_max)))
        expert_options = !isnothing(expert_cache_mib) || expert_static_mib > 0 || expert_host_mib > 0 || !isnothing(expert_calibration)
        if expert_options && isnothing(err) && iszero(expert_bytes(f))
            err = "the expert options need a model with expert tensors; $p has none"
        end
        isnothing(err) && (err = foreign_head_error(f, p, draft, expert_cache_mib))
        # A head of its own file that the layout cannot bound lists the model with the reason; the layout leaves the head out.
        head_err = draft == p ? head_chunk_error(md, chunk) : nothing
        isnothing(err) && (err = head_err)
        layout = try
            vocab = isnothing(draft) || !haskey(o, "draft_vocab") ? nothing : AnviLLM.read_draft_vocab(o["draft_vocab"])
            memory_layout(f; chunk, snapshots, draft = isnothing(draft) || draft == p ? nothing : read_mapped(draft), draft_max = max(draft_max, lookup_max), head = !isnothing(draft) && isnothing(head_err), cache_k, cache_v, expert_cache_mib, expert_static_mib, loops_max, loop_kv, draft_vocab = vocab)
        catch e
            e isa ArgumentError || rethrow()
            println(log, "skipping $p: ", e.msg)
            continue
        end
        context_shift = get(o, "context_shift", false)
        if context_shift && isnothing(err)
            err = isnothing(draft) && iszero(lookup_max) ? shift_unsupported(md, get(o, "ctx", nothing), chunk) : "context shift cannot be used with speculative decoding"
            # Without a `ctx` the context is fitted to the device, far above any sliding window.
            isnothing(err) && !haskey(o, "ctx") && !isnothing(shift_unsupported(md, typemax(Int), chunk)) &&
                (err = "context_shift needs a ctx in the override file: $arch's sliding-window layers keep all positions only at a small context")
        end
        alias = get(o, "alias", id)
        # The model's reasoning budget; a request's own fields override it.
        sampling = Dict{String, Any}(get(o, "sampling", Dict()))
        haskey(o, "reasoning_budget") && (sampling[SERVER_BUDGET_KEY] = Int(o["reasoning_budget"]))
        haskey(o, "reasoning_budget_message") && (sampling[SERVER_BUDGET_MESSAGE_KEY] = o["reasoning_budget_message"])
        push!(
            entries, ModelEntry(
                alias, alias == id ? String[] : [id], p, arch, draft, draft_max, get(o, "ctx", nothing),
                trained, layout, sampling, err,
                cache_k, cache_v, isnothing(draft) ? nothing : get(o, "draft_vocab", nothing), context_shift, Int(get(o, "keep", 0)), expert_cache_mib, entry_rp, spec_type, lookup_options,
                Int(get(o, "ctx_checkpoints", ctx_checkpoints)), Int(get(o, "checkpoint_min_step", checkpoint_min_step)), entry_cache_ram,
                expert_static_mib, expert_host_mib, expert_calibration, draft_options, loops, loops_max, loop_kv, expert_disk_cache_mib, get(o, "override_kv", Pair{String, Any}[]),
            )
        )
        println(log, "model ", alias, ": ", p, isnothing(draft) ? ", no draft head" : ", draft head $(draft == p ? "in the same file" : draft), $draft_max proposals")
        isnothing(err) || println(log, "  its override file is not usable: ", err)
    end
    seen = Dict{String, String}()
    for e in entries, name in [e.id; e.aliases]
        haskey(seen, name) && throw(ArgumentError("two models answer to \"$name\": $(seen[name]) and $(e.path); give one an alias in its override file"))
        seen[name] = e.path
    end
    return entries
end

# --- the router -----------------------------------------------------------------------------

"""
    Router(entries, load; free = nothing, margin = MARGIN, log = stderr)

Serves the models `entries` ([`discover_models`](@ref)) one at a time: `load(entry)` returns
the engine for one (an [`Engine`](@ref) for real models), `close(engine)` frees it. A request
for a model that is not the loaded one waits for the running request, closes the loaded
model and loads the requested one. `free()` returns the free device memory, used for the
contexts `/v1/models` reports for models not loaded (`nothing`: none reported). Status changes
go to the `/models/sse` listeners and, with load and unload times, to `log`.
"""
mutable struct Router
    const entries::Vector{ModelEntry}
    const load::Any
    const free::Any
    const margin::Int
    const log::IO
    # Held while a model loads or unloads and while a request runs.
    const lock::ReentrantLock
    # Guards the fields below, which listings read without waiting for `lock`.
    const status_lock::ReentrantLock
    current::Any
    current_id::Union{Nothing, String}
    loading::Union{Nothing, String}
    failed::Dict{String, String}
    listeners::Vector{Channel{Any}}
    # Free device memory with no model loaded, when last measured.
    baseline::Union{Nothing, Int}
end

function Router(entries, load; free = nothing, margin::Integer = MARGIN, log::IO = stderr)
    r = Router(entries, load, free, margin, log, ReentrantLock(), ReentrantLock(), nothing, nothing, nothing, Dict{String, String}(), Channel{Any}[], nothing)
    isnothing(free) || (r.baseline = free())
    return r
end

log_line(r::Router, parts...) = (println(r.log, parts...); flush(r.log))

"""
    find_model(r, name) -> ModelEntry

The entry `name` selects, by id or alias. Throws an `ApiError` (400) for a missing or unknown name.
"""
function find_model(r::Router, name)
    (name isa AbstractString && !isempty(name)) || throw(bad_request("model name is missing from the request"))
    e = lookup_model(r, name)
    isnothing(e) && throw(bad_request("model '$name' not found"))
    return e
end

lookup_model(r::Router, name) = (i = findfirst(e -> e.id == name || name in e.aliases, r.entries); isnothing(i) ? nothing : r.entries[i])

function notify!(r::Router, id, event, data)
    msg = obj("model" => id, "event" => event, "data" => data)
    lock(r.status_lock) do
        foreach(ch -> isopen(ch) && put!(ch, msg), r.listeners) # closed: the server is stopping
    end
    return nothing
end

"Closes the loaded model, if any. Needs `r.lock`."
function unload!(r::Router)
    isnothing(r.current) && return nothing
    id = r.current_id
    t = @elapsed close(r.current)
    lock(r.status_lock) do
        r.current, r.current_id = nothing, nothing
    end
    isnothing(r.free) || (r.baseline = r.free())
    log_line(r, "unloaded ", id, " in ", round(t; digits = 1), " s", isnothing(r.baseline) ? "" : ", $(gib(r.baseline)) GiB of device memory free")
    notify!(r, id, "status_change", obj("status" => "unloaded", "exit_code" => 0))
    return nothing
end

"""
    ensure_loaded!(r, entry) -> engine

The engine of `entry`, loading it (and closing the loaded model first) unless it is the
loaded one. Needs `r.lock`. A load that fails is reported in `/v1/models` and rethrown.
"""
function ensure_loaded!(r::Router, e::ModelEntry)
    r.current_id == e.id && return r.current
    unload!(r)
    progress!(false)
    lock(r.status_lock) do
        r.loading = e.id
        delete!(r.failed, e.id)
    end
    notify!(r, e.id, "status_change", obj("status" => "loading"))
    log_line(r, "loading ", e.id, " from ", e.path)
    engine = try
        isnothing(e.error) || throw(ArgumentError(e.error))
        t = @elapsed engine = r.load(e)
        log_line(r, "loaded ", e.id, " in ", round(t; digits = 1), " s: context ", model_info(engine).nctx, isnothing(r.free) ? "" : ", $(gib(r.free())) GiB of device memory free")
        engine
    catch err
        msg = err isa ArgumentError ? err.msg : sprint(showerror, err)
        lock(r.status_lock) do
            r.loading = nothing
            r.failed[e.id] = msg
        end
        log_line(r, "loading ", e.id, " failed: ", msg)
        isnothing(r.free) || (r.baseline = r.free())
        notify!(r, e.id, "status_change", obj("status" => "unloaded", "exit_code" => 1))
        rethrow()
    end
    lock(r.status_lock) do
        r.current, r.current_id, r.loading = engine, e.id, nothing
    end
    notify!(r, e.id, "status_change", obj("status" => "loaded"))
    return engine
end

Base.close(r::Router) = lock(() -> unload!(r), r.lock)

# Ends the `/models/sse` streams, which otherwise stay open and keep the listener from closing.
function end_streams!(r::Router)
    lock(r.status_lock) do
        foreach(close, r.listeners)
    end
    return nothing
end

"""
    with_model(f, r, name; autoload = true)

`f(engine)` for the model `name` selects, loading it first unless `autoload` is false (then
an `ApiError` if it is not loaded). Runs while no other request does.
"""
function with_model(f, r::Router, name; autoload::Bool = true)
    e = find_model(r, name)
    return lock(r.lock) do
        autoload || r.current_id == e.id || throw(bad_request("model is not loaded"))
        f(ensure_loaded!(r, e))
    end
end

# The context `/v1/models` reports: the loaded engine's, else the one `load_engine` would
# choose with the device memory free when nothing was loaded.
function planned_ctx(r::Router, e::ModelEntry)
    r.current_id == e.id && return model_info(r.current).nctx
    isnothing(e.ctx) || return e.ctx
    isnothing(r.baseline) && return nothing
    try
        return fit_context(r.baseline, e.layout; margin = r.margin, trained = e.trained)
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
end

"""
    router_models_json(r) -> JSON.Object

The body of `GET /v1/models` in router mode, as llama-server's router lists its models: each
with its `status` (`value` `loaded`, `loading` or `unloaded`, the settings it runs with as
`args`, and `failed` with an `exit_code` and the `error` after a failed load), and `meta`
with the context (`n_ctx`) and the trained context (`n_ctx_train`). `source` is `preset`, the
llama-server source whose unloaded models clients may request directly (they load on first use).
"""
function router_models_json(r::Router)
    t = round(Int, time())
    data = lock(r.status_lock) do
        map(r.entries) do e
            value = e.id == r.loading ? "loading" : e.id == r.current_id ? "loaded" : "unloaded"
            ctx = planned_ctx(r, e)
            args = Any[]
            isnothing(ctx) || append!(args, ["--ctx", string(ctx)])
            isnothing(e.draft) || append!(args, ["--draft", e.draft, "--draft-max", string(e.draft_max)])
            for (key, flag) in ((:draft_min, "--spec-draft-n-min"), (:draft_p_min, "--spec-draft-p-min"), (:draft_p_cum, "--spec-draft-p-cum"), (:draft_sampling, "--spec-draft-sampling"))
                haskey(e.draft_options, key) && append!(args, [flag, string(e.draft_options[key])])
            end
            isnothing(e.spec_type) || append!(args, ["--spec-type", e.spec_type])
            isnothing(e.expert_cache_mib) || append!(args, ["--expert-cache-mib", string(e.expert_cache_mib)])
            e.expert_static_mib > 0 && append!(args, ["--expert-static-mib", string(e.expert_static_mib)])
            e.expert_host_mib > 0 && append!(args, ["--expert-host-mib", string(e.expert_host_mib)])
            isnothing(e.loops) || append!(args, ["--loops", string(e.loops), "--loops-max", string(e.loops_max), "--loop-kv", string(e.loop_kv)])
            isnothing(e.expert_calibration) || append!(args, ["--expert-calibration", e.expert_calibration])
            e.expert_disk_cache_mib == AnviLLM.DEFAULT_DISK_CACHE_MIB || append!(args, ["--expert-disk-cache-mib", string(e.expert_disk_cache_mib)])
            status = obj("value" => value, "args" => args)
            if haskey(r.failed, e.id)
                status["failed"] = true
                status["exit_code"] = 1
                status["error"] = r.failed[e.id]
            end
            obj(
                "id" => e.id, "aliases" => e.aliases, "tags" => Any[], "object" => "model", "owned_by" => "anvillm", "created" => t,
                "status" => status, "path" => e.path,
                "architecture" => obj("input_modalities" => Any["text"], "output_modalities" => Any["text"]),
                "source" => "preset", "can_remove" => false,
                "meta" => obj("n_ctx" => something(ctx, 0), "n_ctx_train" => e.trained),
            )
        end
    end
    return obj("data" => data, "object" => "list")
end

"The body of `GET /props` without `model` in router mode, as llama-server's router sends it."
function router_props_json(r::Router)
    return obj(
        "role" => "router", "max_instances" => 1, "models_autoload" => true,
        "model_alias" => "anvillm", "model_path" => "none",
        "default_generation_settings" => obj("params" => obj(), "n_ctx" => 0),
        "ui_settings" => obj(), "build_info" => build_info(), "cors_proxy_enabled" => false,
    )
end

"""
    device_free() -> Int

The free device memory, in bytes, once freed arrays are collected and the memory pool has
given back what it keeps for reuse (a released state stays in the pool until then).
"""
function device_free()
    GC.gc(true)
    backend = AnviLLM.KernelAbstractions.get_backend(device()(UInt8[]))
    AnviLLM.reclaim_device_memory!(backend)
    AnviLLM.settle_frees!(backend)
    return Int(AnviLLM.free_device_memory(backend))
end

"""
    load_engine(entry; chunk = 512, margin = MARGIN, free = device_free) -> Engine

Loads `entry` with the largest context that fits ([`fit_context`](@ref)): estimated from the
free device memory before loading (the context the weights are loaded and compiled for), then
computed from the free memory once the weights and the draft head are on the device. A
context set by the override file is checked against the same memory instead. `free` returns the free device memory in bytes.
"""
function load_engine(e::ModelEntry; chunk::Integer = 512, margin::Integer = MARGIN, free = device_free)
    if isnothing(e.ctx)
        ctx = fit_context(free(), e.layout; margin, trained = e.trained)
        fit = () -> fit_context(free(), e.layout; margin, trained = e.trained, loaded = true)
    else
        ctx = e.ctx
        fit = () -> check_state_fits(e.layout, ctx, free(); margin)
    end
    lookup = nothing
    if !isnothing(e.spec_type)
        types, _, _ = AnviLLM.spec_types_from_names(e.spec_type)
        isempty(types) || (lookup = AnviLLM.Lookup(types; e.lookup_options...))
    end
    return warm!(
        Engine(
            e.path; ctx, chunk, alias = e.id, lookup, draft = e.draft, draft_max = max(e.draft_max, 1), loop_draft = !isnothing(e.spec_type) && AnviLLM.spec_loop_draft(e.spec_type), e.draft_vocab, defaults = e.sampling, fit_ctx = fit,
            e.cache_k, e.cache_v, e.context_shift, e.keep, e.expert_cache_mib, e.expert_static_mib, e.expert_host_mib, e.expert_calibration, e.expert_disk_cache_mib, e.rope,
            e.ctx_checkpoints, e.checkpoint_min_step, e.cache_ram_mib, e.loops, e.loops_max, e.loop_kv, e.override_kv, e.draft_options...,
        )
    )
end

"""
    serve_models(dir; chunk = 512, cache_type_k = "f16", cache_type_v = "f16", rope = RopeScaling(), host, port, api_key,
                 api_key_file, ssl_cert, ssl_key, ui) -> ModelServer

Serve the models under `dir` ([`discover_models`](@ref)) through a [`Router`](@ref), each
loaded with [`load_engine`](@ref) when a request names it. The cache types apply to every
model whose override file does not set its own. `rope` (an `AnviLLM.RopeScaling`) applies likewise, option by option, as do `ctx_checkpoints`, `checkpoint_min_step` and `cache_ram_mib`; `reasoning_budget` and `reasoning_budget_message` (see [`serve`](@ref)) do too. With `constraint`, every model's replies to requests
that name no constraint are constrained by it, and with `chat_template_kwargs`, every model's chat template gets those variables, and without `prefill_assistant`, no model continues a trailing assistant message. The other options are [`serve`](@ref)'s.
"""
function serve_models(
        dir::AbstractString; chunk::Integer = 512, cache_type_k = "f16", cache_type_v = "f16",
        api_key = nothing, api_key_file = nothing, ssl_cert = nothing, ssl_key = nothing, ui = nothing,
        constraint::Union{Nothing, Constraint} = nothing, chat_template_kwargs::Union{Nothing, AbstractDict} = nothing, prefill_assistant::Bool = true,
        rope::AnviLLM.RopeScaling = AnviLLM.NO_ROPE_SCALING,
        ctx_checkpoints::Integer = DEFAULT_CTX_CHECKPOINTS, checkpoint_min_step::Integer = DEFAULT_CHECKPOINT_MIN_STEP, cache_ram_mib::Integer = DEFAULT_CACHE_RAM_MIB,
        host_budget_mib::Integer = DEFAULT_HOST_BUDGET_MIB,
        reasoning_budget::Integer = -1, reasoning_budget_message::AbstractString = "", kw...,
    )
    serve_credentials(api_key, api_key_file, ssl_cert, ssl_key) # fail before reading the models
    ui_root(ui)
    entries = discover_models(dir; chunk, cache_type_k, cache_type_v, rope, ctx_checkpoints, checkpoint_min_step, cache_ram_mib, host_budget_mib, log = stderr)
    isempty(entries) && throw(ArgumentError("no models to serve in $dir"))
    function load(e)
        engine = load_engine(e; chunk)
        engine.constraint = constraint
        isnothing(chat_template_kwargs) || (engine.defaults["chat_template_kwargs"] = chat_template_kwargs)
        prefill_assistant || (engine.defaults["prefill_assistant"] = false)
        reasoning_budget_defaults!(engine.defaults, reasoning_budget, reasoning_budget_message)
        return engine
    end
    r = Router(entries, load; free = device_free)
    return serve(r; api_key, api_key_file, ssl_cert, ssl_key, ui, kw...)
end

# --- router endpoints -----------------------------------------------------------------------

models_body(r::Router, target) = router_models_json(r)

function props_body(w::Worker{Router}, resp, target, ui)
    r = w.backend
    name = query_param(target, "model")
    isnothing(name) && return router_props_json(r)
    return run_job!(_ -> with_model(e -> props_json(model_info(e), ui), r, name; autoload = autoload_param(target)), w, resp, "GET /props, model $name")
end

with_engine(f, r::Router, body, target) = with_model(f, r, get(body, "model", nothing); autoload = autoload_param(target))

# The loaded model's token routes answer in the handler, even while a generation holds the
# router; only a request for a model that is not loaded queues on the worker, which loads it.
function token_job(f, w::Worker{Router}, r, body, target, what)
    router = w.backend
    e = find_model(router, get(body, "model", nothing))
    loaded = lock(() -> router.current_id == e.id ? router.current : nothing, router.status_lock)
    isnothing(loaded) || return f(loaded, body)
    return run_job!(_ -> with_engine(e -> f(e, body), router, body, target), w, r, what)
end

# A query parameter of the request target, or `nothing`.
function query_param(target, key)
    q = HTTP.URIs.queryparams(HTTP.URIs.URI(target))
    return get(q, key, nothing)
end

# As llama-server's `autoload` parameter: requests load their model unless it is false or 0.
autoload_param(target) = something(query_param(target, "autoload"), "true") in ("true", "1")

# The SSE stream of `/models/sse`: one `data:` line per status change until the client leaves.
function models_sse!(r::Router, resp::Responder)
    ch = Channel{Any}(Inf)
    lock(() -> push!(r.listeners, ch), r.status_lock)
    try
        start_sse!(resp)
        for msg in ch
            sse!(resp, sse(msg))
        end
    finally
        lock(() -> filter!(c -> c !== ch, r.listeners), r.status_lock)
    end
    return nothing
end

# Queues `f` on the worker, logging an error it throws (the request has been answered).
function in_background(f, w::Worker{Router}, what)
    submit!(w, what) do _
        try
            f()
        catch err
            log_line(w.backend, what, " failed: ", sprint(showerror, err))
        end
    end
    return nothing
end

"""
    handle_router!(worker, method, path, target, http, resp) -> Bool

Answers the routes only router mode has; false for any other route. `POST /models/load` and
`POST /models/unload` reply at once and do their work on the worker after the running
request, as in llama-server; `/models/sse` reports the status changes.
"""
function handle_router!(w::Worker{Router}, method, path, target, http, resp)
    r = w.backend
    if method == "POST" && path == "/models/load"
        # As llama-server: an unknown model is a 404 here, a 400 for /models/unload.
        e = lookup_model(r, get(request_body(http), "model", nothing))
        isnothing(e) && throw(ApiError(404, "not_found_error", "model is not found"))
        lock(r.status_lock) do
            e.id in (r.current_id, r.loading) && throw(bad_request("model is already running"))
        end
        in_background(() -> lock(() -> ensure_loaded!(r, e), r.lock), w, "loading $(e.id)")
    elseif method == "POST" && path == "/models/unload"
        e = lookup_model(r, get(request_body(http), "model", nothing))
        isnothing(e) && throw(bad_request("model is not found"))
        lock(r.status_lock) do
            e.id in (r.current_id, r.loading) || throw(bad_request("model is not running"))
        end
        in_background(w, "unloading $(e.id)") do
            lock(r.lock) do
                r.current_id == e.id && unload!(r)
            end
        end
    elseif method == "GET" && path == "/models/sse"
        read(http)
        models_sse!(r, resp)
        return true
    else
        return false
    end
    send_json!(resp, 200, obj("success" => true))
    return true
end
