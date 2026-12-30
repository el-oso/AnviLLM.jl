# The generation engine: one model, one sequence state, one request at a time.

# A snapshot of the state after the first `pos` tokens of `Engine.held`; `stamp` is when it
# was last made or used. With a draft head, `pending` is the target's normalized output at
# position `pos - 1`, which the head needs to continue from there (its cache is rolled back
# by position and needs no copy). With a DFlash drafter, `snap` holds the drafter's rings too.
mutable struct SavedState
    snap::Snapshot
    pos::Int
    stamp::Int
    pending::Vector{Float32}
end

# The draft head's state and the speculator that runs the engine's state with it. Between
# requests the head has seen exactly the tokens the state holds, and `speculator.pending` is
# the target's normalized output at the last of them. A DFlash drafter's state holds the
# target's layer inputs of at least the tokens the state holds (`state.valid[] >= length(held)`).
struct Drafting
    state::Union{Nothing, AnviLLM.DraftState, AnviLLM.DFlashState}   # `nothing` when the speculator drafts from a lookup alone
    speculator::AnviLLM.Speculator
    nmax::Int
end

const GGUF_SAMPLING = (
    "general.sampling.temp" => "temperature", "general.sampling.top_k" => "top_k",
    "general.sampling.top_p" => "top_p", "general.sampling.min_p" => "min_p",
    "general.sampling.penalty_repeat" => "repeat_penalty", "general.sampling.penalty_last_n" => "repeat_last_n",
    "general.sampling.xtc_probability" => "xtc_probability", "general.sampling.xtc_threshold" => "xtc_threshold",
    "general.sampling.mirostat" => "mirostat", "general.sampling.mirostat_tau" => "mirostat_tau",
    "general.sampling.mirostat_eta" => "mirostat_eta",
)

"""
    gguf_sampling(metadata) -> Dict{String, Any}

The sampling settings a GGUF file's `metadata` recommends (its `general.sampling.*` keys),
as request fields. llama.cpp uses them in place of its built-in defaults. A negative
`penalty_last_n` is `0`, as llama.cpp's penalty sampler takes it, and `sequence`, the
sampler names separated by `;`, is the `samplers` field.
"""
function gguf_sampling(md)
    s = Dict{String, Any}(field => md[key] for (key, field) in GGUF_SAMPLING if haskey(md, key))
    haskey(s, "repeat_last_n") && (s["repeat_last_n"] = max(s["repeat_last_n"], 0))
    haskey(md, "general.sampling.sequence") && (s["samplers"] = String.(split(String(md["general.sampling.sequence"]), ';')))
    return s
end

# Sampling settings per architecture for replies without thinking.
const NON_THINKING_SAMPLING = Dict{String, Dict{String, Any}}(
    "qwen4exp" => Dict{String, Any}("temperature" => 0.7, "top_p" => 0.8, "top_k" => 20, "presence_penalty" => 1.5),
)

# The architecture's settings for replies without thinking, except those the operator's `defaults` set.
non_thinking_sampling(md, defaults) = filter(kv -> !haskey(defaults, first(kv)), get(NON_THINKING_SAMPLING, String(md["general.architecture"]), Dict{String, Any}()))

"""
    gguf_suppress_tokens(metadata) -> Vector{Int32}

The token ids in the `tokenizer.ggml.suppress_tokens` array of `metadata`, which are never
sampled; ids outside the vocabulary are dropped, as llama.cpp drops them.
"""
function gguf_suppress_tokens(md)
    haskey(md, "tokenizer.ggml.suppress_tokens") || return Int32[]
    V = length(md["tokenizer.ggml.tokens"])
    return Int32[t for t in md["tokenizer.ggml.suppress_tokens"] if 0 <= t < V]
end

"""
    BreakerCache()

DRY's sequence breakers as token sequences (`AnviLLM.dry_breakers`) for the latest breaker texts asked for.
Finding them scans the whole vocabulary, so the engine keeps the latest set, which is the model's default
when requests do not name breakers; a different set is found per request, outside the lock, as llama.cpp does.
"""
mutable struct BreakerCache
    lock::ReentrantLock
    texts::Vector{String}
    found::Vector{Pair{Int32, Vector{Int32}}}
end
BreakerCache() = BreakerCache(ReentrantLock(), String[], Pair{Int32, Vector{Int32}}[])

function (c::BreakerCache)(tokenizer, texts)
    hit = lock(() -> c.texts == texts ? c.found : nothing, c.lock)
    isnothing(hit) || return hit
    found = AnviLLM.dry_breakers(tokenizer, texts)
    lock(c.lock) do
        c.texts = copy(texts)
        c.found = found
    end
    return found
end

"""
    check_cache_format(fmt) -> fmt

`fmt` if key or value caches can be stored in it: any of llama.cpp's cache types but
`bf16`. Throws `ArgumentError` otherwise.
"""
check_cache_format(fmt::AnviLLM.KVFormat) =
    fmt isa Union{AnviLLM.F16Format, AnviLLM.F32Format, AnviLLM.KVBlockFormat} ? fmt :
    throw(ArgumentError("cache type $(cache_name(fmt)) is not supported (supported: $(join(sort!([k for (k, v) in CACHE_TYPES if v !== AnviLLM.BF16Format()]), ", ")))"))

cache_name(fmt) = only(k for (k, v) in CACHE_TYPES if v === fmt)

"""
    shift_unsupported(md, ctx, chunk) -> Union{Nothing, String}

Why a model with GGUF metadata `md` cannot use context shift, or `nothing` when it can, as
llama.cpp decides: llama-server turns the shift off for a model whose KV cache cannot shift.
qwen35 and qwen35moe use multi-section RoPE (several position components per token), which
llama.cpp's cache cannot shift; their recurrent layers' state summarizes the discarded tokens, which
this server cannot remove either; dory2's delta product layers have such a state too. A sliding-window layer shifts only
when its cache holds every position of the context, which here is a ring of `window + chunk - 1`
positions at most; llama.cpp requires its window cache to be as large as the full one, whose sizes
it pads to multiples of 256 and bounds by `n_swa + n_ubatch`, so it accepts somewhat larger contexts. `ctx` is `nothing` when the context is not yet known: only the architecture is
checked.
"""
function shift_unsupported(md, ctx, chunk)
    arch = String(md["general.architecture"])
    arch in ("qwen35", "qwen35moe") &&
        return "context shift is not supported for $arch: it uses multi-section RoPE, which llama.cpp's KV cache cannot shift (llama-server turns context shift off for it), and its recurrent layers' state summarizes the discarded tokens"
    arch == "dory2" && return "context shift is not supported for dory2: its recurrent (delta product) layers' state summarizes the discarded tokens"
    isnothing(ctx) && return nothing
    attention, recurrent = layer_shapes(md)
    isempty(recurrent) || return "context shift is not supported for $arch: it has recurrent layers"
    for a in attention
        a.window > 0 && a.window + chunk - 1 < ctx &&
            return "context shift is not supported at a context of $ctx for $arch: its sliding-window layers keep a ring of $(a.window + chunk - 1) positions, and a shift needs every layer to keep all positions (a context of at most $(a.window + chunk - 1) does)"
    end
    return nothing
end

# A DFlash block's `p_min` and `p_cum` when neither is given. Measured only on Muse Glimmer 1.5 with its drafter, greedy,
# six prompts, at 3 / 7 / 15 drafts: 71.38 / 84.44 / 91.59 tok/s (bench/dflash/stop_rule_sim.jl, accept.jl).
const DFLASH_P_MIN = 0.0
const DFLASH_P_CUM = 0.2

"""
    Engine(path; ctx = 32768, chunk = 512, alias = nothing, snapshots = 4, draft = nothing, draft_max = nothing, draft_min = 0, draft_p_min = nothing, draft_p_cum = nothing, draft_sampling = :greedy, lookup = nothing,
           draft_vocab = nothing, defaults = Dict(), constraint = nothing, fit_ctx = nothing, cache_k = F16Format(), cache_v = F16Format(),
           context_shift = false, keep = 0, expert_cache_mib = nothing, expert_static_mib = 0, expert_host_mib = 0,
           expert_calibration = nothing, expert_disk_cache_mib = AnviLLM.DEFAULT_DISK_CACHE_MIB, rope = RopeScaling(), ctx_checkpoints = 32, checkpoint_min_step = 8192, cache_ram_mib = 8192,
           loops = nothing, loops_max = nothing, loop_kv = nothing, override_kv = ())

Load the GGUF file at `path` onto the GPU with a context of `ctx` tokens and prompts run
`chunk` tokens at a time. With `draft`, the path of a GGUF file holding the model's
next-token-prediction block, replies are decoded speculatively: the block proposes up to
`draft_max` tokens after each one (`nothing`: 1 for the own head of a nemochonk model, which decodes slower than without
speculation at 2, else 2) and the model checks them in one pass
(`AnviLLM.Speculator`). Greedy replies are the same tokens as without it; sampled replies
follow the same distribution but not the same random stream. With `lookup`, an `AnviLLM.Lookup`, each step takes the draft the lookup
copies from the token history when it has one (as long as the lookup's types make it, as in llama.cpp), and the block's proposals
otherwise; without `draft` the lookup is the only source. A `draft` file of architecture `dflash` holds a DFlash drafter
(`AnviLLM.load_dflash`): it drafts a block of `draft_max` tokens from the layer inputs the model captures as it runs, and
the snapshots, checkpoints and cached prompts below hold its state with the model's. `draft_min`, `draft_p_min`, `draft_p_cum` and `draft_sampling`
(`:greedy` or `:probabilistic`) are the block's `n_min`, `p_min`, `p_cum` and `draft_sampling` (see `AnviLLM.Speculator`), `p_min`
`DFLASH_P_MIN` (0) when `draft_p_min` is `nothing`, and `p_cum` `DFLASH_P_CUM` (0.2) when both `draft_p_cum` and `draft_p_min`
are `nothing` (0 when only `draft_p_min` is given, so a block configured by `p_min` alone stops by `p_min` alone); a draft head
has none of them and `ArgumentError` refuses a value other than the default (`nothing` or 0).
With `draft_vocab`, the path of a
token id list (`AnviLLM.read_draft_vocab`), the block scores and proposes only those tokens
(`AnviLLM.load_draft_head`'s `vocab`); the model still checks every proposal. The chat template, tokenizer and reply format come from the
file. [`complete`](@ref) runs requests one at a time. `close(engine)` frees the state and
the weights.

`defaults` holds request fields (sampling settings) that apply when a request leaves them
out; the file's own sampling settings ([`gguf_sampling`](@ref)) fill in those `defaults`
leaves out, as in llama.cpp. With `fit_ctx`, a function of no arguments, the context is `fit_ctx()`, called once the
weights and the draft head are on the device; `ctx` is then the context the weights are
loaded for (`load_model`'s `nctx`). Without it, `ctx` is checked against the free device
memory before the states are allocated ([`check_state_fits`](@ref)), so a context that does
not fit throws instead of over-subscribing the device. A load that fails frees what it had
allocated. The model's and the draft head's caches hold keys in format `cache_k` and values
in `cache_v` ([`check_cache_format`](@ref) says which are supported; others throw before loading).

With `expert_cache_mib`, a mixture-of-experts model's experts stay in host memory (the mapped
file) and the device holds that many MiB of expert slots (`AnviLLM.load_model`; Julia needs at
least 2 threads); replies are the same as with every expert on the device. The file's mapping is
unmapped when the engine is closed or its load fails: a second mapping of a file cannot be
registered for device copies while an earlier one exists, and the garbage collector unmaps a
dropped one only when it happens to run.

With `expert_host_mib` or an `expert_calibration` (the path of a file `AnviLLM.write_calibration` wrote for this model), the experts
are held in tiers (`AnviLLM.load_model`): `expert_static_mib` MiB of device slots hold the experts the calibration ranks highest,
the next `expert_host_mib` MiB live in pinned host memory, and the rest are read from the file, the most recently read
`expert_disk_cache_mib` MiB of them kept in the page cache. The tiers need `expert_cache_mib`,
Linux, and 2 or more Julia threads. When the model's own draft head drafts and its experts are in the tiers, they are ranked
with the model's by the calibration's counts of the head, which must have been recorded with `draft_max` drafts per cycle,
and the head's tensors, its state of `ctx` positions, the speculator's buffers and its trail come out of `expert_static_mib`
(`AnviLLM.mtp_device_bytes`): an `expert_static_mib` above 0 must cover them, and with 0 they are on top of the tiers.
Where the store serves the head's experts (nemochonk), a draft head in a file other than `path` is an `ArgumentError` with
`expert_cache_mib`, before the model loads; so is a `draft` file that does not exist.

With `context_shift`, a reply that fills the context does not end: when the state holds `ctx - 1`
tokens, the engine discards half of those after the first `keep` (`-1`: the whole prompt; a
request's `n_keep` and `n_discard` override) and continues, as llama.cpp's `--context-shift`
and `--keep` do. The kept keys and values were computed with the discarded tokens in context, so a
reply after a shift is not the reply to the shortened conversation (the shift is exact only for
one-layer models; `AnviLLM.shift_context!`). Models whose caches cannot shift, which llama.cpp
also refuses (`shift_unsupported`), throw `ArgumentError` at construction; so does a draft head.
Without `context_shift` a reply ends with `finish_reason` `length` when the state holds `ctx - 1` tokens.

A dory2 model runs its loop `loops` times unless a request names another count (`num_loops`, [`loops_field`](@ref)), from 1 to
`loops_max`, with its recurrent attention's caches kept per loop or once (`loop_kv`, `:per_loop` or `:last_loop`); the defaults
come from the file ([`loop_settings`](@ref)). They are an `ArgumentError` for any other architecture, before the model loads.
One state, built for `loops_max`, serves every count through views (`AnviLLM.loop_state`). A request with another count than
the tokens the state holds runs its prompt from the start, and cached prompts serve only requests of their own count. Under
`last_loop` a request's result depends only on its own tokens and the chunk size: the engine runs every prompt from its start
and reuses no prefix (no held tokens, snapshots, checkpoints or cached prompts), keeps no snapshots, checkpoints or prompt
cache (`snapshots`, `ctx_checkpoints` and `cache_ram_mib` are taken as 0), and refuses lookup drafting. dory2 has no
draft head; `draft` is an `ArgumentError`. With `loop_draft` (`--spec-type draft-loop`; `per_loop` and `loops_max` of at
least 2) a request of more than one loop is decoded speculatively from the model's own tokens at one loop
(`AnviLLM.LoopDraft`), `draft_max` per step, after any lookup draft; a request of one loop drafts from the lookup only.

With `rope`, an `AnviLLM.RopeScaling`, the rotary embedding is scaled as llama.cpp's `--rope-scaling` and `--yarn-*`
options scale it (the model and its draft head). As in llama-server, a `ctx` above the training context
(`AnviLLM.rope_trained_ctx`, which YaRN with a custom scale raises) is capped to it, with a warning.

`override_kv`, `key => value` pairs (`AnviLLM.parse_override_kv`, llama.cpp's `--override-kv`), replaces or adds entries
of the model file's metadata before the engine reads any of it; the tokenizer, the recipe and the layout all see them,
and so does a draft head in the model file. A draft in another file keeps its own metadata. Each override applied is
logged. An override of another kind than the file's value (`AnviLLM.apply_override_kv!`) is an `ArgumentError`, where
llama.cpp warns and keeps the file's value.

The engine remembers the tokens its state holds, and a request whose tokens start with
some of them continues from there instead of running them again. The caches that hold every
position roll back by position; the recurrent states and sliding-window rings do not, so
the engine keeps at most `snapshots` copies of them (`AnviLLM.Snapshot`), taken one token
before the end of each prompt and at the end of each answer. They take `snapshots` times the
device memory of one copy (150 MiB for Qwen3.8-27B, 300 MiB for gemma-4-26B-A4B, 1.2 GiB
for gemma-4-31B). When all are in use the least recently used is overwritten.

A model whose state does not roll back by position also takes context checkpoints while a prompt
runs, as llama-server does (`-ctxcp`, `-cms`): copies of that state in host memory, one at the first chunk
boundary more than `checkpoint_min_step` tokens past the latest checkpoint (the prompt's start for the first), and
at most `ctx_checkpoints` of them (0: none). A full list drops the checkpoints closer than
`checkpoint_min_step` to the one before them (those of the running request excepted), then the oldest. A
request that shares a prefix with the held tokens continues from the latest checkpoint or snapshot
within it, so a client that changes an early part of a long prompt reprocesses the tokens after the
checkpoint before the change, not all of them; a request cancelled during its prompt leaves the
checkpoints it took, from which its retry continues. A checkpoint takes as much host memory as a snapshot, and the checkpoints and the prompt cache share the
`cache_ram_mib` budget (llama-server bounds checkpoints by their count alone; here a model with large snapshots keeps within the host memory):
the engine keeps no more checkpoints than fit in it ([`checkpoint_count`](@ref)) and the cache gets what remains.

The prompt cache (`cache_ram_mib`, llama-server's `--cache-ram`: -1 for no limit, 0 for none) keeps other
prompts in host memory. A request that shares less than a tenth of its tokens or half of the held prompt's
saves the held tokens, state and checkpoints to the cache (the sequence state of the whole prompt, caches
included) and takes a cached prompt that shares more with the request, if there is one, in place of
them; a short request in the middle of a long session no longer discards the session.

A request can constrain its reply with a `grammar`, a `json_schema` or a `response_format` (see
[`request_constraint`](@ref)); `constraint`, a [`Constraint`](@ref), constrains the replies to
requests that name none. With a draft head, the reply of a constrained request is decoded without it,
and the engine forgets the tokens its state holds afterwards. Compiled grammars, the vocabulary
trie and the masks stay with the engine between requests.
"""
mutable struct Engine
    model::Model
    state::ModelState
    tokenizer::GGUFTokenizer
    template::ChatTemplate
    format::ReplyFormat
    nctx::Int
    alias::String
    path::String # the GGUF file the model was loaded from
    cache_types::NTuple{2, String} # the key and value caches' types, llama.cpp's names
    bos::String
    eos::String
    lock::ReentrantLock
    # The tokens whose keys and values the position-indexed caches hold, at positions
    # 0:length(held)-1, and whose recurrent state and rings the state holds when it is
    # not being run. Every saved snapshot is of a prefix of them.
    held::Vector{Int32}
    saved::Vector{SavedState}
    spare::Vector{Snapshot}
    max_snapshots::Int
    tick::Int
    draft::Union{Nothing, Drafting}
    defaults::Dict{String, Any}
    non_thinking::Dict{String, Any} # sampling defaults of requests that turn thinking off, over `defaults`
    context_shift::Bool # discard old tokens when generation fills the context
    keep::Int # the default `n_keep`: tokens a context shift keeps from the start
    constraint::Union{Nothing, Constraint} # applies to requests that name none
    constrained::ConstraintRuntime
    # Files mapped for offloaded experts, unmapped by `close`.
    offloaded::Vector{GGUFForge.GGUFFile}
    suppress::Vector{Int32} # tokens the model never samples (`tokenizer.ggml.suppress_tokens`)
    breakers::BreakerCache # DRY's sequence breakers as tokens, by their texts
    # Context checkpoints: host copies of the non-rollbackable state taken while a prompt runs, at
    # increasing positions of `held`. `max_checkpoints` is zero when every part of the state rolls back
    # by position (`snapshot_bytes` is zero) or checkpoints are off.
    checkpoints::Vector{Checkpoint}
    checkpoint_spare::Vector{Snapshot}
    max_checkpoints::Int
    checkpoint_min_step::Int
    snapshot_bytes::Int # the bytes of one checkpoint
    task::Int # the number of the request being run, which its own checkpoints carry
    prompt_cache::Union{Nothing, PromptCache} # prompts the state does not hold
    resumed::Tuple{Symbol, Int} # how the latest `resume!` found its start: `:state`, `:snapshot`, `:checkpoint` or `:none`, and where
    # By loop count, a dory2 model's `with_loops` models, their states (views of the state of `loops_max` loops, the
    # last) and their drafting; for other models, the one model, state and drafting. `model`, `state` and `draft` are
    # those of `loops`.
    models::Vector{Model}
    states::Vector{ModelState}
    drafts::Vector{Union{Nothing, Drafting}}
    loops::Int # the loop count of the tokens the state holds; 0 for a model without loops
    default_loops::Int # the loop count of a request that names none
end

# A request's loop counts run from 1 to this; 0 for a model without loops.
loop_limit(e::Engine) = iszero(e.loops) ? 0 : length(e.models)

# Whether the model keeps one KV cache per recurrent attention layer for all loops (`last_loop`). Its results then
# depend on how a prompt is split into chunks, so the engine runs every prompt from its start, in chunks of
# `st.pre.chunk`, and reuses no prefix.
is_last_loop(e::Engine) = !iszero(e.loops) && AnviLLM.loop_kv(e.model) === :last_loop

# Makes the state that of `k` loops. What it holds was computed with `e.loops`, so it is forgotten when `k` differs,
# and the spare snapshots, sized for the other count's state, are freed.
function use_loops!(e::Engine, k::Integer)
    k == e.loops && return nothing
    invalidate!(e)
    foreach(release!, e.spare)
    # Freed device memory can make the next uploads arrive zeroed until the frees settle.
    isempty(e.spare) || AnviLLM.settle_frees!(AnviLLM.KernelAbstractions.get_backend(e.state.x))
    empty!(e.spare)
    empty!(e.checkpoint_spare)
    e.loops, e.model, e.state, e.draft = k, e.models[k], e.states[k], e.drafts[k]
    return nothing
end

# The memory object whose finalizer unmaps the file `f` was read from (`Mmap.mmap` attaches it
# to the array's memory, not to the array).
# Unmaps the file of `f` now. Nothing may read `f`'s tensors afterwards.
unmap!(f::GGUFForge.GGUFFile) = unmap_data!(f.data)
unmap_data!(data::AbstractVector{UInt8}) = finalize(parent(data).ref.mem)
unmap_data!(data::AnviLLM.ShardedBytes) = foreach(unmap_data!, data.shards)

# Why the model of GGUF file `f` at `path` cannot draft with the head in the existing file `draft` when its experts are
# offloaded (`expert_cache_mib`), or `nothing`: where the store serves a head's experts (nemochonk), it reserves its head
# layer for the head of the model's own file only.
function foreign_head_error(f, path, draft, expert_cache_mib)
    (isnothing(draft) || isnothing(expert_cache_mib) || samefile(draft, path) || !AnviLLM.mtp_in_store(f) || draft_kind(draft) !== :mtp) && return nothing
    return "a $(f.metadata["general.architecture"]) model with offloaded experts (--expert-cache-mib) drafts only with the head in its own file (--draft the model file itself); the draft head $draft is another file"
end

# Whether the model's offload reserves a layer for a head whose experts the store serves: the head comes from the model's own file.
engine_expert_mtp(f, path, draft, expert_cache_mib) = !isnothing(expert_cache_mib) && !isnothing(draft) && samefile(draft, path) && AnviLLM.mtp_in_store(f)

function Engine(
        path::AbstractString; ctx::Integer = 32768, chunk::Integer = 512, alias = nothing, snapshots::Integer = 4,
        draft::Union{Nothing, AbstractString} = nothing, draft_max::Union{Nothing, Integer} = nothing,
        draft_min::Integer = 0, draft_p_min::Union{Nothing, Real} = nothing, draft_p_cum::Union{Nothing, Real} = nothing, draft_sampling::Symbol = :greedy, lookup::Union{Nothing, AnviLLM.Lookup} = nothing, draft_vocab::Union{Nothing, AbstractString} = nothing,
        defaults::AbstractDict = Dict{String, Any}(), constraint::Union{Nothing, Constraint} = nothing,
        fit_ctx = nothing, cache_k::AnviLLM.KVFormat = AnviLLM.F16Format(),
        cache_v::AnviLLM.KVFormat = AnviLLM.F16Format(), context_shift::Bool = false, keep::Integer = 0,
        expert_cache_mib::Union{Nothing, Integer} = nothing, expert_static_mib::Integer = 0, expert_host_mib::Integer = 0,
        expert_calibration::Union{Nothing, AbstractString} = nothing, expert_disk_cache_mib::Integer = AnviLLM.DEFAULT_DISK_CACHE_MIB, rope::AnviLLM.RopeScaling = AnviLLM.NO_ROPE_SCALING,
        ctx_checkpoints::Integer = DEFAULT_CTX_CHECKPOINTS, checkpoint_min_step::Integer = DEFAULT_CHECKPOINT_MIN_STEP, cache_ram_mib::Integer = DEFAULT_CACHE_RAM_MIB,
        loops::Union{Nothing, Integer} = nothing, loops_max::Union{Nothing, Integer} = nothing, loop_kv::Union{Nothing, Symbol} = nothing,
        loop_draft::Bool = false, override_kv = (),
    )
    draft_max = something(draft_max, cli_draft_max(path, draft; override_kv))
    snapshots >= 0 || throw(ArgumentError(lazy"snapshots = $snapshots must not be negative"))
    ctx_checkpoints >= 0 || throw(ArgumentError(lazy"ctx_checkpoints = $ctx_checkpoints must not be negative"))
    checkpoint_min_step >= 0 || throw(ArgumentError(lazy"checkpoint_min_step = $checkpoint_min_step must not be negative"))
    cache_ram_mib >= -1 || throw(ArgumentError(lazy"cache_ram_mib = $cache_ram_mib must be at least -1 (-1: no limit, 0: no prompt cache)"))
    draft_max >= 1 || throw(ArgumentError(lazy"draft_max = $draft_max must be at least 1"))
    isnothing(draft) && (draft_min != 0 || something(draft_p_min, 0) != 0 || something(draft_p_cum, 0) != 0 || draft_sampling !== :greedy) &&
        throw(ArgumentError("draft_min, draft_p_min, draft_p_cum and draft_sampling need a draft file"))
    # The most tokens a step proposes: the head's chain, or the longest lookup draft that fits.
    drafter = !isnothing(draft) || loop_draft
    nspec = isnothing(lookup) ? draft_max : max(drafter ? draft_max : 0, AnviLLM.lookup_limit(lookup))
    !drafter && isnothing(lookup) || nspec < chunk || throw(
        ArgumentError(
            isnothing(lookup) || drafter && nspec == draft_max ? lazy"draft_max = $draft_max must be less than chunk = $chunk" :
                lazy"the lookup's longest draft, $nspec tokens, must be less than chunk = $chunk",
        ),
    )
    check_cache_format(cache_k)
    check_cache_format(cache_v)
    keep >= -1 || throw(ArgumentError(lazy"keep = $keep must be at least -1 (-1 keeps the whole prompt)"))
    device() # fails before the file is read when no device package is loaded
    f = AnviLLM.read_split_gguf(path; override_kv)
    for (k, v) in unique(first, override_kv)
        @info "metadata override: $k = $(repr(v))"
    end
    md = f.metadata
    loops, loops_max, loop_kv = loop_settings(md, loops, loops_max, loop_kv)
    if !isnothing(loops)
        loop_kv === :last_loop && (drafter || !isnothing(lookup)) && throw(ArgumentError("speculative decoding needs --loop-kv per_loop for dory2"))
        isnothing(draft) || throw(ArgumentError("dory2 has no draft head; n-gram lookup is supported with --loop-kv per_loop"))
        loop_draft && loops_max < 2 && throw(ArgumentError(loop_draft_loops(loops_max)))
        # Under last_loop no prefix is reused, so snapshots, checkpoints and the prompt cache would only take memory.
        loop_kv === :last_loop && ((snapshots, ctx_checkpoints, cache_ram_mib) = (0, 0, 0))
    elseif loop_draft
        throw(ArgumentError("--spec-type draft-loop applies to dory2 models; the architecture is $(md["general.architecture"])"))
    end
    isnothing(draft) || isfile(draft) || throw(ArgumentError("the draft file $draft does not exist"))
    msg = foreign_head_error(f, path, draft, expert_cache_mib)
    isnothing(msg) || throw(ArgumentError(msg))
    # A file that holds its own block shares its embedding and output with the model.
    own = !isnothing(draft) && samefile(draft, path)
    ctx = slot_ctx(md, ctx, rope)
    # The state's chunk, which sizes its sliding-window rings and buffers: the requested one, capped on a backend without chunk matmul.
    held_chunk = AnviLLM.state_chunk(AnviLLM.weight_backend(device()), chunk, !isnothing(expert_cache_mib))
    sampling_defaults = merge(gguf_sampling(md), defaults)
    msg = penalty_error(get(sampling_defaults, "repeat_penalty", 1), get(sampling_defaults, "frequency_penalty", 0), get(sampling_defaults, "presence_penalty", 0))
    isnothing(msg) || throw(ArgumentError("the sampling defaults are invalid: $msg"))
    if context_shift
        !drafter && isnothing(lookup) || throw(ArgumentError("context shift cannot be used with speculative decoding"))
        reason = shift_unsupported(md, isnothing(fit_ctx) ? ctx : nothing, held_chunk)
        isnothing(reason) || throw(ArgumentError(reason))
    end
    haskey(md, "tokenizer.chat_template") || throw(ArgumentError("$path has no tokenizer.chat_template"))
    tokens = md["tokenizer.ggml.tokens"]
    token_text(key) = haskey(md, key) ? String(tokens[Int(md[key]) + 1]) : ""
    template_source = String(md["tokenizer.chat_template"])
    template = ChatTemplate(template_source)
    offloaded = isnothing(expert_cache_mib) ? GGUFForge.GGUFFile[] : [f]
    vocab = isnothing(draft) || isnothing(draft_vocab) ? nothing : AnviLLM.read_draft_vocab(draft_vocab)
    model = try
        load_model(
            f, device(); nctx = ctx, cache_k, cache_v, expert_cache_mib, expert_static_mib, expert_host_mib, expert_calibration, expert_disk_cache_mib,
            expert_mtp = engine_expert_mtp(f, path, draft, expert_cache_mib), draft_max = max(nspec, 1), mtp_max = draft_max, chunk,
            # The state is built for `loops_max`, and a model of `loops_max` loops makes the views of every count.
            draft_vocab = vocab, rope, loops = loops_max, loops_max, loop_kv,
        )
    catch
        foreach(unmap!, offloaded)
        rethrow()
    end
    progress!(false)
    head = state = ds = drafting = loop_head = nothing
    # The views of loop counts below `loops_max` and their speculators, released before the state they view.
    views, view_drafts = ModelState[], Drafting[]
    try
        dfile = isnothing(draft) ? nothing : own ? f : AnviLLM.read_split_gguf(draft)
        dflash = !isnothing(dfile) && get(dfile.metadata, "general.architecture", nothing) == "dflash"
        if dflash
            isnothing(draft_vocab) || throw(ArgumentError("draft_vocab restricts an MTP head's tokens; the DFlash drafter $draft has none to restrict"))
            head = AnviLLM.load_dflash(dfile, device(), model)
            draft_max < head.block_size ||
                throw(ArgumentError(lazy"draft_max = $draft_max drafts and the last token do not fit the DFlash drafter's block of $(head.block_size); the most is $(head.block_size - 1)"))
            progress!(false)
        elseif !isnothing(draft)
            (iszero(draft_min) && iszero(something(draft_p_min, 0)) && iszero(something(draft_p_cum, 0)) && draft_sampling === :greedy) ||
                throw(ArgumentError("draft_min, draft_p_min, draft_p_cum and draft_sampling apply to a DFlash drafter; $draft is a draft head"))
            head = AnviLLM.load_draft_head(dfile, device(), model; shared = own, vocab, rope, rope_md = md)
            progress!(false)
        end
        if isnothing(fit_ctx)
            layout = memory_layout(f; chunk = held_chunk, snapshots, draft = own ? nothing : dfile, draft_max = !drafter && isnothing(lookup) ? 0 : nspec, head = !isnothing(draft), cache_k, cache_v, loops_max, loop_kv)
            check_state_fits(layout, ctx, device_free(); margin = MARGIN)
        else
            ctx = slot_ctx(md, Int(fit_ctx()), rope)
            reason = context_shift ? shift_unsupported(md, ctx, held_chunk) : nothing
            isnothing(reason) || throw(ArgumentError(reason))
        end
        state = ModelState(model, device(); nctx = ctx, chunk, cache_k, cache_v, capture = dflash ? head.target_layers : Int[])
        AnviLLM.warm_prompt!(state, model)
        progress!(false)
        reason = context_shift ? AnviLLM.shift_refusal(state, model) : nothing
        isnothing(reason) || throw(ArgumentError("context shift is not supported: " * reason))
        if dflash
            # The drafter's caches stay Float16 whatever the target's types, as llama.cpp's draft
            # cache types default to f16: the draft pass reads plain floats.
            ds = AnviLLM.DFlashState(head, model; ctx, chunk)
            drafting = Drafting(ds, AnviLLM.Speculator(model, head, state, ds; nmax = nspec, block_max = draft_max, n_min = draft_min, p_min = something(draft_p_min, DFLASH_P_MIN), p_cum = something(draft_p_cum, isnothing(draft_p_min) ? DFLASH_P_CUM : 0.0), draft_sampling, lookup), nspec)
        elseif !isnothing(head)
            ds = AnviLLM.DraftState(head, device(); nctx = ctx, chunk, cache_k, cache_v)
            drafting = Drafting(ds, AnviLLM.Speculator(model, head, state, ds; nmax = nspec, mtp_max = draft_max, lookup), nspec)
        elseif loop_draft
            # The drafter's view of the state is the state of one loop, released with the other views.
            loop_head = AnviLLM.LoopDraft(model, state; nmax = nspec)
            push!(views, loop_head.st)
            drafting = Drafting(nothing, AnviLLM.Speculator(model, loop_head, state; nmax = nspec, draft_max, lookup), nspec)
        elseif !isnothing(lookup)
            drafting = Drafting(nothing, AnviLLM.Speculator(model, state; nmax = nspec, lookup), nspec)
        end
        models, states, drafts = Model[], ModelState[], Union{Nothing, Drafting}[]
        # Made after the speculator of `loops_max` has grown the state's trails, which the views share.
        for k in 1:(something(loops_max, 1) - 1)
            shared = loop_draft && k == 1
            mk = shared ? loop_head.model : AnviLLM.with_loops(model, k)
            sk = shared ? loop_head.st : AnviLLM.loop_state(state, model, mk)
            shared || push!(views, sk)
            # A count of one loop is the loop draft's own: it drafts only from a lookup.
            dk = if isnothing(drafting) || loop_draft && isnothing(lookup) && k == 1
                nothing
            elseif loop_draft && k > 1
                Drafting(nothing, AnviLLM.Speculator(mk, loop_head, sk; nmax = nspec, draft_max, lookup), nspec)
            else
                Drafting(nothing, AnviLLM.Speculator(mk, sk; nmax = nspec, lookup), nspec)
            end
            isnothing(dk) || push!(view_drafts, dk)
            push!(models, mk)
            push!(states, sk)
            push!(drafts, dk)
        end
        push!(models, model)
        push!(states, state)
        push!(drafts, drafting)
        current = something(loops, 1)
        snapshot_bytes = AnviLLM.snapshot_nbytes(state, dflash ? ds : nothing)
        max_checkpoints = checkpoint_count(snapshot_bytes, ctx, ctx_checkpoints, checkpoint_min_step, cache_ram_mib)
        cache_bytes_limit = cache_limit(snapshot_bytes, max_checkpoints, cache_ram_mib)
        if loop_kv === :last_loop
            log_request("loop_kv last_loop: no snapshots, ctx checkpoints or prompt cache (a request reuses no earlier prefix)")
        elseif !iszero(snapshot_bytes)
            log_request(
                "ctx checkpoints: ", max_checkpoints, " of ", ctx_checkpoints, ", ", round(snapshot_bytes / 2^20; digits = 1), " MiB each, ",
                cache_ram_mib < 0 ? "no cache-ram limit" : "within cache-ram $cache_ram_mib MiB", "; prompt cache: ",
                cache_bytes_limit < 0 ? "none" : iszero(cache_bytes_limit) ? "unlimited" : "$(cache_bytes_limit >> 20) MiB",
            )
        end
        return Engine(
            models[current], states[current], GGUFTokenizer(f), template, reply_format(template_source, template), ctx,
            something(alias, first(splitext(basename(path)))), String(path), (cache_name(cache_k), cache_name(cache_v)),
            token_text("tokenizer.ggml.bos_token_id"), token_text("tokenizer.ggml.eos_token_id"), ReentrantLock(),
            Int32[], SavedState[], Snapshot[], snapshots, 0, drafts[current], sampling_defaults, non_thinking_sampling(md, defaults), context_shift, Int(keep),
            constraint, ConstraintRuntime(), offloaded, gguf_suppress_tokens(md), BreakerCache(),
            Checkpoint[], Snapshot[], max_checkpoints, Int(checkpoint_min_step), snapshot_bytes, 0,
            cache_bytes_limit < 0 ? nothing : PromptCache(cache_bytes_limit, ctx), (:none, 0),
            models, states, drafts, something(loops, 0), something(loops, 0),
        )
    catch
        # Freed now: the next model loaded does not fit beside them.
        foreach(d -> release!(d.speculator), view_drafts)
        foreach(release!, views)
        isnothing(drafting) || release!(drafting.speculator)
        foreach(x -> isnothing(x) || release!(x), (ds, state, head))
        release!(model)
        foreach(unmap!, offloaded)
        rethrow()
    end
end

# Forgets what the state holds; the snapshots' memory is kept for later ones.
function invalidate!(e::Engine)
    empty!(e.held)
    for s in e.saved
        push!(e.spare, s.snap)
    end
    empty!(e.saved)
    drop_checkpoints!(e, c -> true)
    return nothing
end

# Drops the checkpoints `drop` selects, keeping their memory for later ones.
function drop_checkpoints!(e::Engine, drop)
    filter!(e.checkpoints) do c
        drop(c) || return true
        c.parked || push!(e.checkpoint_spare, c.snap)
        return false
    end
    return nothing
end

# Puts the state back to its latest snapshot or checkpoint after a request was cancelled. They stay
# valid: each is of a prefix of `e.held`, and a request writes only positions after them.
function fall_back!(e::Engine)
    s = nothing
    for c in Iterators.flatten((e.saved, e.checkpoints))
        (isnothing(s) || c.pos > s.pos) && (s = c)
    end
    isnothing(s) && return invalidate!(e)
    restore_point!(e, s)
    s isa SavedState && (s.stamp = (e.tick += 1))
    resize!(e.held, s.pos)
    return nothing
end

# A DFlash drafter's state, which the engine's snapshots, checkpoints and cached prompts include;
# `nothing` for other drafters and without one.
dflash_state(e) = isnothing(e.draft) || !(e.draft.state isa AnviLLM.DFlashState) ? nothing : e.draft.state

# Puts the state, and a DFlash drafter's, back to `point`, a snapshot or checkpoint; the drafter
# forgets the positions after it. A restore that fails part way may leave the target restored and
# the drafter not, so it forgets the state and its snapshots and checkpoints before rethrowing.
function restore_point!(e, point)
    ds = dflash_state(e)
    try
        restore!(e.state, ds, point.snap)
        isnothing(ds) || AnviLLM.truncate_injected!(ds, point.pos)
        restore_pending!(e.draft, point)
    catch
        invalidate!(e)
        rethrow()
    end
    return nothing
end

function Base.close(e::Engine)
    lock(e.lock) do
        invalidate!(e)
        foreach(release!, e.spare)
        empty!(e.spare)
        empty!(e.checkpoint_spare)
        e.prompt_cache = nothing
        # The drafting and state of the most loops are the base the others view, and go last.
        base = last(e.drafts)
        if !isnothing(base)
            isnothing(base.speculator.lookup) || AnviLLM.lookup_close!(base.speculator.lookup)
            # A count without a lookup under a loop draft has no speculator.
            foreach(d -> isnothing(d) || release!(d.speculator), e.drafts)
            isnothing(base.state) || release!(base.state)
            isnothing(base.speculator.head) || release!(base.speculator.head)
        end
        foreach(release!, e.states)
        e.constrained.pool = nothing
        e.constrained.trie = nothing
        empty!(e.constrained.grammars)
        empty!(e.constrained.order)
        release!(e.tokenizer)
        # Freed now rather than by the garbage collector: another model loaded meanwhile
        # does not fit beside these weights, and a pool allocation that fails for lack of
        # memory corrupts HIP's runtime heap on ROCm 7.1 (ROCr warns "Can't find memory
        # handle", the process aborts at exit) unless HIP's memory-pool VM heap is off.
        # The others share its weights.
        release!(last(e.models))
        # After the weights: releasing the model unregisters the mapped ranges.
        foreach(unmap!, e.offloaded)
        empty!(e.offloaded)
    end
    return nothing
end

# `body` with the server's default `chat_template_kwargs` under the request's own, as llama-server merges
# them: a request's kwargs replace the default of the same name, and a request field of another type
# than an object is ignored.
function with_template_kwargs(e, body::AbstractDict)
    defaults = get(e.defaults, "chat_template_kwargs", nothing)
    isnothing(defaults) && return body
    request = get(body, "chat_template_kwargs", nothing)
    merged = request isa AbstractDict ? merge(defaults, request) : defaults
    return merge(body, obj("chat_template_kwargs" => merged))
end

# Whether `body` turns thinking off: a `reasoning_effort` of "none" or "off", or chat template variables (the request's over the server's)
# that set `enable_thinking` to false or `reasoning_effort` to "off".
function thinking_off(e, body::AbstractDict)
    effort = get(body, "reasoning_effort", nothing)
    effort in ("none", "off") && return true
    kwargs = get(with_template_kwargs(e, body), "chat_template_kwargs", nothing)
    kwargs isa AbstractDict || return false
    return get(kwargs, "enable_thinking", nothing) === false || (isnothing(effort) && get(kwargs, "reasoning_effort", nothing) == "off")
end

# The variables the engine's chat template renders `body` with.
function prompt_context(e, body::AbstractDict)
    effort = get(body, "reasoning_effort", nothing)
    levels = String[]
    if effort isa AbstractString && !isempty(effort)
        levels, rejected = reasoning_effort_levels(e.template)
        effort in rejected && throw(ChatTemplateError("reasoning_effort \"$effort\" is not supported by the chat template, supported levels: " * join(levels, ", ")))
    end
    ctx = template_context(with_template_kwargs(e, body); bos_token = e.bos, eos_token = e.eos, content_format = content_format(e.template), preserve_reasoning = true)
    # A template that lists "none" among its levels is told so when thinking is turned off.
    effort in ("none", "off") && effort in levels && (ctx["reasoning_effort"] = ctx["reasoning_strength"] = effort)
    return ctx
end

# The prompt of a request that continues its last message and the turn it ends with, which the reply parser
# needs to see; `nothing` when the request continues no message, or the reply format has no turn to continue.
function continued_prompt(e, body::AbstractDict)
    c = request_continuation(body, get(e.defaults, "prefill_assistant", true))
    isnothing(c) && return nothing
    before = merge(body, obj("messages" => body["messages"][1:(end - 1)], "add_generation_prompt" => false))
    rendered = render(e.template, prompt_context(e, before))
    turn = continuation_prompt(e.format, rendered, c)
    return isnothing(turn) ? nothing : (rendered * turn, turn)
end

# The prompt text for a request, and the part of it the template appends to open the reply
# (`<think>\n`, for instance), which the reply parser needs to see.
function render_prompt(e, body::AbstractDict)
    continued = continued_prompt(e, body)
    isnothing(continued) || return continued
    now = time() # one instant for both renderings, so that they differ only in the generation prompt
    prompt = render(e.template, prompt_context(e, body); now)
    e.format isa PlainReply && return prompt, ""
    opening = copy(body)
    opening["add_generation_prompt"] = false
    without = render(e.template, prompt_context(e, opening); now)
    genprompt = startswith(prompt, without) ? slice(prompt, ncodeunits(without) + 1, ncodeunits(prompt)) : ""
    if e.format isa GemmaReply && endswith(prompt, "<turn|>\n")
        # A template that ends the prompt with a closed turn leaves the model's turn to us.
        prompt *= GEMMA_TURN
        genprompt = GEMMA_TURN
    end
    return prompt, genprompt
end

# `prompt` without the BOS token it starts with and the EOS token it ends with, for the ones
# the tokenizer adds itself.
function strip_specials(e, prompt)
    first_byte = e.tokenizer.add_bos && !isempty(e.bos) && startswith(prompt, e.bos) ? ncodeunits(e.bos) + 1 : 1
    last_byte = ncodeunits(prompt)
    e.tokenizer.add_eos && !isempty(e.eos) && endswith(prompt, e.eos) && (last_byte -= ncodeunits(e.eos))
    return slice(prompt, first_byte, last_byte)
end

# The chat template's rendering of a request, as `/apply-template` answers it.
function chat_prompt(e, body::AbstractDict)
    continued = continued_prompt(e, body)
    return strip_specials(e, isnothing(continued) ? render(e.template, prompt_context(e, body)) : first(continued))
end

# The token ids a request's prompt runs as, and the part of its text the template appends to
# open the reply (see `render_prompt`).
function prompt_ids(e, body::AbstractDict)
    prompt, genprompt = render_prompt(e, body)
    return AnviLLM.tokenize(e.tokenizer, strip_specials(e, prompt); parse_special = true), genprompt
end

"""
    Completion

The result of [`complete`](@ref): the parsed `reply`, `finish` (`:stop` for an end-of-generation
token or a stop string, `:length` for the token limit or a full context), the `stop_string`
that ended it if any, and the token counts, with `prefilled_tokens` the prompt tokens that were
run (the others were already in the state). `probs` holds the [`TokenProbs`](@ref) of the reply's
tokens when the request asked for probabilities, and `loops` a dory2 model's loop count.
"""
struct Completion
    reply::ParsedReply
    finish::Symbol
    stop_string::Union{Nothing, String}
    prompt_tokens::Int
    completion_tokens::Int
    prefilled_tokens::Int
    probs::Vector{TokenProbs}
    loops::Int # the loop count the reply ran with; 0 for a model without loops
end
Completion(reply, finish, stop_string, prompt_tokens, completion_tokens, prefilled_tokens, probs = TokenProbs[]) =
    Completion(reply, finish, stop_string, prompt_tokens, completion_tokens, prefilled_tokens, probs, 0)

# A request's steps go to stderr, the service's log; a request that stops showing them
# while its job runs is stuck inside a step.
log_request(parts...) = (println(stderr, "anvillm: ", parts...); flush(stderr); nothing)
seconds(t) = round(t; digits = 1)

"Seconds between log lines that report how far a long prompt has got."
const PROMPT_LOG_INTERVAL = 30

"""
    complete(engine, body, spec; on_start, on_prefill, on_reply, on_token, on_chunk) -> Completion

Generate the reply to the OpenAI-style request `body` with the settings in `spec`. Waits
for earlier requests. `on_start(prompt_tokens)` is called once the prompt is ready, and
`on_prefill(reply)` with the reply the prompt already holds (what a continued message wrote, nothing for other requests), and
`on_reply(reply)` with the partly parsed reply whenever its text has grown, and `on_chunk(reached)` after each prompt chunk with the number of
prompt tokens run. When `spec` asks for
token probabilities (`spec.n_probs`), `on_token(probs)` is called with each token's
[`TokenProbs`](@ref) before the `on_reply` its text causes (a token that ends inside a character has
none), and the request is decoded without a draft head, which does not compute them. In a
[`Worker`](@ref)'s job, it calls [`progress!`](@ref) after each prompt chunk and for each
token, and so ends with [`Cancelled`](@ref) once the job is cancelled.
"""
function complete(e::Engine, body::AbstractDict, spec::GenSpec; on_start = identity, on_prefill = identity, on_reply = identity, on_token = identity, on_chunk = identity)
    loops = loops_field(body, e.default_loops, loop_limit(e))
    tokens, genprompt = prompt_ids(e, body)
    n = length(tokens)
    # A prompt that fills the context is refused whether or not the context shifts, as in llama.cpp.
    n < e.nctx || throw(
        ApiError(
            400, "exceed_context_size_error", "request ($n tokens) exceeds the available context size ($(e.nctx) tokens), try increasing it",
            Pair{String, Any}["n_prompt_tokens" => n, "n_ctx" => e.nctx],
        )
    )
    return lock(e.lock) do
        iszero(loops) || use_loops!(e, loops)
        st, m = e.state, e.model
        # Before the reply starts, so that a grammar that does not parse is an error response.
        active = begin_constraint(e, spec, genprompt)
        # The draft head decodes only requests whose sampling the rejection rule reproduces. Under a constraint it
        # proposes freely and the target takes the tokens the constraint allows.
        wants_probs = spec.n_probs > 0
        heads = !isnothing(e.draft) && !wants_probs && AnviLLM.draft_compatible(spec.sampling)
        on_start(n)
        on_prefill(constrained_reply(spec, parse_reply(e.format, genprompt, "", spec.tools, true), true))
        t0 = time()
        e.task += 1
        swap_prompt!(e, tokens)
        shared, held = shared_prefix(e.held, tokens), length(e.held)
        start = resume!(e, tokens)
        log_request("request: ", n, " prompt tokens, ", start, " of them already in the state; ", resume_summary(e, tokens, shared, held))
        try
            run_prompt!(e, tokens, start; on_chunk)
            t1 = time()
            log_request("prompt: ", n - start, " tokens in ", seconds(t1 - t0), " s")
            tt, bytes = TokenText(spec.stops), UInt8[]
            stopper = tt.stopper
            eog_token = nothing
            text, generated, finish = "", 0, :length
            entries = TokenProbs[]
            piece(id) = token_piece(i -> String(detokenize!(UInt8[], e.tokenizer, (i,); special = false)), e.tokenizer.nvocab, id)
            # Keeps the probabilities `probs = (prob, top)` of `token`, which added `sent` to the reply.
            function record!(token, probs, sent)
                isnothing(probs) && return nothing
                entry = TokenProbs(token, sent, probs...)
                push!(entries, entry)
                return on_token(entry)
            end
            # Takes the next token of the reply, with its probabilities if asked for; true when the reply ends with it.
            taken = 0
            function consume(token, probs = nothing)
                taken += 1
                progress!()
                if is_eog(e.tokenizer, token)
                    finish = :stop
                    eog_token = token
                    at_boundary(tt) && record!(token, probs, piece(token))
                    return true
                end
                generated += 1
                empty!(bytes)
                detokenize!(bytes, e.tokenizer, (token,); special = true)
                released, complete = release_token!(tt, bytes)
                complete && record!(token, probs, released)
                if !isempty(released)
                    text *= released
                    on_reply(constrained_reply(spec, parse_reply(e.format, genprompt, text, spec.tools, true), true))
                end
                if !isnothing(stopper.hit)
                    finish = :stop
                    return true
                end
                # Without a context shift the reply ends when the state holds `nctx - 1` tokens, as in llama.cpp.
                return spec.max_tokens >= 0 && generated >= max(spec.max_tokens, 1) || !e.context_shift && n + generated >= e.nctx
            end
            # Decodes the rest of the reply without the draft head, from the state after `history` (its length is `pos`).
            function decode_plain!(history, pos)
                post = wants_probs && spec.post_sampling_probs
                sampler = Sampler(spec.sampling, st.logits; seed = spec.seed, probs = post)
                window = AnviLLM.history_window(spec.sampling)
                while true
                    # The model's own distribution: the sampler changes the logits in place.
                    raw = wants_probs && !post ? Array(st.logits) : nothing
                    sample!(st, sampler, view(history, max(firstindex(history), lastindex(history) - window + 1):lastindex(history)))
                    token = only(Array(st.row))
                    gate = gate_of(active)
                    forced = !isnothing(gate) && forcing(gate)
                    isnothing(active) || (token = constrain!(active, st, sampler, token))
                    # A forced token is the only one the sampler could draw: its probability after sampling is 1.
                    probs = if !wants_probs
                        nothing
                    elseif forced && post
                        (1.0f0, [TokenProb(token, piece(token), 1.0f0)])
                    else
                        draw_probs(sampler, raw, token, spec.n_probs, e.tokenizer.nvocab, piece)
                    end
                    consume(token, probs) && break
                    push!(history, token)
                    if e.context_shift && length(e.held) + 1 >= e.nctx
                        shift!(e, n, something(spec.n_keep, e.keep), spec.n_discard)
                        pos = length(e.held)
                    end
                    forward!(st, m, token, pos)
                    push!(e.held, token)
                    pos += 1
                end
                return nothing
            end
            if heads
                speculate!(e, consume, tokens, spec; constraint = active)
                # The tokens the constraint was passed beyond those the reply took (a stop inside a cycle) do not count.
                isnothing(active) || (constraint_stats(active).tokens = taken)
                keep!(e, length(e.held))
            else
                decode_plain!(collect(Int32, tokens), n)
                isnothing(e.draft) ? keep!(e, length(e.held)) : fall_back!(e)
            end
            if !isnothing(active)
                s = finish_constraint!(active)
                summary = budget_summary(active)
                isnothing(summary) || log_request(summary)
                active isa BudgetConstraint || log_request(
                    "constraint: ", s.rejected, " of ", s.tokens, " tokens redrawn, ", s.masks_built, " masks built, ", s.uploads,
                    " uploaded; check ", round(s.check_ns / 1.0e6; digits = 2), " ms, masks ", round(s.mask_ns / 1.0e6; digits = 2),
                    heads ? " ms (redraws are part of the head's cycles)" : " ms, redraws " * string(round(s.redraw_ns / 1.0e6; digits = 2)) * " ms",
                )
            end
            log_request("reply: ", generated, " tokens in ", seconds(time() - t1), " s, ", finish)
            text *= finish_text!(tt, entries, eog_token)
            if !isnothing(stopper.hit) && !spec.stream && !isempty(entries)
                # A reply that ends at a stop string reports without as many tokens as the string has, as llama-server does.
                stop_tokens = AnviLLM.tokenize(e.tokenizer, stopper.hit; parse_special = false, add_special = false)
                resize!(entries, length(entries) - min(length(stop_tokens), length(entries)))
            end
            Completion(constrained_reply(spec, parse_reply(e.format, genprompt, text, spec.tools, false), false), finish, stopper.hit, n, generated, n - start, entries, loops)
        catch err
            log_request("request ended after ", seconds(time() - t0), " s: ", sprint(showerror, err))
            # `Cancelled` comes between steps; any other error may leave the snapshots unknown.
            err isa Cancelled ? fall_back!(e) : invalidate!(e)
            rethrow()
        end
    end
end

# Makes the state hold the longest usable prefix of `tokens` and returns its length `start`:
# the state continues from the tokens it holds, or from the latest snapshot or checkpoint of a
# prefix, and the later positions are overwritten by what runs next. At least one token is left
# to run, for the logits after the prompt. `e.resumed` says which of them it was.
#
# A DFlash drafter drafts only after positions whose layer inputs it was given, and `forward!`
# steps capture none. When the state holds tokens past the drafter's `valid` ones, a target whose
# state rolls back by position (no recurrent state and no sliding-window ring: `snapshot_nbytes` is
# zero) continues from `valid`, running the rest of the prompt again with capture. Any other
# target cannot go back to `valid` by itself (its recurrent state and rings are those after the
# last token), so it continues from a snapshot or checkpoint, which hold the drafter's state too,
# or from the start.
function resume!(e::Engine, tokens)
    st = e.state
    ds = dflash_state(e)
    n = length(tokens)
    # Under `last_loop` nothing is shared: the prompt runs from its start.
    shared = is_last_loop(e) ? 0 : shared_prefix(e.held, tokens)
    limit = min(shared, n - 1)
    # The state itself, when what it holds is all a prefix of the request.
    start = shared == length(e.held) && length(e.held) <= n - 1 ? length(e.held) : 0
    if !isnothing(ds) && start > ds.valid[]
        start = iszero(AnviLLM.snapshot_nbytes(st)) ? ds.valid[] : 0
    end
    kind = start > 0 ? :state : :none
    best = nothing
    for s in e.saved
        if start < s.pos <= limit
            start = s.pos
            best = s
            kind = :snapshot
        end
    end
    if !isnothing(best)
        restore_point!(e, best)
        best.stamp = (e.tick += 1)
    end
    cp = best_checkpoint(e.checkpoints, start, limit, e.loops)
    if !isnothing(cp)
        restore_point!(e, cp)
        start = cp.pos
        kind = :checkpoint
    elseif isnothing(best) && iszero(start)
        reset!(st)
        isnothing(e.draft) || fill!(e.draft.speculator.pending, 0)
    end
    # The drafter's cells after `start`, like the state's, are about to be overwritten.
    isnothing(ds) || AnviLLM.truncate_injected!(ds, start)
    # Snapshots and checkpoints after `start` describe positions that are about to be overwritten.
    filter!(e.saved) do s
        s.pos <= start || (push!(e.spare, s.snap); false)
    end
    drop_checkpoints!(e, c -> c.pos > start)
    resize!(e.held, start)
    e.resumed = (kind, start)
    return start
end

# What `resume!` did, for the request's log line: how many of the `held` tokens the request shares
# (`shared`), the tokens where the two differ, and what the state was put back to.
function resume_summary(e::Engine, tokens, shared, held)
    how = e.resumed[1] === :state ? "continued from the state" :
        e.resumed[1] === :none ? "state reset" :
        "restored the $(e.resumed[1] === :snapshot ? "snapshot" : "checkpoint") at $(e.resumed[2])"
    where = shared == held || shared == length(tokens) ? "" : "; they differ at token $shared, held " * token_context(e, e.held, shared) * ", request " * token_context(e, tokens, shared)
    return "shares $shared of the $held held tokens$where; $how"
end

# The text of the tokens of `ids` around index `at` (0-based), quoted.
function token_context(e::Engine, ids, at)
    range = (max(0, at - 3) + 1):min(length(ids), at + 4)
    bytes = detokenize!(UInt8[], e.tokenizer, view(ids, range); special = true)
    return repr(String(bytes))
end

# Before a request: parks the held prompt in the prompt cache when the request does not extend it, and
# swaps in a cached prompt that serves the request better, as llama-server does (a request that shares
# more than a tenth of its tokens and half of the held prompt's keeps the held prompt).
function swap_prompt!(e::Engine, tokens)
    cache = e.prompt_cache
    (isnothing(cache) || isempty(e.held)) && return nothing
    shared, held = shared_prefix(e.held, tokens), length(e.held)
    keeps_held(shared, held, length(tokens)) && return nothing
    before = map(objectid, cache.entries) # identities only: a reference would keep an evicted prompt alive
    exchange!(e, cache, tokens, shared, held)
    # A prompt that left the cache, evicted or restored, is hundreds of MiB of host memory that nothing refers to,
    # and it stays allocated until a full collection, which an idle server or a long reply may not reach.
    if !issubset(before, map(objectid, cache.entries))
        GC.gc()
        # The collection also frees whatever device arrays nothing refers to, and the prompt's uploads follow.
        AnviLLM.settle_frees!(AnviLLM.KernelAbstractions.get_backend(e.state.x))
    end
    return nothing
end

# Parks the held prompt and restores the cached prompt that serves `tokens` better, if any. Not inlined: the
# collection in `swap_prompt!` frees a restored prompt's host copy only once no frame refers to it.
@noinline function exchange!(e::Engine, cache::PromptCache, tokens, shared, held)
    park!(e, cache)
    best = best_cached(cache, tokens, shared, held; e.loops, last_loop = is_last_loop(e))
    isnothing(best) || unpark!(e, cache, best)
    return nothing
end

# Copies the held prompt, its state and its snapshots and checkpoints to the prompt cache.
function park!(e::Engine, cache::PromptCache)
    t0 = time()
    len = length(e.held)
    saved_bytes = length(e.saved) * e.snapshot_bytes
    bytes = AnviLLM.sequence_nbytes(e.state, len) + saved_bytes + length(e.checkpoints) * e.snapshot_bytes
    isnothing(draft_state(e)) || (bytes += AnviLLM.sequence_nbytes(draft_state(e), len))
    reason = admit!(cache, e.held, bytes)
    if !isnothing(reason)
        log_request("prompt cache: not saving the held prompt of ", len, " tokens: ", reason)
        return nothing
    end
    checkpoints = copy(e.checkpoints)
    for s in e.saved
        push!(checkpoints, Checkpoint(AnviLLM.host_snapshot(s.snap), s.pos, 0, s.pending, e.loops))
    end
    foreach(c -> c.parked = true, checkpoints)
    sort!(checkpoints; by = c -> c.pos)
    push!(
        cache.entries, CachedPrompt(
            copy(e.held), AnviLLM.save_sequence(e.state, len), isnothing(draft_state(e)) ? nothing : AnviLLM.save_sequence(draft_state(e), len),
            checkpoints, isnothing(e.draft) ? Float32[] : Array(e.draft.speculator.pending), bytes, e.loops,
        )
    )
    trim!(cache)
    log_request(
        "prompt cache: saved the held prompt of ", len, " tokens, ", length(checkpoints), " checkpoints, ", round(bytes / 2^20; digits = 1), " MiB in ",
        seconds(time() - t0), " s; ", length(cache.entries), " prompts, ", round(cache_bytes(cache) / 2^20; digits = 1), " MiB",
    )
    return nothing
end

# Replaces the held prompt and the state with the cached `entry`, which leaves the cache.
function unpark!(e::Engine, cache::PromptCache, entry::CachedPrompt)
    t0 = time()
    invalidate!(e)
    AnviLLM.load_sequence!(e.state, entry.sequence)
    isnothing(draft_state(e)) || AnviLLM.load_sequence!(draft_state(e), entry.draft)
    isnothing(e.draft) || copyto!(e.draft.speculator.pending, entry.pending)
    append!(e.held, entry.tokens)
    append!(e.checkpoints, entry.checkpoints)
    filter!(x -> x !== entry, cache.entries)
    log_request(
        "prompt cache: restored a prompt of ", length(entry.tokens), " tokens, ", length(entry.checkpoints), " checkpoints, ",
        round(entry.bytes / 2^20; digits = 1), " MiB in ", seconds(time() - t0), " s",
    )
    return nothing
end

# A checkpoint after the first `pos` tokens of `e.held`, which the state holds.
function make_checkpoint!(e::Engine, pos::Integer)
    t0 = time()
    for c in make_room!(e.checkpoints, e.max_checkpoints, e.checkpoint_min_step, e.task, pos)
        log_request("erasing context checkpoint at ", c.pos, " (", round(e.snapshot_bytes / 2^20; digits = 1), " MiB)")
        c.parked || push!(e.checkpoint_spare, c.snap)
    end
    snap = isempty(e.checkpoint_spare) ? snapshot(e.state, dflash_state(e); host = true) : snapshot!(pop!(e.checkpoint_spare), e.state, dflash_state(e))
    push!(e.checkpoints, Checkpoint(snap, pos, e.task, isnothing(e.draft) ? Float32[] : Array(e.draft.speculator.pending), e.loops))
    log_request(
        "created context checkpoint ", length(e.checkpoints), " of ", e.max_checkpoints, " at ", pos, " tokens (",
        round(e.snapshot_bytes / 2^20; digits = 1), " MiB, ", round(1000 * (time() - t0); digits = 1), " ms)",
    )
    return nothing
end

# Keeps the state after the first `pos` tokens of `e.held` as a snapshot.
function keep!(e::Engine, pos::Integer)
    e.max_snapshots > 0 || return nothing
    i = findfirst(s -> s.pos == pos, e.saved)
    if isnothing(i)
        if !isempty(e.spare)
            snap = snapshot!(pop!(e.spare), e.state, dflash_state(e))
        elseif length(e.saved) < e.max_snapshots
            snap = snapshot(e.state, dflash_state(e))
        else
            _, j = findmin(s -> s.stamp, e.saved)
            snap = snapshot!(e.saved[j].snap, e.state, dflash_state(e))
            deleteat!(e.saved, j)
        end
        push!(e.saved, SavedState(snap, pos, 0, isnothing(e.draft) ? Float32[] : Array(e.draft.speculator.pending)))
        i = lastindex(e.saved)
    end
    e.saved[i].stamp = (e.tick += 1)
    return nothing
end

# Discards tokens from the state when it holds `nctx - 1` of them, as llama.cpp does: the
# `n_discard` tokens after the first `n_keep` of `e.held` (`n_keep` counts the tokens of the
# prompt of `n` tokens when it is negative, and the BOS token the tokenizer adds; `n_discard`
# is half of the tokens after those when it is 0), then the tokens after them move down. The
# snapshots of longer prefixes describe tokens that are gone.
function shift!(e::Engine, n::Integer, n_keep::Integer, n_discard::Integer)
    len = length(e.held)
    keep = n_keep < 0 ? n : n_keep
    e.tokenizer.add_bos && (keep += 1)
    keep = min(e.nctx - 4, keep)
    left = len - keep
    discard = clamp(iszero(n_discard) ? left ÷ 2 : n_discard, 0, max(0, left - 1))
    log_request("context shift: keeping ", keep, " tokens, discarding ", discard, " of the ", left, " after them")
    AnviLLM.shift_context!(e.state, e.model, keep, discard, len)
    deleteat!(e.held, (keep + 1):(keep + discard))
    filter!(e.saved) do s
        s.pos <= keep || (push!(e.spare, s.snap); false)
    end
    return nothing
end

# Runs `tokens` after the first `start`, with a snapshot of the state one token before the
# end: a later prompt that extends this one, or repeats it, continues from there.
function run_prompt!(e::Engine, tokens, start; on_chunk = identity)
    st, m = e.state, e.model
    n = length(tokens)
    t0 = shown = time()
    # After each chunk, ending before position `reached`: `progress!`, and a log line every
    # `PROMPT_LOG_INTERVAL` seconds.
    function chunk_done(reached)
        # The state holds the first `reached` tokens, the last of the prompt excepted (`keep!` takes that snapshot):
        # `e.held` follows it, so that a cancelled request falls back to the latest checkpoint.
        if reached < n - 1
            append!(e.held, view(tokens, (length(e.held) + 1):reached))
            e.max_checkpoints > 0 && checkpoint_due(e.checkpoints, reached, start, e.checkpoint_min_step) && make_checkpoint!(e, reached)
        end
        progress!()
        on_chunk(reached)
        now = time()
        if now - shown >= PROMPT_LOG_INTERVAL
            shown = now
            log_request("prompt: at ", reached, " of ", n, " tokens after ", seconds(now - t0), " s")
        end
        return nothing
    end
    # With a draft head, the head runs the same positions right after the state does.
    # `prefill_prompt!` takes no callback, so it gets the chunks one call each.
    function run(ts, pos)
        isnothing(e.draft) && return prefill!(st, m, ts, pos; on_chunk = (_, c) -> chunk_done(pos + last(c) - firstindex(ts) + 1))
        for c in Iterators.partition(eachindex(ts), st.pre.chunk)
            AnviLLM.prefill_prompt!(e.draft.speculator, view(ts, c), pos + first(c) - firstindex(ts))
            chunk_done(pos + last(c) - firstindex(ts) + 1)
        end
        return nothing
    end
    start < n - 1 && run(view(tokens, (start + 1):(n - 1)), start)
    append!(e.held, view(tokens, (length(e.held) + 1):(n - 1)))
    n > 1 && keep!(e, n - 1)
    run(view(tokens, n:n), n - 1)
    push!(e.held, tokens[n])
    return nothing
end

# Decodes the reply with the draft head: `consume` takes each token the speculator chooses
# and says whether the reply ends with it. Cycles are sized so that the tokens they choose
# stay within `max_tokens` and the context; a stop string or end-of-generation token can
# fall inside a cycle, and `settle!` then leaves the state as plain decoding would.
function speculate!(e::Engine, consume, tokens, spec::GenSpec; constraint = nothing)
    sp = e.draft.speculator
    n = length(tokens)
    AnviLLM.configure!(sp, spec.sampling, spec.seed)
    new = [AnviLLM.first_token!(sp, tokens; constraint)]
    consumed = 0
    done = false
    while !done
        for token in new
            consumed += 1
            if consume(token)
                done = true
                break
            end
        end
        done && break
        remaining = spec.max_tokens < 0 ? typemax(Int) : spec.max_tokens - consumed - 1
        new = AnviLLM.cycle!(sp; nmax = max(0, min(e.draft.nmax, remaining, e.nctx - 1 - sp.n)), constraint)
    end
    # Plain decoding leaves the last token chosen, an end-of-generation token included, unrun.
    len = n + consumed - 1
    AnviLLM.settle!(sp, len)
    append!(e.held, view(sp.history, (length(e.held) + 1):len))
    return nothing
end

# llama-server's slot context: `ctx` capped at the training context (`n_ctx_slot` in
# tools/server/server-context.cpp), with a warning; `ctx` when the file has no context length.
function slot_ctx(md, ctx::Integer, rope::AnviLLM.RopeScaling)
    trained = AnviLLM.rope_trained_ctx(md, rope)
    if !isnothing(trained) && ctx > trained
        @warn "the slot context ($ctx) exceeds the training context of the model ($trained) - capping"
        return trained
    end
    return ctx
end
