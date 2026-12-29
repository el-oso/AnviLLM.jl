# Policy of the engine's context checkpoints and prompt cache, as llama-server keeps them
# (`create_checkpoint`, `server_prompt_cache` in tools/server). Nothing here touches the device.

"Default `--ctx-checkpoints`: the most context checkpoints an engine keeps."
const DEFAULT_CTX_CHECKPOINTS = 32
"Default `--checkpoint-min-step`: positions between context checkpoints taken during a prompt."
const DEFAULT_CHECKPOINT_MIN_STEP = 8192
"Default `--cache-ram`, in MiB: host memory for prompts the engine is not holding."
const DEFAULT_CACHE_RAM_MIB = 8192

# Host memory, in MiB, that one loaded model's expert host tier, prompt cache and disk tier page cache may take together.
const DEFAULT_HOST_BUDGET_MIB = 16384

"""
    host_budget_error(expert_host_mib, cache_ram_mib, host_budget_mib, disk_cache_mib = 0) -> Union{Nothing, String}

The message that says the expert host tier, the prompt cache (`cache_ram_mib`) and the page cache the disk tier's reads
keep (`disk_cache_mib`) together exceed `host_budget_mib`, or that the cache is unlimited
(`cache_ram_mib` negative), which no budget bounds; `nothing` when they fit.
"""
function host_budget_error(expert_host_mib::Integer, cache_ram_mib::Integer, host_budget_mib::Integer, disk_cache_mib::Integer = 0)
    cache_ram_mib < 0 && return "cache_ram_mib = $cache_ram_mib sets no limit on the prompt cache, which host_budget_mib = $host_budget_mib (--host-budget-mib) cannot bound; set a finite --cache-ram (cache_ram_mib in the toml file)"
    total = expert_host_mib + cache_ram_mib + disk_cache_mib
    total <= host_budget_mib && return nothing
    disk = iszero(disk_cache_mib) ? "" : " and the disk tier's $disk_cache_mib MiB of page cache"
    knob = iszero(disk_cache_mib) ? "" : "; lower --expert-disk-cache-mib (expert_disk_cache_mib in the toml file) or raise --host-budget-mib"
    return "expert_host_mib = $expert_host_mib and cache_ram_mib = $cache_ram_mib$disk take $total MiB of host memory, over host_budget_mib = $host_budget_mib (--host-budget-mib)$knob"
end

"""
    disk_cache_mib(f, expert_static_mib, expert_host_mib, tiered, expert_disk_cache_mib) -> Int

MiB of page cache that the disk tier of a tiered store (`tiered`: a host tier or a calibration) of GGUF file `f` keeps:
`expert_disk_cache_mib`, or the disk tier's size when smaller, that is every expert tensor, the next-token-prediction
block's included, less the static and host tiers. 0 without tiers.
"""
function disk_cache_mib(f, expert_static_mib::Integer, expert_host_mib::Integer, tiered::Bool, expert_disk_cache_mib::Integer)
    tiered || return 0
    bytes = sum(t -> endswith(t.name, "_exps.weight") ? length(GGUFForge.raw_tensor_bytes(f, t.name)) : 0, f.tensor_infos; init = 0)
    # shortcut: the draft head's device bytes, which come out of expert_static_mib with expert_mtp, are not added back; count them if a head's share grows.
    return min(expert_disk_cache_mib, max(0, cld(bytes, 1 << 20) - expert_static_mib - expert_host_mib))
end

# llama-server's `--slot-prompt-similarity`: the held prompt serves a request that shares this
# fraction of the request's tokens, provided it shares half of its own.
const SLOT_PROMPT_SIMILARITY = 0.1f0
# A cached prompt serves a request that shares at least this fraction of the cached prompt.
const CACHE_MIN_KEEP = 0.25f0

"""
    Checkpoint

The non-rollbackable state (`snap`, in host memory) after the first `pos` tokens of the engine's
held tokens, taken during request number `task`. With a draft head, `pending` is the target's
normalized output at position `pos - 1`; `loops` is a dory2 model's loop count (0 for other models).
"""
mutable struct Checkpoint
    snap::Any
    pos::Int
    task::Int
    pending::Vector{Float32}
    parked::Bool # the prompt cache holds it too, so its memory is never reused
    loops::Int
end
Checkpoint(snap, pos, task, pending, loops) = Checkpoint(snap, pos, task, pending, false, loops)

"""
    checkpoint_due(checkpoints, reached, floor, min_step) -> Bool

Whether a prompt that has run `reached` tokens gets a checkpoint: more than `min_step` tokens past the
latest checkpoint, or past `floor` (where the prompt's own run began) when there is none.
"""
checkpoint_due(checkpoints, reached::Integer, floor::Integer, min_step::Integer) =
    reached > max(floor, isempty(checkpoints) ? 0 : last(checkpoints).pos) + min_step

"""
    make_room!(checkpoints, max, min_step, task, pos) -> evicted

Removes from `checkpoints` (ordered by position) what a new checkpoint at `pos`, made by request
`task`, displaces, and returns it, as llama-server does: when the list is nearly full, those
within `min_step` of the one before them (a request's own checkpoints stay); then the oldest
until fewer than `max` are left; and any at `pos`.
"""
function make_room!(checkpoints::Vector, max::Integer, min_step::Integer, task::Integer, pos::Integer)
    evicted = eltype(checkpoints)[]
    previous = -1
    i = firstindex(checkpoints)
    while length(checkpoints) + 1 >= max && i <= lastindex(checkpoints)
        c = checkpoints[i]
        if c.task != task && previous >= 0 && c.pos <= previous + min_step
            push!(evicted, popat!(checkpoints, i))
        else
            previous = c.pos
            i += 1
        end
    end
    while length(checkpoints) >= max
        push!(evicted, popfirst!(checkpoints))
    end
    for c in filter(c -> c.pos == pos, checkpoints)
        push!(evicted, c)
    end
    filter!(c -> c.pos != pos, checkpoints)
    return evicted
end

"""
    best_checkpoint(checkpoints, start, limit, loops = 0)

The latest checkpoint of `loops` loops with `start < pos <= limit`, or `nothing`.
"""
function best_checkpoint(checkpoints::Vector, start::Integer, limit::Integer, loops::Integer = 0)
    for c in Iterators.reverse(checkpoints)
        c.loops == loops || continue
        c.pos <= limit && return c.pos > start ? c : nothing
    end
    return nothing
end

"The length of the longest common prefix of `a` and `b`."
function shared_prefix(a, b)
    n = 0
    while n < min(length(a), length(b)) && a[n + 1] == b[n + 1]
        n += 1
    end
    return n
end

"""
    CachedPrompt

A prompt the engine is not holding: its `tokens`, the host copy of the sequence state after them
(`sequence`, and the draft head's, `draft`), its `checkpoints`, the draft head's `pending` output,
the host `bytes` it all takes and the loop count `loops` it was run with (0 for a model without loops).
"""
struct CachedPrompt
    tokens::Vector{Int32}
    sequence::Any
    draft::Any
    checkpoints::Vector{Checkpoint}
    pending::Vector{Float32}
    bytes::Int
    loops::Int
end

"""
    PromptCache(limit, limit_tokens)

Prompts parked in host memory, oldest first, as llama-server's prompt cache keeps them: at most `limit`
bytes (`0`: no limit) and, within that, about `limit_tokens` tokens.
"""
mutable struct PromptCache
    limit::Int
    limit_tokens::Int
    entries::Vector{CachedPrompt}
end
PromptCache(limit, limit_tokens) = PromptCache(limit, limit_tokens, CachedPrompt[])

cache_bytes(c::PromptCache) = sum(e -> e.bytes, c.entries; init = 0)
cache_tokens(c::PromptCache) = sum(e -> length(e.tokens), c.entries; init = 0)

"""
    keeps_held(shared, held, n) -> Bool

Whether the held prompt of `held` tokens, `shared` of which a request of `n` tokens shares, stays
in place for the request: it shares more than a tenth of the request and half of itself.
"""
keeps_held(shared, held, n) = shared / n > SLOT_PROMPT_SIMILARITY && shared / held >= 0.5f0

"""
    admit!(cache, tokens, bytes) -> Union{Nothing, String}

Makes room in `cache` for a prompt of `tokens` taking `bytes`, as llama-server does: refuses (and says
why) a prompt that a cached one already contains or that exceeds the limit; otherwise drops the cached
prompts `tokens` extends and the oldest until it fits. Returns `nothing` when the caller may add it.
"""
function admit!(c::PromptCache, tokens, bytes::Integer)
    any(e -> shared_prefix(e.tokens, tokens) == length(tokens), c.entries) && return "it is already in the cache"
    c.limit > 0 && bytes > c.limit && return "it takes $(bytes >> 20) MiB, more than the cache limit of $(c.limit >> 20) MiB"
    filter!(e -> shared_prefix(e.tokens, tokens) != length(e.tokens), c.entries)
    while c.limit > 0 && !isempty(c.entries) && cache_bytes(c) + bytes > c.limit
        popfirst!(c.entries)
    end
    return nothing
end

"""
    trim!(cache)

Drops the oldest prompts while the cache exceeds its byte limit, or its token limit (which grows to what
the byte limit holds at the cache's average bytes per token).
"""
function trim!(c::PromptCache)
    c.limit > 0 && while !isempty(c.entries) && cache_bytes(c) > c.limit
        popfirst!(c.entries)
    end
    per_token = max(1.0f0, Float32(cache_bytes(c)) / max(1, cache_tokens(c)))
    allowed = c.limit > 0 ? max(c.limit_tokens, floor(Int, c.limit / per_token)) : c.limit_tokens
    c.limit_tokens > 0 && while !isempty(c.entries) && cache_tokens(c) > allowed
        popfirst!(c.entries)
    end
    return c
end

"""
    best_cached(cache, tokens, shared, held; loops = 0, last_loop = false) -> Union{Nothing, CachedPrompt}

The cached prompt of `loops` loops that serves a request of `tokens` better than the held prompt of `held` tokens,
which shares `shared` of them: the one sharing more of the request and of itself (at least a quarter),
as llama-server picks it. Under `last_loop` none does: a request's result must not depend on earlier ones.
"""
function best_cached(c::PromptCache, tokens, shared::Integer, held::Integer; loops::Integer = 0, last_loop::Bool = false)
    last_loop && return nothing
    keep_best = held > 0 ? Float32(shared / held) : -1.0f0
    sim_best = Float32(shared / length(tokens))
    best = nothing
    for e in c.entries
        e.loops == loops || continue
        lcp = shared_prefix(e.tokens, tokens)
        keep = Float32(lcp / length(e.tokens))
        sim = Float32(lcp / length(tokens))
        keep < CACHE_MIN_KEEP && continue
        if keep_best < keep && sim_best < sim
            keep_best, sim_best, best = keep, sim, e
        end
    end
    return best
end

"""
    restore_pending!(draft, point)

Gives the draft head's speculator (`draft`, `nothing` without a head) the target's output that
`point`, a snapshot or checkpoint, holds: the head continues from it after the state is restored.
"""
restore_pending!(draft, point) = isnothing(draft) ? nothing : copyto!(draft.speculator.pending, point.pending)

# The drafter state the prompt cache saves with the target's (`AnviLLM.save_sequence`): an MTP head's model
# state or a DFlash drafter's state; `nothing` without one (a lookup alone drafts without one).
draft_state(e) = isnothing(e.draft) ? nothing : sequence_part(e.draft.state)
sequence_part(::Nothing) = nothing
sequence_part(ds::AnviLLM.DraftState) = ds.st
sequence_part(ds::AnviLLM.DFlashState) = ds

"""
    checkpoint_count(snapshot_bytes, ctx, ctx_checkpoints, min_step, cache_ram_mib) -> Int

How many context checkpoints of `snapshot_bytes` an engine with a context of `ctx` keeps: at most `ctx_checkpoints`,
at most `ctx ÷ min_step` fit in the context (any number without a minimum), and, unless `cache_ram_mib` is negative
(no limit), they fit in the `cache_ram_mib` MiB of host memory that the checkpoints and the prompt cache share.
llama-server bounds the checkpoints by their count alone; here the shared budget keeps a model with large snapshots
(gemma-4-31B takes 1.2 GiB for each) from using more host memory than the machine has.
"""
function checkpoint_count(snapshot_bytes::Integer, ctx::Integer, ctx_checkpoints::Integer, min_step::Integer, cache_ram_mib::Integer)
    iszero(snapshot_bytes) && return 0
    n = iszero(min_step) ? ctx_checkpoints : min(ctx_checkpoints, ctx ÷ min_step)
    return cache_ram_mib < 0 ? n : min(n, (cache_ram_mib << 20) ÷ snapshot_bytes)
end

"""
    cache_limit(snapshot_bytes, checkpoints, cache_ram_mib) -> Int

The bytes the prompt cache may take: what remains of the `cache_ram_mib` budget after `checkpoints` checkpoints
(`0` for no limit, with a negative budget; a budget that the checkpoints use up leaves `-1`, no cache).
"""
function cache_limit(snapshot_bytes::Integer, checkpoints::Integer, cache_ram_mib::Integer)
    cache_ram_mib < 0 && return 0
    left = (cache_ram_mib << 20) - checkpoints * snapshot_bytes
    return left > 0 ? left : -1
end
