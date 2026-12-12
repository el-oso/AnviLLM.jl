# Policy of the engine's context checkpoints and prompt cache, as llama-server keeps them
# (`create_checkpoint`, `server_prompt_cache` in tools/server). Nothing here touches the device.

"Default `--ctx-checkpoints`: the most context checkpoints an engine keeps."
const DEFAULT_CTX_CHECKPOINTS = 32
"Default `--checkpoint-min-step`: positions between context checkpoints taken during a prompt."
const DEFAULT_CHECKPOINT_MIN_STEP = 8192
"Default `--cache-ram`, in MiB: host memory for prompts the engine is not holding."
const DEFAULT_CACHE_RAM_MIB = 8192

# llama-server's `--slot-prompt-similarity`: the held prompt serves a request that shares this
# fraction of the request's tokens, provided it shares half of its own.
const SLOT_PROMPT_SIMILARITY = 0.1f0
# A cached prompt serves a request that shares at least this fraction of the cached prompt.
const CACHE_MIN_KEEP = 0.25f0

"""
    Checkpoint

The non-rollbackable state (`snap`, in host memory) after the first `pos` tokens of the engine's
held tokens, taken during request number `task`. With a draft head, `pending` is the target's
normalized output at position `pos - 1`.
"""
mutable struct Checkpoint
    snap::Any
    pos::Int
    task::Int
    pending::Vector{Float32}
    parked::Bool # the prompt cache holds it too, so its memory is never reused
end
Checkpoint(snap, pos, task, pending) = Checkpoint(snap, pos, task, pending, false)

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
    best_checkpoint(checkpoints, start, limit)

The latest checkpoint with `start < pos <= limit`, or `nothing`.
"""
function best_checkpoint(checkpoints::Vector, start::Integer, limit::Integer)
    for c in Iterators.reverse(checkpoints)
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
(`sequence`, and the draft head's, `draft`), its `checkpoints`, the draft head's `pending` output
and the host `bytes` it all takes.
"""
struct CachedPrompt
    tokens::Vector{Int32}
    sequence::Any
    draft::Any
    checkpoints::Vector{Checkpoint}
    pending::Vector{Float32}
    bytes::Int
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
    best_cached(cache, tokens, shared, held) -> Union{Nothing, CachedPrompt}

The cached prompt that serves a request of `tokens` better than the held prompt of `held` tokens,
which shares `shared` of them: the one sharing more of the request and of itself (at least a quarter),
as llama-server picks it.
"""
function best_cached(c::PromptCache, tokens, shared::Integer, held::Integer)
    keep_best = held > 0 ? Float32(shared / held) : -1.0f0
    sim_best = Float32(shared / length(tokens))
    best = nothing
    for e in c.entries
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

# The draft head's state, `nothing` without a head (a lookup alone drafts without one).
draft_state(e) = isnothing(e.draft) ? nothing : e.draft.state
