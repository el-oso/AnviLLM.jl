# Expert offload: the experts of a mixture-of-experts model stay in host memory (the GGUF's
# mapped file) and the device holds a fixed number of expert slots (`ExpertPool`), filled by use.
# At every MoE block, between the router and the experts, the experts the router chose must be
# in slots, and the experts' kernels are given slot numbers in place of expert numbers
# (`ExpertLayer`). A recorded step does this on the device: a slot table in pinned host memory
# (`Mailbox`) says where each expert is, the device looks its experts up and goes on when all are
# there, and waits only for an expert that is missing or still uploading. It also hands the ids to
# the host through a ring in the same memory; the host, serving the ring while the step runs
# (`serve_step!`), keeps the least-recently-used lists, uploads the missing experts and fills the
# table in when an upload has finished. A direct step has the host answer each break after
# reading the ids back (`run_break!`).
#
# At each break the best-ranked experts the next layer will probably choose (its router applied to this
# layer's input) start uploading at once, on the upload task (`Uploader`), while this layer
# computes; the task reports each expert's slot filled as soon as its own copies have finished. The device
# publishes the ids of a break before it computes what does not depend on the experts (the shared
# expert), so the uploads of missing experts start while it does.
#
# A prompt chunk (more than `COLS_MAX` positions) uses most experts of every layer, more than the
# pool holds, so evicting by recency would upload every expert again for each chunk. It keeps the
# most used experts resident instead and streams the rest through a scratch ring (`claim_chunk!`).

# --- Backend operations ------------------------------------------------------------------

# Pinned host memory: a vector of `n` `T`s that device copies read or write directly.
function host_alloc end   # host_alloc(backend, T, n, coherent = false)
# Starts a copy of `nbytes` bytes from host memory `src` to byte offset `offset` of device
# array `dst`, on the calling task's stream.
function copy_to_device_async! end
# Starts a copy of `nbytes` bytes of device array `src` to host memory `dst`, on the calling
# task's stream.
function copy_to_host_async! end
# Waits for the calling task's stream.
function stream_sync! end
# Whether the calling task's stream has finished its work; throws if the stream failed.
function stream_done end
# An event that completes when the work queued on the calling task's stream before `event_record!` has.
# `event_done` is whether it has (throws if the stream failed).
function event_create end
function event_record! end
function event_done end
function event_destroy! end
# Frees a vector `host_alloc` returned.
function host_free end
# Gives the calling task a stream that shares no hardware queue with the streams of other tasks, and returns it for
# `release_upload_stream!`. The upload task needs one: a recorded step waits on the device for its uploads, and work
# queued behind that step on a shared queue never runs. The default keeps the task's stream and returns `nothing`,
# which is right only for a backend whose streams never share a hardware queue.
function upload_stream! end
upload_stream!(backend) = nothing
function release_upload_stream! end
release_upload_stream!(backend, ::Nothing) = nothing
# Makes `nbytes` bytes of pageable host memory at `ptr` (a mapped file) readable by device copies in
# place, without a bounce through a staging buffer; `host_unregister!` undoes it.
function host_register! end
function host_unregister! end
# Starts recording the launches the calling task makes into a graph; ends the recording and
# returns the executable graph (`old` updated in place where the backend can, else a new
# one); stops a recording without keeping it.
function capture_begin! end
function capture_end! end
function capture_abort! end

offload_backend_error(backend) = throw(ArgumentError(lazy"expert offload needs a backend with pinned host memory and recorded launches (AMDGPU); $backend has none"))
host_alloc(backend::KernelAbstractions.Backend, ::Type, n, coherent::Bool = false) = offload_backend_error(backend)
host_free(backend::KernelAbstractions.Backend, v) = offload_backend_error(backend)

# The host ranges registered for device copies, with the number of offloads using each: a range is
# registered once however many models map the same file, and unregistered when the last releases it.
const REGISTERED = Dict{Ptr{UInt8}, Int}()
const REGISTERED_LOCK = ReentrantLock()

function register_range!(backend, ptr::Ptr{UInt8}, nbytes::Integer)
    lock(REGISTERED_LOCK) do
        n = get(REGISTERED, ptr, 0)
        iszero(n) && host_register!(backend, ptr, nbytes)
        REGISTERED[ptr] = n + 1
    end
    return nothing
end

function unregister_range!(backend, ptr::Ptr{UInt8})
    lock(REGISTERED_LOCK) do
        n = REGISTERED[ptr]
        n == 1 ? (host_unregister!(backend, ptr); delete!(REGISTERED, ptr)) : (REGISTERED[ptr] = n - 1)
    end
    return nothing
end

# --- Slots -------------------------------------------------------------------------------

abstract type OffloadHost end

"""
    ExpertPool

`nslots` slots of device memory, each holding one expert of the layers that share the pool
(the same formats and sizes): `gu` its gate and up matrices, `down` its down matrix. The
slots form a list from least to most recently used (`head` to `tail`); a slot is not
evicted while it holds an expert the current break asked for (`stamp`) or is still being
filled (`pending`: 1 until the upload task reports it done). While steps run on the device, a slot whose
expert was dropped from the table may still be read by the layer the device is in: it waits in
`limbo` (with the number of the break that may read it, `pending` 1) until the device reports
that break done, and then goes to the least recently used end, empty.

A prompt chunk of more than `COLS_MAX` positions does not go through the list: it ranks the slots
by the use counts of their experts (`rank`, least used first). The first `nscratch` of them form the
scratch ring (`ring` the last one handed out): experts the chunk does not keep are uploaded
there, over one another. The others are resident: an expert takes the slot of the next least used
one (`cursor` in `rank`) only when it is used more than the expert there.

After the `nslots` slots of the list come `nstatic` slots that hold one expert each for good: they are filled when the
offload is made and are in no list, so no eviction, ranking or chunk logic touches them. The slot after them is a spare
the device never looks up (`prime_pools!`).

`last_key[s]` is the expert slot `s` held when it was last emptied, until the slot is filled again (-1: none), for the
causes of misses (`OffloadStats`).
"""
mutable struct ExpertPool{G, D}
    gu::G
    down::D
    gu_bytes::Int
    down_bytes::Int
    nslots::Int
    key_of::Vector{Int32}
    prev::Vector{Int32}
    next::Vector{Int32}
    head::Int32
    tail::Int32
    stamp::Vector{Int}
    pending::Vector{Int8}
    prefetched::Vector{Bool}
    rank::Vector{Int32}
    nscratch::Int
    cursor::Int
    ring::Int
    limbo::Vector{Tuple{Int32, Int32}}
    nstatic::Int
    last_key::Vector{Int32}
end

function ExpertPool(gu, down, gu_bytes, down_bytes, nslots, nscratch; nstatic::Integer = 0)
    nslots >= 1 || throw(ArgumentError("an expert pool needs at least one slot"))
    nscratch < nslots || throw(ArgumentError("an expert pool needs more slots than its scratch ring"))
    prev = Int32.(0:(nslots - 1))
    next = Int32.(2:(nslots + 1))
    next[end] = 0
    return ExpertPool(
        gu, down, Int(gu_bytes), Int(down_bytes), Int(nslots), fill(Int32(-1), nslots), prev, next, Int32(1), Int32(nslots),
        zeros(Int, nslots), zeros(Int8, nslots), fill(false, nslots), Int32.(1:nslots), Int(nscratch), nscratch + 1, 0, Tuple{Int32, Int32}[], Int(nstatic), fill(Int32(-1), nslots),
    )
end

free_arrays!(p::ExpertPool) = (free_arrays!(p.gu); free_arrays!(p.down))

# Moves slot `s` to the most recently used end.
function touch!(p::ExpertPool, s::Integer)
    p.tail == s && return nothing
    a, b = p.prev[s], p.next[s]
    iszero(a) ? (p.head = b) : (p.next[a] = b)
    p.prev[b] = a
    p.prev[s] = p.tail
    p.next[s] = 0
    p.next[p.tail] = s
    p.tail = s
    return nothing
end

# Moves slot `s` to the least recently used end.
function cool!(p::ExpertPool, s::Integer)
    p.head == s && return nothing
    a, b = p.prev[s], p.next[s]
    p.next[a] = b
    iszero(b) ? (p.tail = a) : (p.prev[b] = a)
    p.prev[s] = 0
    p.next[s] = p.head
    p.prev[p.head] = s
    p.head = s
    return nothing
end

# --- Layers ------------------------------------------------------------------------------

"""
    ExpertLayer

What `MoE` holds when its experts are offloaded: the layer's place in the model, its pool,
and where each expert's bytes are in host memory (`gate`, `up`, `down`: the file's tensors
of all experts, `*_len` bytes per expert). `router`, `prenorm`, `escale` and `bias` are the router
of the layer, the norm weight of its input, its expert scale and the bias of its sigmoid scores (each `nothing` where the
model has none); those of the following layer (`next_*`, set by
`link_layers!` when `has_next`) predict which experts it will choose, the `npred` best of its router,
for each position of a break that the mailbox entry has room for (`predicted_positions`).
"""
mutable struct ExpertLayer{P <: ExpertPool, R, V, S, B, A <: AbstractVector{UInt8}}
    off::OffloadHost
    index::Int
    base::Int
    pool::P
    gate::A
    up::A
    down::A
    gate_len::Int
    up_len::Int
    down_len::Int
    router::R
    prenorm::V
    escale::S
    bias::B
    npred::Int
    has_next::Bool
    next_router::R
    next_prenorm::V
    next_escale::S
    next_bias::B
    function ExpertLayer(off, index, base, pool::P, gate::A, up::A, down::A, gate_len, up_len, down_len, router::R, prenorm::V, escale::S, bias::B, npred) where {P, A, R, V, S, B}
        return new{P, R, V, S, B, A}(off, index, base, pool, gate, up, down, gate_len, up_len, down_len, router, prenorm, escale, bias, npred, false)
    end
end

# --- Uploads -----------------------------------------------------------------------------

# One expert's upload into `slot` of `pool`: `gate`, `up` and `down` are its bytes in host memory,
# `key` the expert's index in the slot table. `staging` is the number of the staging buffer (`DiskReader`) the
# bytes are in, which the copies' event releases, or 0. `t_submit` is when the expert was requested and `t_handoff` when
# its bytes were ready in host memory (`time_ns`), `pread_ns` the time its read from the disk tier took (0: none).
struct UploadRequest{P}
    pool::P
    slot::Int
    key::Int
    gate::Ptr{UInt8}
    up::Ptr{UInt8}
    src_down::Ptr{UInt8}
    gate_len::Int
    up_len::Int
    down_len::Int
    demand::Bool
    staging::Int
    t_submit::Int
    t_handoff::Int
    pread_ns::Int
end
function UploadRequest(pool, slot, key, gate, up, src_down, gate_len, up_len, down_len, demand)
    t = Int(time_ns())
    return UploadRequest(pool, slot, key, gate, up, src_down, gate_len, up_len, down_len, demand, 0, t, t, 0)
end

# The slot table: `tab[key + 1]` is the 0-based slot holding expert `key` once its upload has finished,
# else -1; the device reads it in place. It lives in host memory so that the host is its only
# writer and an entry is set by a plain store after the upload completes; a device-memory copy
# would need its own queued copy ordered after each upload, for at most one PCIe read per lookup.
table_set!(tab::Vector{Int32}, key::Integer, v::Int32) = Core.Intrinsics.atomic_pointerset(Ptr{Int32}(pointer(tab, key + 1)), v, :release)
table_get(tab::Vector{Int32}, key::Integer) = Core.Intrinsics.atomic_pointerref(Ptr{Int32}(pointer(tab, key + 1)), :acquire)

# Whether the upload filling slot `s` of `pool` is still under way.
slot_pending(pool::ExpertPool, s::Integer) = !iszero(Core.Intrinsics.atomic_pointerref(Ptr{Int8}(pointer(pool.pending, s)), :acquire))

# The upload task's report that the expert `key` is in slot `s` of `pool`: the slot table says so,
# then the slot is no longer pending.
function finish_slot!(tab::Vector{Int32}, pool::ExpertPool, s::Integer, key::Integer)
    s > pool.nslots && return nothing
    table_set!(tab, key, Int32(s - 1))
    Core.Intrinsics.atomic_pointerset(Ptr{Int8}(pointer(pool.pending, s)), Int8(0), :release)
    return nothing
end

# The most uploads under way at once: each holds an event until its copies have finished.
const MAX_INFLIGHT = 8

# The most uploads under way when one fetched ahead is started. A demanded upload goes behind the
# copies already queued on the stream, so those fetched ahead are kept shallow.
const AHEAD_INFLIGHT = 2

# Longest the host waits for uploads, in nanoseconds; shorter than the time a device waits for
# the host's answer (`MAIL_SPINS`), so that a stalled upload is reported by the host first.
const WAIT_NS = 15 * 10^9

# A read from the disk tier of expert `key`, `demand`ed or fetched ahead: the time it waited for the reader and a staging
# buffer (`queue_ns`), the time its `pread`s took, and the time from then until its upload had finished; `total_ns`
# from its request to then.
const DiskReadTimes = @NamedTuple{key::Int, demand::Bool, queue_ns::Int, pread_ns::Int, upload_ns::Int, total_ns::Int}

# The most `DiskReadTimes` records kept between resets of the statistics (48 MiB of them); the upload task fails at the
# next read past it.
const DISK_READS_MAX = 1 << 20

# The upload task's requests: `hi` for experts a break waits for, `lo` for those fetched ahead. The upload task also
# keeps, under `lock`, the time from each expert's bytes being ready in host memory to its upload finishing, summed in
# `lat_ns[MISS_HOST or MISS_DISK, 1 (fetched ahead) or 2 (demanded)]`, and, when the offload traces (`reads` is not
# `nothing`), the times of each read from the disk tier (`DiskReadTimes`).
mutable struct Uploader
    lock::ReentrantLock
    cond::Threads.Condition
    hi::Vector{Any}
    lo::Vector{Any}
    closed::Bool
    queued::Threads.Atomic{Int}
    outstanding::Threads.Atomic{Int}
    task::Task
    tab::Vector{Int32}
    reader::Any
    lat_ns::Matrix{Int}
    reads::Union{Nothing, Vector{DiskReadTimes}}
end

take_queued!(u::Uploader, q) = (Threads.atomic_sub!(u.queued, 1); popfirst!(q))

# Nanoseconds the upload task polls for a request before it sleeps.
const SPIN_NS = 2_000_000

# The next request, the demanded ones first, those fetched ahead only when `ahead` is true: `nothing` when
# none is waiting and `may_block` is false, `:closed` once none is waiting and the uploader is closed.
function next_request!(u::Uploader, may_block::Bool, ahead::Bool)
    if may_block
        t0 = time_ns()
        while iszero(u.queued[]) && !u.closed && time_ns() - t0 < SPIN_NS
            GC.safepoint()
        end
    end
    lock(u.lock)
    return try
        while true
            isempty(u.hi) || return take_queued!(u, u.hi)
            ahead && !isempty(u.lo) && return take_queued!(u, u.lo)
            may_block || return nothing
            u.closed && return :closed
            wait(u.cond)
        end
    finally
        unlock(u.lock)
    end
end

# The upload task's progress: requests whose copies it has started (`issued`), those whose
# experts it has reported filled (`finished`), and when the last of them was reported or the oldest
# unreported one started (`t`, from `time_ns`).
mutable struct UploadProgress
    issued::Int
    finished::Int
    t::Int
end

# Reports filled the slots of the oldest started uploads whose events have completed.
function finish_done!(u::Uploader, backend, events, inflight, p::UploadProgress)
    while p.finished < p.issued && event_done(backend, events[p.finished % MAX_INFLIGHT + 1])
        pool, s, key, stg, demand, t_submit, t_handoff, pread_ns = popfirst!(inflight)
        p.t = time_ns()
        # Counted before the slot is reported filled, so that a full trace fails the task before a break can go on.
        key >= 0 && note_latency!(u, key, stg > 0, demand, t_submit, t_handoff, pread_ns, Int(p.t))
        finish_slot!(u.tab, pool, s, key)
        stg > 0 && release_staging!(u.reader, stg)
        Threads.atomic_sub!(u.outstanding, 1)
        p.finished += 1
    end
    return nothing
end

# Counts the times of the upload of expert `key` that finished at `done`: its bytes came from the disk tier (`disk`) or
# host memory.
function note_latency!(u::Uploader, key::Integer, disk::Bool, demand::Bool, t_submit::Integer, t_handoff::Integer, pread_ns::Integer, done::Integer)
    lock(u.lock)
    try
        u.lat_ns[disk ? MISS_DISK : MISS_HOST, demand ? 2 : 1] += done - t_handoff
        if disk && !isnothing(u.reads)
            length(u.reads) < DISK_READS_MAX ||
                throw(ErrorException(lazy"the trace of disk-tier reads holds $DISK_READS_MAX records: reset the offload's statistics more often, or load without trace_experts"))
            push!(u.reads, (; key = Int(key), demand, queue_ns = t_handoff - t_submit - pread_ns, pread_ns = Int(pread_ns), upload_ns = done - t_handoff, total_ns = done - t_submit))
        end
    finally
        unlock(u.lock)
    end
    return nothing
end

# Throws when the oldest started upload has not finished in `WAIT_NS`.
check_upload_progress(p::UploadProgress) =
    time_ns() - p.t > WAIT_NS && throw(ErrorException("the upload stream did not finish in $(WAIT_NS ÷ 10^9) s"))

# Copies each request's expert bytes from host memory to the device on this task's own stream, and
# reports each slot filled as soon as the copies of its expert have finished (an event recorded after
# them). The source ranges are registered with the backend (`host_register!`), so the copies read
# them in place. The events are destroyed when the task ends having finished every upload; after a
# failure they are left alone, since copies recorded before them may still be running.
function upload_loop(u::Uploader, backend)
    stream = upload_stream!(backend)
    events = [event_create(backend) for _ in 1:MAX_INFLIGHT]
    inflight = Tuple{Any, Int, Int, Int, Bool, Int, Int, Int}[]
    p = UploadProgress(0, 0, time_ns())
    while true
        finish_done!(u, backend, events, inflight, p)
        if p.issued - p.finished >= MAX_INFLIGHT
            check_upload_progress(p)
            GC.safepoint()
            continue
        end
        r = next_request!(u, p.issued == p.finished, p.issued - p.finished < AHEAD_INFLIGHT)
        if isnothing(r)
            check_upload_progress(p)
            GC.safepoint()
            continue
        end
        r === :closed && break
        pool = r.pool
        gu0 = (r.slot - 1) * pool.gu_bytes
        down0 = (r.slot - 1) * pool.down_bytes
        r.gate_len > 0 && copy_to_device_async!(pool.gu, gu0, r.gate, r.gate_len)
        r.up_len > 0 && copy_to_device_async!(pool.gu, gu0 + r.gate_len, r.up, r.up_len)
        copy_to_device_async!(pool.down, down0, r.src_down, r.down_len)
        event_record!(backend, events[p.issued % MAX_INFLIGHT + 1])
        p.issued == p.finished && (p.t = time_ns())
        p.issued += 1
        push!(inflight, (pool, r.slot, r.key, r.staging, r.demand, r.t_submit, r.t_handoff, r.pread_ns))
    end
    foreach(ev -> event_destroy!(backend, ev), events)
    release_upload_stream!(backend, stream)
    return nothing
end

function Uploader(backend, tab::Vector{Int32}; store = nothing, trace::Bool = false)
    Threads.nthreads() >= 2 ||
        throw(ArgumentError("expert offload uploads on a second thread: start Julia with at least 2 threads (-t 2)"))
    lck = ReentrantLock()
    u = Uploader(lck, Threads.Condition(lck), Any[], Any[], false, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), current_task(), tab, nothing, zeros(Int, 2, 2), trace ? DiskReadTimes[] : nothing)
    u.task = spawn_on_device(() -> upload_loop(u, backend), backend)
    isnothing(store) || (u.reader = DiskReader(u, store))
    return u
end

# Queues an upload; a demanded one goes ahead of those fetched ahead.
function submit!(u::Uploader, r::UploadRequest, demand::Bool)
    Threads.atomic_add!(u.outstanding, 1)
    enqueue!(u, r, demand)
    return nothing
end

# Queues a request that is already counted as outstanding.
function enqueue!(u::Uploader, r::UploadRequest, demand::Bool)
    Threads.atomic_add!(u.queued, 1)
    lock(u.lock) do
        push!(demand ? u.hi : u.lo, r)
        notify(u.cond)
    end
    return nothing
end

# --- Reads of disk-tier experts ------------------------------------------------------------

# One disk-tier expert's upload into `slot` of `pool`, its bytes still in the file (`src`, a `DiskSrc`), requested at
# `t_submit` (`time_ns`).
struct ReadRequest{P}
    pool::P
    slot::Int
    key::Int
    src::Any
    gate_len::Int
    up_len::Int
    down_len::Int
    demand::Bool
    t_submit::Int
end

# The task that reads disk-tier experts into the store's staging buffers and hands each to the uploader
# as an `UploadRequest`, so that the uploader never waits for the disk. `hi` and `lo` are its requests as the
# uploader's, `free` the numbers of the staging buffers not in use: one returns when the copies that read it have
# finished (`release_staging!`), and only then is it read into again.
mutable struct DiskReader
    lock::ReentrantLock
    cond::Threads.Condition
    hi::Vector{Any}
    lo::Vector{Any}
    free::Vector{Int}
    closed::Bool
    store::Any
    task::Task
end

function DiskReader(u::Uploader, store)
    lck = ReentrantLock()
    rd = DiskReader(lck, Threads.Condition(lck), Any[], Any[], collect(1:length(store.staging)), false, store, current_task())
    rd.task = Threads.@spawn read_loop(rd, u)
    return rd
end

# The next request, the demanded ones first; `:closed` once none is waiting and the reader is closed.
function next_read!(rd::DiskReader)
    lock(rd.lock)
    return try
        while true
            isempty(rd.hi) || return popfirst!(rd.hi)
            isempty(rd.lo) || return popfirst!(rd.lo)
            rd.closed && return :closed
            wait(rd.cond)
        end
    finally
        unlock(rd.lock)
    end
end

# Takes a free staging buffer, waiting for one.
function take_staging!(rd::DiskReader)
    lock(rd.lock)
    return try
        while isempty(rd.free)
            wait(rd.cond)
        end
        popfirst!(rd.free)
    finally
        unlock(rd.lock)
    end
end

function release_staging!(rd::DiskReader, i::Integer)
    lock(rd.lock) do
        push!(rd.free, Int(i))
        notify(rd.cond)
    end
    return nothing
end

function read_loop(rd::DiskReader, u::Uploader)
    store = rd.store
    while true
        r = next_read!(rd)
        r === :closed && break
        i = take_staging!(rd)
        buf = store.staging[i]
        t0 = time_ns()
        read_expert!(store, r.src, r.gate_len, r.up_len, r.down_len, buf)
        check_read_bf16(store, r, buf)
        handoff = time_ns()
        p = pointer(buf)
        r_up = UploadRequest(r.pool, r.slot, r.key, p, p + r.gate_len, p + r.gate_len + r.up_len, r.gate_len, r.up_len, r.down_len, r.demand, i, r.t_submit, Int(handoff), Int(handoff - t0))
        enqueue!(u, r_up, r.demand)
    end
    return nothing
end

# Checks the disk-tier expert that request `r` (its `key`, `gate_len`, `up_len`, `down_len`) read into `buf`, each part
# with `check_expert_bf16`.
function check_read_bf16(store, r, buf)
    l, e = divrem(r.key, size(store.tier, 2))
    GC.@preserve buf for (i, at, n) in ((1, 0, r.gate_len), (2, r.gate_len, r.up_len), (3, r.gate_len + r.up_len, r.down_len))
        n > 0 && check_expert_bf16(store.bf16, l + 1, i, e, pointer(buf) + at, n)
    end
    return nothing
end

# Queues the read of a disk-tier expert, counted as an outstanding upload.
function submit_read!(u::Uploader, r::ReadRequest, demand::Bool)
    rd = u.reader
    Threads.atomic_add!(u.outstanding, 1)
    lock(rd.lock) do
        push!(demand ? rd.hi : rd.lo, r)
        notify(rd.cond)
    end
    return nothing
end

# Moves the queued read into `slot` of `pool`, if one is waiting among those fetched ahead, to the demanded ones.
function promote_read!(rd::DiskReader, pool, slot::Integer)
    lock(rd.lock) do
        i = findfirst(r -> r.pool === pool && r.slot == slot, rd.lo)
        isnothing(i) || push!(rd.hi, popat!(rd.lo, i))
    end
    return nothing
end

# Throws the error of a failed upload or read task.
function check_tasks(u::Uploader)
    istaskfailed(u.task) && fetch(u.task)
    rd = u.reader
    !isnothing(rd) && istaskfailed(rd.task) && fetch(rd.task)
    return nothing
end

# Moves the queued upload into `slot` of `pool`, if one is waiting among those fetched ahead, to
# the demanded ones.
function promote!(u::Uploader, pool, slot::Integer)
    lock(u.lock) do
        i = findfirst(r -> r.pool === pool && r.slot == slot, u.lo)
        isnothing(i) || push!(u.hi, popat!(u.lo, i))
    end
    isnothing(u.reader) || promote_read!(u.reader, pool, slot)
    return nothing
end

# Waits until `done()` holds, which the upload task must be alive to bring about; throws when the
# upload or read task failed (unless `check` is false) or `WAIT_NS` passed.
function wait_until(done, u::Uploader, what; check::Bool = true)
    t0 = time_ns()
    while !done()
        check && check_tasks(u)
        if time_ns() - t0 > WAIT_NS
            state = istaskdone(u.task) ? "ended" : "not ended"
            throw(ErrorException(lazy"timed out waiting for $what ($(u.outstanding[]) uploads outstanding, $(u.queued[]) queued, the upload task has $state)"))
        end
        yield()
    end
    return nothing
end

# Waits until every upload requested so far has finished.
wait_idle!(u::Uploader) = wait_until(() -> u.outstanding[] <= 0, u, "the uploads of experts")

# Finishes the queued reads and uploads, the task's copies under way included, and ends the tasks.
function close_uploader!(u::Uploader)
    rd = u.reader
    try
        if !isnothing(rd)
            lock(rd.lock) do
                rd.closed = true
                notify(rd.cond)
            end
            istaskdone(rd.task) || wait_until(() -> istaskdone(rd.task), u, "the read task to end"; check = false)
        end
    finally
        lock(u.lock) do
            u.closed = true
            notify(u.cond)
        end
        istaskdone(u.task) || wait_until(() -> istaskdone(u.task), u, "the upload task to end"; check = false)
    end
    return nothing
end

# --- The offload of one model ------------------------------------------------------------

mutable struct OffloadStats
    demand_hits::Int
    demand_misses::Int
    prefetch_issued::Int
    prefetch_used::Int
    predicted::Int
    predicted_right::Int
    breaks::Int
    wait_ns::Int
    break_ns::Int
    sync_ns::Int
    streamed::Int
    prefetch_requested::Int
    prefetch_dropped::Int
    static_hits::Int
    host_misses::Int
    disk_reads::Int
    demand_host::Int
    demand_disk::Int
    miss_layer::Matrix{Int}   # layers × (MISS_HOST, MISS_DISK)
    miss_cause::Matrix{Int}   # layers × (MISS_COLD … MISS_UNKNOWN_PRED)
    late_prefetch::Int
    reread::Int
    idle_waits::Int
    idle_ns::Int
    wait_layer_ns::Vector{Int}
end
OffloadStats(nlayers::Integer) = OffloadStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, zeros(Int, nlayers, 2), zeros(Int, nlayers, 6), 0, 0, 0, 0, zeros(Int, nlayers))

# Columns of `miss_layer`: where a demanded upload reads its expert from.
const MISS_HOST, MISS_DISK = 1, 2

# Columns of `miss_cause`, the first that holds for a demanded upload: the expert was never in a slot (`COLD`); the
# prediction the break's layer had, made for a step of one position, named it (`PRED_SKIPPED`); its slot was last emptied
# by `take_slot!` or `refill!` and next filled by a prefetch (`PREFETCH`) or not (`LRU`); it was evicted by a prompt
# chunk and the layer had a prediction that did not name it (`UNPREDICTED`) or had none (`UNKNOWN_PRED`).
const MISS_COLD, MISS_PRED_SKIPPED, MISS_PREFETCH, MISS_LRU, MISS_UNPREDICTED, MISS_UNKNOWN_PRED = 1, 2, 3, 4, 5, 6

# How an expert last left its slot (`ExpertOffload`'s `gone`): never, emptied by `take_slot!` or `refill!`, that slot
# then filled by a prefetch, or evicted by a prompt chunk.
const GONE_NEVER, GONE_LRU, GONE_PREFETCH, GONE_CHUNK = Int8(0), Int8(1), Int8(2), Int8(3)

"""
    ExpertOffload

The device slots and the host side of one model's expert offload: `pools` (layers whose
experts have the same formats share one), `layers` in model order, `slot_of[key + 1]` the
slot holding expert `key % E` of layer `key ÷ E` (`0` if none). `epoch` counts breaks;
`prev_pred` holds the experts last predicted, for layer `predicted_for` (`-1`: none). With `trace` a
vector, every demanded `key` is appended to it. `spin_limit` is the number of polls after which
a device gives up waiting for an expert. `fault`, when not `nothing`, is called as
`fault(:serve, break_number)` as the host starts to serve a break of a recorded step and
`fault(:before_ack, break_number)` before it requests the experts that break found missing, to test
recovery. `busy` is 1 while a step runs: steps of one model do not run concurrently. `uses[key + 1]`
counts the positions routed to the expert `key` (halved at each prompt chunk), which decides which
experts a prompt chunk keeps resident (`ExpertPool`). `live` is true while the host serves the breaks of a
recorded step, `recording` while one is recorded, `recorded_breaks` the number of breaks recorded so far,
`marked` whether a kernel has read the pools' arrays since a copy last was made into them
(`prime_pools!`), `wait_base` the device's time in lookups when the statistics were last reset, `owner` the task that ran
the last step, and `registered` the host ranges of the experts' tensors registered for device copies (`host_register!`).
`gone[key + 1]` tells how expert `key` last left its slot (`GONE_NEVER`, ...), `was_read[key + 1]` whether it was ever read
from the disk tier, and `positions` is the number of positions of the break being served; these outlive the statistics.
"""
mutable struct ExpertOffload <: OffloadHost
    pools::Vector{ExpertPool}
    layers::Vector{ExpertLayer}
    slot_of::Vector{Int32}
    E::Int
    k::Int
    epoch::Int
    uploader::Uploader
    hids::Vector{Int32}
    hpred::Vector{Int32}
    hsids::Vector{Int32}
    he2s::Vector{Int32}
    predicted_for::Int
    prev_pred::Vector{Int32}
    mail::Any
    served::Int
    recording::Bool
    stats::OffloadStats
    trace::Union{Nothing, Vector{Int32}}
    prefetch::Int
    waiting::Vector{Any}
    spin_limit::Int
    fault::Any
    busy::Threads.Atomic{Int}
    freed::Bool
    backend::Any
    uses::Vector{Int32}
    tally::Vector{Int32}
    misses::Vector{Int32}
    live::Bool
    recorded_breaks::Int
    wait_base::Int
    marked::Bool
    owner::Any
    registered::Vector{Ptr{UInt8}}
    store::Any
    plan::Any   # `(blocks, layers, ntrunk, predict)` as `build_offload` returns it, for the layers added later
    heads::Vector{ExpertLayer}   # the layers of draft heads, which a model's recorded steps do not run
    gone::Vector{Int8}
    was_read::Vector{Bool}
    positions::Int
end

# Ends the upload task after its queued uploads and frees what the offload holds on the host and
# the device (the pools' arrays once: `seen` lists those a walk of the model has freed).
function release_offload!(o::ExpertOffload, seen = IdSet{Any}())
    o.freed && return nothing
    o.freed = true
    try
        close_uploader!(o.uploader)
    finally
        KernelAbstractions.synchronize(o.backend)
        for p in o.pools, a in (p.gu, p.down)
            a in seen && continue
            push!(seen, a)
            free_arrays!(a)
        end
        foreach(p -> unregister_range!(o.backend, p), o.registered)
        foreach(v -> host_free(o.backend, v), (o.hids, o.hpred, o.hsids, o.he2s, o.mail.host, o.mail.tab))
        free_arrays!(o.mail.ctr)
        isnothing(o.store) || close_store!(o.store)
    end
    return nothing
end

# The least recently used slot of `pool` that holds no expert asked for since break `epoch` and is
# not being filled, or 0; and whether a slot was passed over because it is being filled.
function victim(pool::ExpertPool, epoch)
    filling = false
    v = pool.head
    while !iszero(v)
        if pool.stamp[v] != epoch
            slot_pending(pool, v) || return v, filling
            filling |= pool.key_of[v] >= 0
        end
        v = pool.next[v]
    end
    return Int32(0), filling
end

# The pool slot of expert `e` of `layer`, or 0 when none can be had now (while the device runs: a
# prefetch with no empty slot, a demanded expert the device has already gone past). When no slot
# holds the expert, a slot is taken (`take_slot!`) and an upload requested. A demanded expert whose
# slot is still being filled is added to the uploads a direct break waits for (`wait_slots!`).
function acquire!(layer::ExpertLayer, e::Integer, demand::Bool)
    off = layer.off::ExpertOffload
    pool = layer.pool
    0 <= e < off.E || throw(ArgumentError(lazy"the device chose expert $e of 0:$(off.E - 1)"))
    key = layer.base + Int(e)
    s = off.slot_of[key + 1]
    if s > 0
        hit!(off, pool, s, demand)
        return s
    end
    demand ? (off.stats.demand_misses += 1) : (off.stats.prefetch_requested += 1)
    v = take_slot!(off, pool, demand)
    if iszero(v)
        demand || (off.stats.prefetch_dropped += 1)
        return v
    end
    demand || (off.stats.prefetch_issued += 1)
    return fill_slot!(off, layer, e, v, demand, true)
end

# The slot an expert to be uploaded goes to, or 0. While the device runs, an expert is never
# evicted from under it (`drop!`), and a prefetch takes only an empty slot, so that it never has
# to wait for the device. A prefetch never waits for uploads either: with every slot asked for by
# the current break or being filled, it gets none.
function take_slot!(off::ExpertOffload, pool::ExpertPool, demand::Bool)
    v, filling = victim(pool, off.epoch)
    if iszero(v) && filling
        demand || return v
        t = time_ns()
        wait_idle!(off.uploader)
        off.stats.idle_waits += 1
        off.stats.idle_ns += time_ns() - t
        v, filling = victim(pool, off.epoch)
    end
    if iszero(v)
        demand || return v
        throw(ArgumentError(lazy"the expert cache holds $(pool.nslots) slots, too few for the experts one step needs"))
    end
    (!off.live || pool.key_of[v] < 0) && return v
    demand || return Int32(0)
    return drop!(off, pool, v) ? v : Int32(0)
end

# Marks slot `v` of `pool` empty: its expert leaves the slot table and the host's maps, and is noted as emptied by
# `take_slot!` or `refill!` (`fill_slot!` and `claim_chunk!` refine that).
function empty_slot!(off::ExpertOffload, pool::ExpertPool, v::Integer)
    old = pool.key_of[v]
    table_set!(off.mail.tab, old, Int32(-1))
    off.slot_of[old + 1] = 0
    pool.key_of[v] = -1
    off.gone[old + 1] = GONE_LRU
    pool.last_key[v] = old
    return nothing
end

# The break the device published last, read after a fence that orders it after the host's earlier
# stores to the slot table: a device that read the table before one of them has published a break
# by now (the device's side is described with the mailbox, below).
function published_break(off::ExpertOffload)
    Threads.atomic_fence()
    return host_flag(off.mail, MAIL_SEQ)
end

# Empties slot `v` of `pool` while the device runs. Whether it may be filled at once: that holds
# if the device has published no break after the one being served, since its lookup of
# that break reads only the experts the break asked for, none of which is `v`'s (`stamp`), and
# nothing later has been looked up. Otherwise the device may have looked `v`'s expert up already,
# and the slot waits in `limbo` for the break that was published to be done.
function drop!(off::ExpertOffload, pool::ExpertPool, v::Integer)
    empty_slot!(off, pool, v)
    published = published_break(off)
    published == off.served % Int32 && return true
    pool.pending[v] = 1
    push!(pool.limbo, (Int32(v), published))
    return false
end

# Slots to keep empty at the head of each pool's list while the device runs, for the prefetches
# and the demanded experts of the next break.
const RESERVE = 24

# Empties the least recently used slots of `pool` not used by the break being served, until
# `RESERVE` slots at the head of its list are empty or waiting to be. They go to `limbo` with the
# break the device has published once they are all out of the table.
function refill!(off::ExpertOffload, pool::ExpertPool)
    have = 0
    first = length(pool.limbo) + 1
    v = pool.head
    while !iszero(v) && have < RESERVE
        if pool.key_of[v] < 0
            have += 1
        elseif pool.stamp[v] != off.epoch && !slot_pending(pool, v)
            empty_slot!(off, pool, v)
            pool.pending[v] = 1
            push!(pool.limbo, (Int32(v), Int32(0)))
            have += 1
        end
        v = pool.next[v]
    end
    length(pool.limbo) < first && return nothing
    published = published_break(off)
    for i in first:length(pool.limbo)
        pool.limbo[i] = (pool.limbo[i][1], published)
    end
    return nothing
end

# Returns to the pools' lists the slots whose experts the device is done with: those of breaks up
# to the one it reports finished, or all of them if the device is idle.
function reclaim!(off::ExpertOffload, idle::Bool)
    done = idle ? Int32(0) : host_flag(off.mail, MAIL_DONE)
    for pool in off.pools
        lim = pool.limbo
        n = 0
        while n < length(lim) && (idle || done - lim[n + 1][2] >= 0)
            v = lim[n + 1][1]
            pool.pending[v] = 0
            cool!(pool, v)
            n += 1
        end
        n > 0 && deleteat!(lim, 1:n)
    end
    return nothing
end

# Marks slot `s`, which holds an expert asked for, as used by the current break; a demanded one still being filled is
# added to the uploads a direct break waits for (`wait_slots!`). A static slot is in no list and is never filled again:
# it is only counted.
function hit!(off::ExpertOffload, pool::ExpertPool, s::Integer, demand::Bool)
    if s > pool.nslots
        demand && (off.stats.static_hits += 1)
        return nothing
    end
    touch!(pool, s)
    pool.stamp[s] = off.epoch
    demand || return nothing
    off.stats.demand_hits += 1
    if pool.prefetched[s]
        off.stats.prefetch_used += 1
        pool.prefetched[s] = false
    end
    if slot_pending(pool, s)
        off.stats.late_prefetch += 1
        promote!(off.uploader, pool, s)
        off.live || push!(off.waiting, (pool, Int(s)))
    end
    return nothing
end

# Requests the upload of expert `e` of `layer` into slot `v` of its pool, which stops holding
# its expert; `recent` puts the slot at the most recently used end of the pool's list, else at
# the least recently used.
function fill_slot!(off::ExpertOffload, layer::ExpertLayer, e::Integer, v::Integer, demand::Bool, recent::Bool)
    pool = layer.pool
    key = layer.base + Int(e)
    pool.key_of[v] < 0 || empty_slot!(off, pool, v)
    old = pool.last_key[v]
    !demand && old >= 0 && iszero(off.slot_of[old + 1]) && off.gone[old + 1] == GONE_LRU && (off.gone[old + 1] = GONE_PREFETCH)
    pool.last_key[v] = -1
    pool.key_of[v] = key
    off.slot_of[key + 1] = v
    pool.stamp[v] = off.epoch
    pool.prefetched[v] = !demand
    recent ? touch!(pool, v) : cool!(pool, v)
    pool.pending[v] = 1
    demand && !off.live && push!(off.waiting, (pool, Int(v)))
    submit_expert!(off, layer, e, pool, v, key, demand)
    return v
end

# Queues the upload of expert `e` of `layer` into slot `v` of `pool` from where its bytes are: the mapped file, or
# the store's host tier or disk tier.
function submit_expert!(off::ExpertOffload, layer::ExpertLayer, e::Integer, pool, v::Integer, key::Integer, demand::Bool)
    store = off.store
    src = isnothing(store) ? nothing : source(store, layer.index + 1, e)
    demand && note_miss!(off, layer, e, key, src isa DiskSrc)
    if isnothing(store)
        r = UploadRequest(
            pool, Int(v), key, pointer(layer.gate) + Int(e) * layer.gate_len, pointer(layer.up) + Int(e) * layer.up_len,
            pointer(layer.down) + Int(e) * layer.down_len, layer.gate_len, layer.up_len, layer.down_len, demand,
        )
        submit!(off.uploader, r, demand)
        return nothing
    end
    if src isa HostSrc
        off.stats.host_misses += 1
        p = src.ptr
        r = UploadRequest(pool, Int(v), key, p, p + layer.gate_len, p + layer.gate_len + layer.up_len, layer.gate_len, layer.up_len, layer.down_len, demand)
        submit!(off.uploader, r, demand)
    else
        off.stats.disk_reads += 1
        demand && off.was_read[key + 1] && (off.stats.reread += 1)
        off.was_read[key + 1] = true
        submit_read!(off.uploader, ReadRequest(pool, Int(v), key, src, layer.gate_len, layer.up_len, layer.down_len, demand, Int(time_ns())), demand)
    end
    return nothing
end

# Counts a demanded upload of expert `e` of `layer` (`key`) by where it reads from and by its cause (`MISS_COLD`, ...).
function note_miss!(off::ExpertOffload, layer::ExpertLayer, e::Integer, key::Integer, disk::Bool)
    s = off.stats
    row = layer.index + 1
    disk ? (s.demand_disk += 1) : (s.demand_host += 1)
    s.miss_layer[row, disk ? MISS_DISK : MISS_HOST] += 1
    gone = off.gone[key + 1]
    known = off.predicted_for == layer.index && isone(off.positions)
    cause = if gone == GONE_NEVER
        MISS_COLD
    elseif known && any(j -> off.prev_pred[j] == e, 1:(layer.npred))
        MISS_PRED_SKIPPED
    elseif gone == GONE_PREFETCH
        MISS_PREFETCH
    elseif gone == GONE_LRU
        MISS_LRU
    else
        known ? MISS_UNPREDICTED : MISS_UNKNOWN_PRED
    end
    s.miss_cause[row, cause] += 1
    return nothing
end

# Ranks the slots of every pool by the use counts of their experts, after halving the counts so
# that older uses weigh less, and restarts the scratch ring and the resident cursor.
function begin_chunk!(off::ExpertOffload; decay::Bool = true)
    uses = off.uses
    decay && (uses .>>= 1)
    for pool in off.pools
        score = [k < 0 ? Int32(-1) : uses[k + 1] for k in pool.key_of]
        pool.rank = sortperm(score; alg = MergeSort)
        pool.cursor = pool.nscratch + 1
        pool.ring = 0
    end
    return nothing
end

# The slot of the least used resident expert of `pool` if it is used less than `count`, else 0;
# slots the break uses or is filling are passed over.
function next_resident!(off::ExpertOffload, pool::ExpertPool, count)
    while pool.cursor <= pool.nslots
        v = pool.rank[pool.cursor]
        if pool.stamp[v] != off.epoch && !slot_pending(pool, v)
            old = pool.key_of[v]
            (old < 0 || off.uses[old + 1] < count) || return Int32(0)
            pool.cursor += 1
            return v
        end
        pool.cursor += 1
    end
    return Int32(0)
end

# The next slot of the scratch ring not used by the break and not being filled.
function next_scratch!(off::ExpertOffload, pool::ExpertPool)
    for attempt in 1:2
        for _ in 1:(pool.nscratch)
            pool.ring = pool.ring % pool.nscratch + 1
            v = pool.rank[pool.ring]
            pool.stamp[v] != off.epoch && !slot_pending(pool, v) && return v
        end
        attempt == 1 && wait_idle!(off.uploader)
    end
    throw(ArgumentError(lazy"the scratch ring of $(pool.nscratch) slots is too small for the experts one layer needs"))
end

# Fills `e2s[e + 1]` with the slot (0-based) of each expert `e` among the `n` ids `hids` of a prompt
# chunk's layer. Those in a slot are used from it. The others are taken in order of the positions
# routed to them: one used more than the least used resident expert takes that one's slot, the
# rest are uploaded into the scratch ring and leave the resident experts where they are.
function claim_chunk!(off::ExpertOffload, layer::ExpertLayer, hids, n, e2s)
    pool = layer.pool
    tally = off.tally
    fill!(tally, 0)
    for i in 1:n
        e = hids[i]
        0 <= e < off.E || throw(ArgumentError(lazy"the device chose expert $e of 0:$(off.E - 1)"))
        tally[e + 1] += 1
    end
    misses = off.misses
    empty!(misses)
    fill!(e2s, -1)
    for e in 0:(off.E - 1)
        c = tally[e + 1]
        iszero(c) && continue
        key = layer.base + e
        off.uses[key + 1] += c
        s = off.slot_of[key + 1]
        if s > 0
            hit!(off, pool, s, true)
            e2s[e + 1] = s - 1
        else
            push!(misses, e)
        end
    end
    sort!(misses; by = e -> -tally[e + 1], alg = MergeSort)
    for e in misses
        off.stats.demand_misses += 1
        v = next_resident!(off, pool, off.uses[layer.base + e + 1])
        resident = !iszero(v)
        if !resident
            v = next_scratch!(off, pool)
            off.stats.streamed += 1
        end
        old = pool.key_of[v]
        e2s[e + 1] = fill_slot!(off, layer, e, v, true, resident) - 1
        old >= 0 && (off.gone[old + 1] = GONE_CHUNK)
    end
    return nothing
end

# Waits until the uploads of the slots `acquire!` returned for demanded experts have finished.
function wait_slots!(off::ExpertOffload)
    u = off.uploader
    try
        for (pool, s) in off.waiting
            wait_until(() -> !slot_pending(pool, s), u, "the upload of an expert")
        end
    finally
        empty!(off.waiting)
    end
    return nothing
end

# The positions of a break of `layer` over `T` positions (at most `COLS_MAX`) whose next-layer
# experts are predicted, `layer.npred` each: all of them, or as many as the mailbox entry holds
# beside the ids; and the number of experts predicted.
function predicted_positions(layer::ExpertLayer, T::Integer)
    (layer.has_next && T <= COLS_MAX) || return 0
    return min(T, (MAIL_ENTRY - (layer.off::ExpertOffload).k * T) ÷ layer.npred)
end
npredicted(layer::ExpertLayer, T::Integer) = layer.npred * predicted_positions(layer, T)

# Whether a break of `layer` over `T` positions also predicts the next layer's experts.
predicts(layer::ExpertLayer, T::Integer) = predicted_positions(layer, T) > 0

# The host vector `field` of `off`, grown to hold `n` values.
function host_vector!(off::ExpertOffload, field::Symbol, n::Integer)
    v = getfield(off, field)
    length(v) >= n && return v
    v = host_alloc(off.backend, Int32, n)
    host_free(off.backend, getfield(off, field))
    setfield!(off, field, v)
    return v
end

# Counts how many of the experts `layer` chose first (`hids[1:k]`) were among those predicted for
# it (`off.prev_pred`).
function note_prediction!(off::ExpertOffload, layer::ExpertLayer, hids)
    off.predicted_for == layer.index || return nothing
    for i in 1:(off.k)
        off.stats.predicted_right += any(j -> hids[i] == off.prev_pred[j], 1:(layer.npred))
    end
    off.stats.predicted += off.k
    return nothing
end

# Gives each of the `n` experts `hids` of `layer` a slot (`hsids`, 0-based). An expert that
# several positions chose is acquired once, for the first of them (`off.tally[e + 1]` holds its
# slot, 1-based, from then on).
# The experts already in slots are marked as asked for first, so that
# a miss never evicts one that a later position of the break uses (`process_break!` does the same).
function claim_slots!(off::ExpertOffload, layer::ExpertLayer, hids, hsids, n)
    tally = off.tally
    fill!(tally, 0)
    for i in 1:n
        e = hids[i]
        0 <= e < off.E || throw(ArgumentError(lazy"the device chose expert $e of 0:$(off.E - 1)"))
        s = off.slot_of[layer.base + e + 1]
        0 < s <= layer.pool.nslots && (layer.pool.stamp[s] = off.epoch)
    end
    for i in 1:n
        e = hids[i]
        0 <= e < off.E || throw(ArgumentError(lazy"the device chose expert $e of 0:$(off.E - 1)"))
        off.uses[layer.base + e + 1] += 1
        if iszero(tally[e + 1])
            tally[e + 1] = acquire!(layer, e, true)
            isnothing(off.trace) || push!(off.trace, layer.base + e)
        end
        hsids[i] = tally[e + 1] - 1
    end
    return nothing
end

# The ranks of a position's prediction that are fetched ahead: the first three quarters. The best-ranked
# experts are chosen far more often than the last, and an upload that is not used delays the uploads
# that are demanded, the link being busy about as long as a layer takes to compute.
ahead_ranks(layer::ExpertLayer) = max(1, 3 * layer.npred ÷ 4)

# Whether expert `e` (0-based) of routed layer `l` (1-based) is only in the file of `store` (`nothing`: no store). Such an
# expert is never fetched ahead: the disk reader serves one read at a time, so a read that is not used delays the
# demanded ones behind it by a whole read.
on_disk(store, l::Integer, e::Integer) = !isnothing(store) && store.tier[l, e + 1] == TIER_DISK

# Starts the uploads of the experts `hpred` predicted for the layer after `layer` by a break over
# `T` positions. The statistics of predictions (`prev_pred`) follow the steps of one position only.
function prefetch_ahead!(off::ExpertOffload, layer::ExpertLayer, hpred, T::Integer)
    nxt = off.layers[layer.index + 2]
    for j in 1:npredicted(layer, T)
        e = hpred[j]
        0 <= e < off.E || throw(ArgumentError(lazy"the device predicted expert $e of 0:$(off.E - 1)"))
        ahead = (j - 1) % layer.npred < ahead_ranks(layer) && !on_disk(off.store, nxt.index + 1, e)
        (ahead || !iszero(off.slot_of[nxt.base + e + 1])) && acquire!(nxt, e, false)
    end
    off.predicted_for = isone(T) ? nxt.index : -1
    isone(T) && copyto!(off.prev_pred, 1, hpred, 1, layer.npred)
    return nothing
end

"""
    run_break!(layer::ExpertLayer, buf, T)

The host's part of one MoE block over `T` positions, after the router has written the
experts' ids to `buf.ids`: reads them back, makes sure every one is in a slot of the
layer's pool (waiting for uploads), writes the slots' numbers to `buf.sids` (for a chunk of
more than `COLS_MAX` positions, the slot of each expert, to `buf.e2s`), and starts uploading
the experts predicted for the next layer (`buf.pred`, when `predicts(layer, T)`). It is
[`start_break!`](@ref) followed by [`finish_break!`](@ref).
"""
function run_break!(layer::ExpertLayer, buf, T::Integer)
    start_break!(layer, buf, T)
    finish_break!(layer, buf, T)
    return nothing
end

"""
    start_break!(layer::ExpertLayer, buf, T)

The first half of [`run_break!`](@ref): waits for the stream, reads back the ids (and the
prediction, which must be complete by then), and gives every chosen expert a slot, which starts
the uploads of the missing ones. The device may then compute what reads neither the layer's pool
nor `buf.sids` or `buf.e2s` before [`finish_break!`](@ref) waits for the uploads.
"""
function start_break!(layer::ExpertLayer, buf, T::Integer)
    off = layer.off::ExpertOffload
    off.recording && throw(ArgumentError("a break cannot run on the host while launches are recorded"))
    off.marked = true
    t0 = time_ns()
    empty!(off.waiting)
    n = off.k * T
    hids = host_vector!(off, :hids, n)
    copy_to_host_async!(hids, view(buf.ids, 1:n), 4n)
    if predicts(layer, T)
        np = npredicted(layer, T)
        hpred = host_vector!(off, :hpred, np)
        copy_to_host_async!(hpred, view(buf.pred, 1:np), 4np)
    end
    t_sync = time_ns()
    stream_sync!(off.backend)
    reclaim!(off, true)
    off.stats.sync_ns += time_ns() - t_sync
    off.epoch += 1
    off.stats.breaks += 1
    off.positions = T
    isone(T) && note_prediction!(off, layer, hids)
    if T > COLS_MAX
        he2s = host_vector!(off, :he2s, off.E)
        # A head's chunk re-ranks the pools but does not halve the counts again: the model's first layer did so for this prompt chunk.
        layer === first(off.layers) ? begin_chunk!(off) : any(h -> h === layer, off.heads) && begin_chunk!(off; decay = false)
        claim_chunk!(off, layer, hids, n, view(he2s, 1:(off.E)))
    else
        claim_slots!(off, layer, hids, host_vector!(off, :hsids, n), n)
    end
    off.stats.break_ns += time_ns() - t0
    return nothing
end

"""
    finish_break!(layer::ExpertLayer, buf, T)

The second half of [`run_break!`](@ref), after [`start_break!`](@ref) for the same `layer`,
`buf` and `T`: waits for the uploads of the chosen experts, enqueues the copy of their slots
to the device, and starts uploading the predicted experts.
"""
function finish_break!(layer::ExpertLayer, buf, T::Integer)
    off = layer.off::ExpertOffload
    t1 = time_ns()
    wait_slots!(off)
    waited = time_ns() - t1
    off.stats.wait_ns += waited
    off.stats.wait_layer_ns[layer.index + 1] += waited
    n = off.k * T
    T > COLS_MAX ? copy_to_device_async!(buf.e2s, 0, pointer(off.he2s), 4 * off.E) : copy_to_device_async!(buf.sids, 0, pointer(off.hsids), 4n)
    predicts(layer, T) && prefetch_ahead!(off, layer, off.hpred, T)
    off.stats.break_ns += time_ns() - t1
    return nothing
end

# --- Breaks on the device ----------------------------------------------------------------
#
# In a recorded step each MoE block's break is the kernels `publish_kernel!` and
# `wait_kernel!` (below): the ids of the experts the router chose, and those predicted for the next
# layer, go to the next entry of a ring in pinned host memory, and the slot of each expert is read
# from the slot table, also in pinned host memory, waiting for an entry that is not yet a slot (the
# expert is missing or still uploading). The numbers count breaks over the model's life: the device keeps its count in `ctr`, the host in `served`.
#
# The host reads the ring in order while the step runs (`serve_step!`). It never answers a break:
# the table entry of an expert becomes a slot number when the upload task has seen the expert's
# upload finish (`finish_slot!`), and the device goes on once it reads that.
#
# What keeps the device from reading a slot while it is filled: a slot's expert leaves the table
# before the slot is reused. The device reads the slots of one break's experts in `wait_kernel!`
# and the kernels that follow, before it publishes the next break. So at the time the host empties
# a slot, the device may read it only if it published the break `MAIL_SEQ` shows (the one it waits
# in or computes). The host stores the empty entry, fences, and reads `MAIL_SEQ`
# (`published_break`). On the device, the first lane of `publish_kernel!` stores `MAIL_SEQ` at
# system scope and executes a seq_cst fence at system scope, which waits for that store to be
# performed (`s_wait_storecnt 0` after the `SCOPE_SYS` store) before the kernel ends. The kernels
# of one stream run in order, so every lane of the break's `wait_kernel!`, which executes its own
# seq_cst fence at system scope and then loads its table entries, loads them after the store of
# `MAIL_SEQ` is performed. Of host and device, at least one sees the other's store: the host sees
# the break that is looking the expert up, or the device sees the empty entry. A slot emptied for
# the break being served may be filled at once, since that break does not ask for the expert
# (`drop!`); one emptied otherwise waits in `limbo` until `MAIL_DONE` passes the break the device had published (`reclaim!`).

# Words of the mailbox (each of the flags on a line of its own): the number of the last break the
# device published, the last it reports done, whether the device gave up waiting, whether the host
# tells it to (`recover_mailbox!`), the time the device has spent in lookups in microseconds, the
# number of the last break whose prediction the device published, and
# the ring: `MAIL_ENTRIES` entries of `MAIL_ENTRY` words holding the ids and the prediction.
const MAIL_SEQ, MAIL_DONE, MAIL_ERR, MAIL_ABORT, MAIL_WAIT, MAIL_PSEQ, MAIL_RING = 0, 32, 64, 96, 128, 160, 192
const MAIL_ENTRY = 128
const MAIL_ENTRIES = 64
const MAIL_WORDS = MAIL_RING + MAIL_ENTRIES * MAIL_ENTRY
const MAIL_WG = 128
# Default polls of the table before the device gives up (each after a short sleep; about 2.3 µs
# each on the R9700, so about 39 s, `WAIT_NS` of host waiting being shorter).
const MAIL_SPINS = 1 << 24

# Hooks a backend provides, on the mailbox `mail` (an `Int32` vector the device and the host both
# see; word `i` is `mail[i]`): system-scope atomics, and a short sleep between polls.
function store_release_system! end
function load_acquire_system end
function fence_release_system! end
function fence_acquire_system! end
function fence_seq_cst_system! end
function pause! end
# The device's clock in microseconds.
function clock_us end
# A device array aliasing the pinned host vector.
function device_alias end
# Waits for all work on the device, on every stream.
function device_sync! end

# A break is two kernels. `publish_kernel!` writes the ids of the experts the router chose to the
# next entry of the ring and publishes the break's number (`MAIL_SEQ`), after reporting in
# `MAIL_DONE` that the experts of every earlier break have finished. Between the two the device
# computes what does not depend on the experts, while the host requests the uploads.
# `wait_kernel!` first writes the ids predicted for the next layer to the same entry and publishes
# that (`MAIL_PSEQ`); it then reads the slot of each expert from the slot table, waiting for an
# entry that is not yet a slot (the expert is missing or still uploading), and writes the slot
# numbers to `sids`.
@kernel function publish_kernel!(mail, ctr, ids, nids, backend)
    i = @index(Local, Linear)
    seq = ctr[1] + UInt32(1)
    entry = MAIL_RING + Int(seq % UInt32(MAIL_ENTRIES)) * MAIL_ENTRY
    isone(i) && store_release_system!(mail, MAIL_DONE + 1, reinterpret(Int32, seq - UInt32(1)), backend)
    for j in i:MAIL_WG:nids
        mail[entry + j] = ids[j]
    end
    fence_release_system!(backend)
    @synchronize
    if isone(i)
        store_release_system!(mail, MAIL_SEQ + 1, reinterpret(Int32, seq), backend)
        fence_seq_cst_system!(backend)
        ctr[1] = seq
    end
end

@kernel function wait_kernel!(mail, tab, ctr, ids, pred, sids, base, nids, npred, limit, backend)
    i = @index(Local, Linear)
    t0 = @localmem UInt64 (1,)
    if npred > 0
        seq = ctr[1]
        entry = MAIL_RING + Int(seq % UInt32(MAIL_ENTRIES)) * MAIL_ENTRY
        for j in i:MAIL_WG:npred
            mail[entry + nids + j] = pred[j]
        end
        fence_release_system!(backend)
        @synchronize
        isone(i) && store_release_system!(mail, MAIL_PSEQ + 1, reinterpret(Int32, seq), backend)
    end
    fence_seq_cst_system!(backend)
    isone(i) && (t0[1] = clock_us(backend))
    for j in i:MAIL_WG:nids
        slot = load_acquire_system(tab, base + ids[j] + 1, backend)
        spins = 0
        while slot < 0
            pause!(backend)
            spins += 1
            if spins > limit || load_acquire_system(mail, MAIL_ABORT + 1, backend) != 0
                store_release_system!(mail, MAIL_ERR + 1, Int32(1), backend)
                slot = Int32(0)
            else
                slot = load_acquire_system(tab, base + ids[j] + 1, backend)
            end
        end
        sids[j] = slot
    end
    @synchronize
    if isone(i)
        ctr[2] += (clock_us(backend) - t0[1]) % UInt32
        store_release_system!(mail, MAIL_WAIT + 1, reinterpret(Int32, ctr[2]), backend)
    end
end


# The mailbox, with the device's break count and the time it has spent in lookups (`ctr`), and the
# slot table: `tab[key + 1]` is the 0-based slot of expert `key` once its upload has finished, else -1.
struct Mailbox{D, C, T}
    host::Vector{Int32}
    dev::D
    ctr::C
    tab::Vector{Int32}
    tab_dev::T
end

function Mailbox(backend, to_device, nkeys::Integer)
    host = host_alloc(backend, Int32, MAIL_WORDS, true)
    fill!(host, 0)
    tab = host_alloc(backend, Int32, nkeys, true)
    fill!(tab, -1)
    return Mailbox(host, device_alias(backend, host), to_device(UInt32[0, 0]), tab, device_alias(backend, tab))
end

host_flag(mail::Mailbox, word) = Core.Intrinsics.atomic_pointerref(Ptr{Int32}(pointer(mail.host, word + 1)), :acquire)
set_host_flag!(mail::Mailbox, word, v::Int32) = Core.Intrinsics.atomic_pointerset(Ptr{Int32}(pointer(mail.host, word + 1)), v, :release)

# Microseconds the device has spent in lookups, modulo 2^32.
device_wait_us(off::ExpertOffload) = Int(reinterpret(UInt32, host_flag(off.mail, MAIL_WAIT)))

# Whether a break over `T` positions of a layer of `off` goes through the device's lookup.
mailed(off::ExpertOffload, T::Integer) = off.recording && T <= COLS_MAX

# Records the device's publication of the ids the router chose (`buf.ids`) as a recorded step
# reaches a MoE block's break, so that the host can start the uploads while the device goes on with
# what does not depend on the experts; the other kernels of the break follow
# (`offload_break!`). Without a recording it does nothing.
function offload_publish!(layer::ExpertLayer, buf, T::Integer)
    off = layer.off::ExpertOffload
    mailed(off, T) || return nothing
    publish_kernel!(off.backend, MAIL_WG)(off.mail.dev, off.mail.ctr, buf.ids, off.k * T, off.backend; ndrange = MAIL_WG)
    return nothing
end

function launch_wait!(off::ExpertOffload, layer::ExpertLayer, buf, T::Integer)
    mail = off.mail
    wait_kernel!(off.backend, MAIL_WG)(
        mail.dev, mail.tab_dev, mail.ctr, buf.ids, predicts(layer, T) ? buf.pred : buf.ids, buf.sids, layer.base, off.k * T, npredicted(layer, T),
        off.spin_limit, off.backend; ndrange = MAIL_WG,
    )
    return nothing
end

# Throws when a device gave up waiting for an expert: the experts it computed with were not the
# ones asked for.
check_gave_up(mail::Mailbox) =
    isone(host_flag(mail, MAIL_ERR)) && throw(ErrorException("the device gave up waiting for an expert"))

# Reads the ids of break number `off.served` (the entry the device writes for it) and does the
# host's part of it as `run_break!` does, except that nothing waits: the experts not yet in slots
# are requested, the next layer's predicted ones too if the device has not gone on, and the slots of
# experts that are not the most recently used are emptied ahead for later breaks.
function process_break!(layer::ExpertLayer, T::Integer)
    off = layer.off::ExpertOffload
    mail = off.mail
    predicted = predicts(layer, T)
    n = off.k * T
    t0 = time_ns()
    entry = MAIL_RING + off.served % MAIL_ENTRIES * MAIL_ENTRY
    hids = view(mail.host, (entry + 1):(entry + n))
    isnothing(off.fault) || off.fault(:serve, off.served)
    off.epoch += 1
    off.stats.breaks += 1
    off.positions = T
    reclaim!(off, false)
    isone(T) && note_prediction!(off, layer, hids)
    pool = layer.pool
    missing_expert = false
    for i in 1:n
        e = hids[i]
        0 <= e < off.E || throw(ArgumentError(lazy"the device chose expert $e of 0:$(off.E - 1)"))
        s = off.slot_of[layer.base + e + 1]
        0 < s <= pool.nslots && (pool.stamp[s] = off.epoch)
        missing_expert |= table_get(mail.tab, layer.base + e) < 0
    end
    missing_expert && !isnothing(off.fault) && off.fault(:before_ack, off.served)
    # An expert several positions chose is acquired once (`tally` marks it).
    tally = off.tally
    fill!(tally, 0)
    for i in 1:n
        e = hids[i]
        off.uses[layer.base + e + 1] += 1
        iszero(tally[e + 1]) || continue
        tally[e + 1] = 1
        if iszero(acquire!(layer, e, true)) && host_flag(mail, MAIL_SEQ) == off.served % Int32
            throw(ErrorException(lazy"no slot for expert $e that break $(off.served) waits for"))
        end
        isnothing(off.trace) || push!(off.trace, layer.base + e)
    end
    if predicted
        t_pred = time_ns()
        while host_flag(mail, MAIL_PSEQ) - off.served % Int32 < 0
            check_gave_up(mail)
            check_tasks(off.uploader)
            GC.safepoint()
            time_ns() - t_pred > 10^10 && throw(ErrorException(lazy"the device did not publish the prediction of break $(off.served) in 10 s"))
        end
        np = npredicted(layer, T)
        hpred = host_vector!(off, :hpred, np)
        copyto!(hpred, 1, mail.host, entry + n + 1, np)
        host_flag(mail, MAIL_SEQ) == off.served % Int32 && prefetch_ahead!(off, layer, hpred, T)
    end
    refill!(off, pool)
    predicted && off.layers[layer.index + 2].pool !== pool && refill!(off, off.layers[layer.index + 2].pool)
    off.stats.break_ns += time_ns() - t0
    return nothing
end

# Serves the breaks of one step of `T` positions as the device publishes them.
function serve_step!(off::ExpertOffload, T::Integer)
    mail = off.mail
    off.live = true
    try
        for layer in off.layers
            off.served += 1
            t0 = time_ns()
            while host_flag(mail, MAIL_SEQ) - off.served % Int32 < 0
                check_gave_up(mail)
                check_tasks(off.uploader)
                GC.safepoint()
                time_ns() - t0 > 10^10 && throw(ErrorException(lazy"the device did not reach break $(off.served) in 10 s ($(off.uploader.outstanding[]) uploads outstanding; a copy into the pools waits for the device if none ran since a kernel read them: bench/remeasure/hip_first_copy_stall.jl)"))
            end
            off.stats.sync_ns += time_ns() - t0
            check_gave_up(mail)
            process_break!(layer, T)
        end
        check_gave_up(mail)
    catch err
        try
            recover_mailbox!(off)
        catch err2
            @error "recovering the mailbox failed" exception = (err2, catch_backtrace())
        end
        rethrow(err)
    finally
        off.live = false
    end
    return nothing
end

# Called where a step reaches a MoE block's break (after the router). While launches are being
# recorded, it records the device's wait for the experts; otherwise it runs the host's part.
function offload_break!(layer::ExpertLayer, buf, T::Integer)
    off = layer.off::ExpertOffload
    if mailed(off, T)
        launch_wait!(off, layer, buf, T)
        off.recorded_breaks += 1
    elseif !off.recording
        run_break!(layer, buf, T)
    else
        throw(ArgumentError("a step of more than $COLS_MAX positions cannot be recorded with offloaded experts"))
    end
    return nothing
end

# --- Recorded steps with breaks ----------------------------------------------------------

# Runs one break through the device's lookup once, so that its kernel and the host code that
# serves it are compiled before any recording is open and before a device waits for the host,
# then restores the mailbox, the counts and the statistics.
function warm_mailbox!(off::ExpertOffload, to_device)
    mail = off.mail
    layer = first(off.layers)
    ids = to_device(zeros(Int32, off.k))
    pred = to_device(zeros(Int32, layer.npred))
    sids = to_device(zeros(Int32, off.k))
    publish_kernel!(off.backend, MAIL_WG)(mail.dev, mail.ctr, ids, off.k, off.backend; ndrange = MAIL_WG)
    wait_kernel!(off.backend, MAIL_WG)(
        mail.dev, mail.tab_dev, mail.ctr, ids, pred, sids, layer.base, off.k, layer.npred, off.spin_limit, off.backend; ndrange = MAIL_WG,
    )
    off.live = true
    try
        off.served += 1
        while host_flag(mail, MAIL_SEQ) != off.served % Int32
            GC.safepoint()
        end
        process_break!(layer, 1)
    finally
        off.live = false
    end
    KernelAbstractions.synchronize(off.backend)
    wait_idle!(off.uploader)
    reclaim!(off, true)
    fill!(mail.ctr, UInt32(0))
    fill!(mail.host, 0)
    off.served = 0
    off.predicted_for = -1
    off.stats = OffloadStats(size(off.stats.miss_layer, 1))
    off.wait_base = 0
    isnothing(off.trace) || empty!(off.trace)
    KernelAbstractions.synchronize(off.backend)
    # The kernels that read the temporaries have finished.
    foreach(free_arrays!, (ids, pred, sids))
    settle_frees!(off.backend)
    return nothing
end

# A host copy into a pool's arrays that was the first since a kernel read them took until the stream's
# work had finished (bench/remeasure/hip_first_copy_stall.jl; the cause is not known), which never
# happens for a device that waits for that copy. The kernels that read the arrays are the experts' of
# a direct break (`run_break!` sets `marked`) and those of a recording; after either, the first copy is
# made here, into the spare slot after each pool's last (the device never looks one up), with no
# device waiting.
function prime_pools!(off::ExpertOffload)
    wait_idle!(off.uploader)
    src = Ptr{UInt8}(pointer(off.hids))
    for pool in off.pools
        submit!(off.uploader, UploadRequest(pool, pool.nslots + pool.nstatic + 1, -1, src, src, src, 16, 0, 16, true), true)
    end
    wait_idle!(off.uploader)
    off.marked = false
    return nothing
end

# Records the launches `f` makes, a step whose breaks are `wait_kernel!`s, as `record_launches` does.
function record_offloaded(f, backend, old, off::ExpertOffload)
    wait_idle!(off.uploader)
    off.recording = true
    off.recorded_breaks = 0
    capture_begin!(backend)
    exec = try
        f()
        capture_end!(backend, old)
    catch
        capture_abort!(backend)
        rethrow()
    finally
        off.recording = false
    end
    off.recorded_breaks == length(off.layers) ||
        throw(ArgumentError(lazy"a recorded step has $(off.recorded_breaks) breaks; the model has $(length(off.layers)) MoE blocks"))
    prime_pools!(off)
    return exec
end

# Launches a recorded step and serves its breaks.
function replay_offloaded!(exec, backend, off::ExpertOffload, T::Integer)
    off.marked && prime_pools!(off)
    replay!(exec, backend)
    serve_step!(off, T)
    return nothing
end

# Brings the mailbox back in step after a recorded step failed on the host or the device: tells a
# device that waits for an expert to stop (with whatever slots it finds, the step's results being
# void), waits for the stream, and sets the host's count and the flags to the device's. The
# sequence the step was computing has partial state afterwards and must not be continued.
function recover_mailbox!(off::ExpertOffload)
    mail = off.mail
    empty!(off.waiting)
    set_host_flag!(mail, MAIL_ABORT, Int32(1))
    t0 = time_ns()
    while !stream_done(off.backend)
        time_ns() - t0 > WAIT_NS && throw(ErrorException("the device did not finish a failed step in $(WAIT_NS ÷ 10^9) s"))
        GC.safepoint()
    end
    off.served = Int(Array(mail.ctr)[1])
    for w in (MAIL_SEQ, MAIL_DONE, MAIL_PSEQ)
        set_host_flag!(mail, w, off.served % Int32)
    end
    set_host_flag!(mail, MAIL_ERR, Int32(0))
    set_host_flag!(mail, MAIL_ABORT, Int32(0))
    off.live = false
    off.predicted_for = -1
    reclaim!(off, true)
    return nothing
end

# --- Setting up --------------------------------------------------------------------------

# Links each routed layer of the model (`off.layers`) to the next, which it predicts, when the offload predicts
# (`off.plan.predict`); the last one and a draft head's layers (`off.heads`) predict nothing.
function link_layers!(off)
    off.plan.predict || return off
    for (a, b) in zip(off.layers, Iterators.drop(off.layers, 1))
        (typeof(a.router), typeof(a.prenorm), typeof(a.escale), typeof(a.bias)) == (typeof(b.router), typeof(b.prenorm), typeof(b.escale), typeof(b.bias)) || throw(ArgumentError("consecutive offloaded layers differ in the types of their routers or norms"))
        a.next_router = b.router
        a.next_prenorm = b.prenorm
        a.next_escale = b.escale
        a.next_bias = b.bias
        a.has_next = true
    end
    return off
end

# Maps the pages of `bytes` (a view of the mapped file) into this process now, so that copying an
# expert out of it takes no page faults: the first touch of a page costs more than twice the copy
# of its bytes. Pages the kernel evicts later fault in again. A kernel without `MADV_POPULATE_READ`
# (before Linux 5.14) leaves the pages to fault in on use.
function prefault!(bytes::AbstractVector{UInt8})
    page = 4096
    p = UInt(pointer(bytes))
    first = p - p % page
    len = cld(p + length(bytes) - first, page) * page
    r = ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), Ptr{Cvoid}(first), len, 22)
    if r != 0
        # EINVAL: the kernel has no MADV_POPULATE_READ, a hint only; any other error is a real failure.
        Libc.errno() == Libc.EINVAL || throw(SystemError("madvise(MADV_POPULATE_READ) of an expert tensor", Libc.errno()))
        @warn "madvise(MADV_POPULATE_READ) is not supported; expert pages fault in on first use" maxlog = 1
    end
    return nothing
end

# The (gate, up, down) tensors of layer `L` of `f` as `tensor_layout` returns them, or `nothing`. A file
# with one fused `ffn_gate_up_exps.weight` (gate rows, then up rows, per expert) has an empty `up`; one with no gate
# (`ffn_up_exps.weight` and `ffn_down_exps.weight`) an empty `gate`.
function expert_tensors(f::GGUFForge.GGUFFile, L::Integer)
    p = "blk.$L."
    if haskey(f.index, p * "ffn_gate_up_exps.weight") && haskey(f.index, p * "ffn_down_exps.weight")
        gu, d = tensor_layout(f, p * "ffn_gate_up_exps.weight"), tensor_layout(f, p * "ffn_down_exps.weight")
        return (gu, (view(gu[1], 1:0), gu[2], gu[3], gu[4], 0), d)
    end
    names = (p * "ffn_gate_exps.weight", p * "ffn_up_exps.weight", p * "ffn_down_exps.weight")
    all(n -> haskey(f.index, n), names) && return map(n -> tensor_layout(f, n), names)
    if haskey(f.index, names[2]) && haskey(f.index, names[3])
        u, d = tensor_layout(f, names[2]), tensor_layout(f, names[3])
        return ((view(u[1], 1:0), u[2], u[3], u[4], 0), u, d)
    end
    return nothing
end

# The name in `f` of part `i` of block `L`'s experts: 1 the gate (or the fused gate and up), 2 the up, 3 the down tensor.
function expert_tensor_name(f::GGUFForge.GGUFFile, L::Integer, i::Integer)
    p = "blk.$L."
    i == 3 && return p * "ffn_down_exps.weight"
    i == 1 && haskey(f.index, p * "ffn_gate_up_exps.weight") && return p * "ffn_gate_up_exps.weight"
    return p * (i == 1 ? "ffn_gate_exps.weight" : "ffn_up_exps.weight")
end

# For each routed layer (blocks `blocks`, tensors `layers` as `expert_tensors` gives them), the names of its expert tensors
# whose bytes `check_expert_bf16` checks when they are read: the BF16 ones where the tile products split weights into
# `Float16` parts (`has_mma_tile(backend)`); `nothing` for the others.
function expert_checks(f::GGUFForge.GGUFFile, blocks, layers, backend)
    tiles = has_mma_tile(backend)
    return [
        ntuple(i -> tiles && l[i][3] isa BF16Format && !isempty(l[i][1]) ? expert_tensor_name(f, L, i) : nothing, 3)
            for (L, l) in zip(blocks, layers)
    ]
end

# Checks the `n` bytes at `p`, expert `e` (0-based) of part `i` of routed layer `l` (1-based), with `check_bf16_range`
# when `checks[l][i]` names the tensor.
function check_expert_bf16(checks, l::Integer, i::Integer, e::Integer, p::Ptr{UInt8}, n::Integer)
    name = checks[l][i]
    isnothing(name) || check_bf16_range(unsafe_wrap(Array, p, n), lazy"$name, expert $e,")
    return nothing
end

# The blocks of `f` that hold experts (`blocks`, 0-based) and their `expert_tensors`. The next-token-prediction blocks
# after the model's own layers hold experts too, which only a draft head reads: with `mtp` they are the last layers of the list.
function expert_layers(f::GGUFForge.GGUFFile; mtp::Bool = false)
    arch = get(f.metadata, "general.architecture", "")
    nall = Int(get(f.metadata, "$arch.block_count", length(f.tensor_infos)))
    nextn = Int(get(f.metadata, "$arch.nextn_predict_layers", 0))
    nmain = nall - nextn
    blocks = Int[]
    layers = Tuple[]
    for L in 0:(nmain - 1)
        t = expert_tensors(f, L)
        isnothing(t) && continue
        push!(blocks, L)
        push!(layers, t)
    end
    isempty(layers) && throw(ArgumentError("the file has no expert tensors (blk.N.ffn_gate_exps.weight, ffn_up_exps, ffn_down_exps, or ffn_gate_up_exps, ffn_down_exps) to offload"))
    if mtp
        # With `mtp`, the next-token-prediction blocks' experts are the last routed layers.
        nextn > 0 || throw(ArgumentError("the file has no next-token-prediction block: its experts cannot be reserved in the store"))
        for L in nmain:(nall - 1)
            t = expert_tensors(f, L)
            isnothing(t) && throw(ArgumentError(lazy"the next-token-prediction block $L has no expert tensors to place in the store"))
            push!(blocks, L)
            push!(layers, t)
        end
    end
    return blocks, layers
end

# The number of routed layers of `f` and of experts in each.
function expert_shape(f::GGUFForge.GGUFFile; mtp::Bool = false)
    _, layers = expert_layers(f; mtp)
    g, u = layers[1][1], layers[1][2]
    ref = isempty(g[1]) ? u : g
    return length(layers), n_experts(ref[3], ref[1], ref[4], ref[5])
end

"""
    ExpertOffload(f, to_device, cache_bytes; trace = false, prefetch = 0, predict = true, store = nothing, mtp = false) -> (offload, plan)

The offload of the experts of GGUF file `f` (layers `blk.L.ffn_{gate,up,down}_exps.weight`, or `ffn_gate_up_exps.weight` and `ffn_down_exps.weight`,
or `ffn_up_exps.weight` and `ffn_down_exps.weight`)
with `cache_bytes` of device slots, shared among the layers whose experts have the same
formats and sizes: each such class first gets the slots one prompt chunk needs, and the rest of the cache is split in proportion to the classes' layer counts. Each layer predicts the `prefetch` best experts of the next (at
least the number it routes to; `0`: that number), once the recipe links the layers (`link_layers!`), and only with `predict`. `plan` lists each routed block and its tensors and pool,
for `expert_layer!`.

With an [`ExpertStore`](@ref) `store`, whose layers are the routed ones, the experts are read from it and not
from the mapped file: those it holds in the static tier are in slots beyond the list's, loaded now, and a miss is
served from its host tier or read from the file. The offload owns the store and closes it with the offload or when this throws.

With `mtp`, the experts of the file's next-token-prediction block are one more routed layer after the model's own (the store's layers include it
too): its pool class, tiers and slots are those of the other layers, and a draft head adds its layer to the offload with `expert_layer!`.

On a backend whose tile products split weights into `Float16` parts (`has_mma_tile`), BF16 expert tensors are checked with
`check_bf16_range`: all of them here without a store, as each expert is read from the file with one (see `ExpertStore`).
"""
function ExpertOffload(f::GGUFForge.GGUFFile, to_device, cache_bytes::Integer; trace::Bool = false, prefetch::Integer = 0, predict::Bool = true, store = nothing, mtp::Bool = false)
    return try
        build_offload(f, to_device, cache_bytes, trace, prefetch, predict, store, mtp)
    catch
        isnothing(store) || close_store!(store)
        rethrow()
    end
end

# The pools of the routed layers `layers` (each `(gate, up, down)` tensors, `E` experts per layer): one per class of layers
# whose experts have the same formats and sizes, in the order of each class's first layer, with `members` (layer indices),
# the bytes per expert, `nslots` slots filled by use and `nstatic` slots held for good (the experts `tier` puts in the static
# tier, or none). Every class first gets the slots one prompt chunk needs; the rest of `cache_bytes` is split by layer count.
# The device holds `nslots + nstatic + 1` slots per pool (the last is a spare).
function pool_plan(layers, E::Integer, cache_bytes::Integer, tier)
    classes = Dict{Any, Vector{Int}}()
    for (i, (g, u, d)) in enumerate(layers)
        push!(get!(classes, (g[3], u[3], d[3], g[4], g[5], d[4], d[5]), Int[]), i)
    end
    ordered = sort(collect(classes); by = x -> first(x[2]))
    slot_size(members) = (l = layers[first(members)]; (length(l[1][1]) + length(l[2][1]) + length(l[3][1])) ÷ E)
    needed = sum(((_, members),) -> (E + 8) * slot_size(members), ordered)
    cache_bytes >= needed ||
        throw(ArgumentError(lazy"a cache of $(cache_bytes >> 20) MiB is too small: a prompt chunk needs at least $(E + 8) slots in each of $(length(ordered)) pool classes, $needed bytes in total"))
    spare = cache_bytes - needed
    return map(ordered) do (_, members)
        g, u, d = layers[first(members)]
        gate_len, up_len, down_len = length(g[1]) ÷ E, length(u[1]) ÷ E, length(d[1]) ÷ E
        slot_bytes = gate_len + up_len + down_len
        nslots = Int(((E + 8) * slot_bytes + spare * length(members) ÷ length(layers)) ÷ slot_bytes)
        nstatic = isnothing(tier) ? 0 : count(==(TIER_STATIC), view(tier, members, :))
        (; members, gate_len, up_len, down_len, slot_bytes, nslots, nstatic)
    end
end

# The device bytes of the pools of `pool_plan`: slots filled by use, slots held for good, and the spare slot of each pool.
function pool_bytes(plan)
    lru = sum(c -> c.nslots * c.slot_bytes, plan)
    static = sum(c -> c.nstatic * c.slot_bytes, plan)
    spare = sum(c -> c.slot_bytes, plan)
    return (; lru, static, spare)
end

# The device bytes the experts of `f` take when offloaded with `cache_bytes` of slots and `static_bytes` of experts held
# for good (ranked by `counts`; `host_bytes` of the next experts live on the host and take no device memory).
function offload_device_bytes(f::GGUFForge.GGUFFile, cache_bytes::Integer, counts, static_bytes::Integer, host_bytes::Integer; mtp::Bool = false)
    _, layers = expert_layers(f; mtp)
    g1, u1 = layers[1][1], layers[1][2]
    ref = isempty(g1[1]) ? u1 : g1
    E = n_experts(ref[3], ref[1], ref[4], ref[5])
    tier = nothing
    if !isnothing(counts)
        bytes = [(length(l[1][1]) + length(l[2][1]) + length(l[3][1])) ÷ E for l in layers]
        tier = assign_tiers(counts, bytes, static_bytes, host_bytes)
    end
    return pool_bytes(pool_plan(layers, E, cache_bytes, tier))
end

function build_offload(f::GGUFForge.GGUFFile, to_device, cache_bytes::Integer, trace::Bool, prefetch::Integer, predict::Bool, store, mtp::Bool)
    backend = get_backend(to_device(UInt8[]))
    blocks, layers = expert_layers(f; mtp)
    isnothing(store) || size(store.tier, 1) == length(layers) ||
        throw(DimensionMismatch(lazy"the store has $(size(store.tier, 1)) layers; the file has $(length(layers)) routed layers"))
    isnothing(store) && foreach(l -> foreach(t -> isempty(t[1]) || prefault!(t[1]), l), layers)
    if isnothing(store)
        checks = expert_checks(f, blocks, layers, backend)
        for (l, t) in enumerate(layers), i in 1:3
            isnothing(checks[l][i]) || check_bf16_range(t[i][1], checks[l][i])
        end
    end
    g1, u1 = layers[1][1], layers[1][2]
    ref = isempty(g1[1]) ? u1 : g1
    E = n_experts(ref[3], ref[1], ref[4], ref[5])
    isnothing(store) || size(store.tier, 2) == E ||
        throw(DimensionMismatch(lazy"the store has $(size(store.tier, 2)) experts per layer; the file has $E"))
    pools = ExpertPool[]
    for c in pool_plan(layers, E, cache_bytes, isnothing(store) ? nothing : store.tier)
        g, _, d = layers[first(c.members)]
        gu_T, down_T = weight_eltype(g[3]), weight_eltype(d[3])
        total = c.nslots + c.nstatic + 1
        gu = similar(to_device(gu_T[]), (c.gate_len + c.up_len) * total ÷ sizeof(gu_T))
        down = similar(to_device(down_T[]), c.down_len * total ÷ sizeof(down_T))
        pool = ExpertPool(gu, down, c.gate_len + c.up_len, c.down_len, c.nslots, E; nstatic = c.nstatic)
        push!(pools, pool)
        for i in c.members
            layers[i] = (layers[i]..., pool)
        end
    end
    registered = Ptr{UInt8}[]
    try
        for l in layers, t in l[1:3]
            (isnothing(store) && !isempty(t[1])) || continue
            register_range!(backend, pointer(t[1]), length(t[1]))
            push!(registered, pointer(t[1]))
        end
    catch err
        foreach(p -> unregister_range!(backend, p), registered)
        foreach(p -> (free_arrays!(p.gu); free_arrays!(p.down)), pools)
        throw(ErrorException(lazy"could not register the expert tensors for device copies ($(sprint(showerror, err))); another mapping of the same file cannot be registered while one is alive, so release the other model and drop its file first"))
    end
    mail = Mailbox(backend, to_device, length(layers) * E)
    off = try
        ExpertOffload(
            pools, ExpertLayer[], zeros(Int32, length(layers) * E), E, 0, 0, Uploader(backend, mail.tab; store, trace),
            host_alloc(backend, Int32, 8192), host_alloc(backend, Int32, 64), host_alloc(backend, Int32, 8192), host_alloc(backend, Int32, E),
            -1, zeros(Int32, 64), mail, 0, false, OffloadStats(length(layers)), trace ? Int32[] : nothing, Int(prefetch), Any[],
            MAIL_SPINS, nothing, Threads.Atomic{Int}(0), false, backend, zeros(Int32, length(layers) * E), zeros(Int32, E), Int32[], false, 0, 0, true, nothing, registered, store, nothing, ExpertLayer[],
            zeros(Int8, length(layers) * E), fill(false, length(layers) * E), 0,
        )
    catch
        foreach(p -> unregister_range!(backend, p), registered)
        foreach(p -> (free_arrays!(p.gu); free_arrays!(p.down)), pools)
        host_free(backend, mail.host)
        host_free(backend, mail.tab)
        rethrow()
    end
    plan = (; blocks, layers, ntrunk = mtp ? length(expert_layers(f)[1]) : length(blocks), predict)
    off.plan = plan
    if !isnothing(store)
        try
            fill_tiers!(off, store, plan)
        catch
            release_offload!(off)
            rethrow()
        end
    end
    return off, plan
end

"""
    expert_layer!(off, plan, L, router, prenorm, escale, k; bias = nothing) -> (layer, gate_up, down)

Adds layer `L` (0-based block) to `off`, which routes each position to `k` experts (`bias`: the bias of sigmoid scores), and returns its
`ExpertLayer` and the `QWeight`s `gate_up` and `down` that read from its pool's slots. Without a gate tensor,
`gate_up` holds the up matrices alone.
"""
function expert_layer!(off::ExpertOffload, plan, L::Integer, router, prenorm, escale, k::Integer; bias = nothing)
    ordinal = findfirst(==(L), plan.blocks)
    isnothing(ordinal) && throw(ArgumentError(lazy"block $L has no experts to offload"))
    g, u, d, pool = plan.layers[ordinal]
    gate_up = QWeight(pool.gu, g[3], g[4], g[5] + u[5])
    down = QWeight(pool.down, d[3], d[4], d[5])
    off.k in (0, k) || throw(ArgumentError(lazy"layers route to $(off.k) and $k experts"))
    off.k = k
    npred = max(off.prefetch, k)
    k * COLS_MAX + npred <= MAIL_ENTRY ||
        throw(ArgumentError(lazy"routing to $k experts and predicting $npred do not fit the mailbox"))
    # A draft head's layers (those after the model's) are kept apart: a recorded step of the model runs the model's layers alone.
    head = ordinal > plan.ntrunk
    mine = head ? off.heads : off.layers
    length(off.layers) < MAIL_ENTRIES || throw(ArgumentError(lazy"more than $MAIL_ENTRIES offloaded layers do not fit the mailbox"))
    length(mine) == ordinal - 1 - (head ? plan.ntrunk : 0) || throw(ArgumentError(lazy"block $L is the routed layer $ordinal; the offload has $(length(mine)) such layers: add the layers in order"))
    length(off.prev_pred) >= npred || resize!(off.prev_pred, npred)
    layer = ExpertLayer(
        off, ordinal - 1, (ordinal - 1) * off.E, pool, g[1], u[1], d[1], length(g[1]) ÷ off.E, length(u[1]) ÷ off.E, length(d[1]) ÷ off.E,
        router, prenorm, escale, bias, npred,
    )
    push!(mine, layer)
    return layer, gate_up, down
end

free_reachable!(o::ExpertOffload, seen) = release_offload!(o, seen)
free_reachable!(::ExpertLayer, seen) = nothing

"""
    offload_stats(m::Model) -> NamedTuple

Counts since the last `reset_offload_stats!`: experts demanded that were in a slot
(`demand_hits`) or had to be uploaded (`demand_misses`), each distinct expert once per break however
many positions chose it; uploads started ahead
(`prefetch_issued`) and those later demanded (`prefetch_used`), experts a break asked to fetch ahead
that were in no slot (`prefetch_requested`) and those for which no slot could be had (`prefetch_dropped`);
experts predicted for the next layer (`predicted`) and those it then chose (`predicted_right`), counted
for steps of one position only; breaks, and times in nanoseconds:
the host waited for uploads in direct breaks, plus the device spent in the lookups of recorded ones, which
wait for missing experts (`wait_ns`); the host waited for the device to reach a break (`sync_ns`); the
host spent in the work of breaks, including waiting (`break_ns`). `streamed` counts the demanded
experts of prompt chunks uploaded into a scratch ring rather than kept.

The demanded uploads, each also counted in `demand_misses` (which further counts a miss a recorded step's device has gone
past, given no slot), by where they read from (`demand_host`: host memory, the host tier or the mapped file;
`demand_disk`: the disk tier), and per routed layer: `miss_layer[layer, MISS_HOST or MISS_DISK]` and
`miss_cause[layer, MISS_COLD … MISS_UNKNOWN_PRED]` (see the constants). `late_prefetch` counts demanded experts whose slot
was still being filled, `reread` demanded reads of disk-tier experts read before, and `idle_waits` and `idle_ns` the
waits for every upload when the only slots a demanded expert could take were being filled.

`wait_layer_ns[layer]` is the part of `wait_ns` the host waited in direct breaks of each routed layer. The upload task
adds, as uploads finish: `lat_ns[MISS_HOST or MISS_DISK, 1 (fetched ahead) or 2 (demanded)]`, the nanoseconds from an
expert's bytes being in host memory to its upload having finished, and, for a model loaded with `trace_experts`,
`reads`, the times of each read from the disk tier (`DiskReadTimes`: waiting for the reader, its `pread`s, then the
upload; else `nothing`), of which it keeps `DISK_READS_MAX` and fails past them. An upload requested before a reset and
finished after it is counted after it.
"""
offload_stats(m::Model) = offload_stats(m.offload)
function offload_stats(off::ExpertOffload)
    s = off.stats
    u = off.uploader
    lat_ns, reads = lock(() -> (copy(u.lat_ns), isnothing(u.reads) ? nothing : copy(u.reads)), u.lock)
    return merge(
        (; (f => copy(getfield(s, f)) for f in fieldnames(OffloadStats))...),
        (; wait_ns = s.wait_ns + 1000 * mod(device_wait_us(off) - off.wait_base, 1 << 32), lat_ns, reads),
    )
end

reset_offload_stats!(m::Model) = reset_offload_stats!(m.offload)
function reset_offload_stats!(off::ExpertOffload)
    off.stats = OffloadStats(size(off.stats.miss_layer, 1))
    off.wait_base = device_wait_us(off)
    u = off.uploader
    lock(() -> (fill!(u.lat_ns, 0); isnothing(u.reads) || empty!(u.reads)), u.lock)
    return nothing
end

@strict_exempt :typestable release_offload! reason = "frees host and device memory of several array types"
@strict_exempt :typestable wait_until reason = "takes the condition as a function"
@strict_exempt :typestable recover_mailbox! reason = "reads back the device's count"

# The host's bookkeeping handles layers whose types differ in their weights' types, and the
# vectors it reads back are sized on first use.
@strict_exempt :typestable run_break! reason = "indexes layers of different concrete types"
@strict_exempt :typestable start_break! reason = "indexes layers of different concrete types"
@strict_exempt :typestable finish_break! reason = "indexes layers of different concrete types"
@strict_exempt :typestable acquire! reason = "reads the layer's untyped host-side tensors"
@strict_exempt :typestable link_layers! reason = "links layers of different concrete types"
@strict_exempt :typestable host_vector! reason = "replaces a field with a vector of another size"
@strict_exempt :typestable ExpertOffload reason = "builds the pools from the file's tensors"
@strict_exempt :typestable expert_layer! reason = "reads the file's tensors"
@strict_exempt :typestable record_offloaded reason = "returns a graph of one backend-specific type"
@strict_exempt :typestable offload_break! reason = "runs the break of a layer of any concrete type"
@strict_exempt :typestable upload_loop reason = "receives requests of the pools' array types"
@strict_exempt :typestable finish_done! reason = "receives the pools of requests, of different array types"
@strict_exempt :typestable process_break! reason = "indexes layers of different concrete types"
@strict_exempt :typestable serve_step! reason = "serves the break of each layer of a different concrete type"
@strict_exempt :typestable claim_slots! reason = "reads the layer's untyped host-side tensors"
@strict_exempt :typestable prefetch_ahead! reason = "indexes layers of different concrete types"
@strict_exempt :typestable note_prediction! reason = "counts over host vectors of the offload"
@strict_exempt :typestable wait_slots! reason = "waits on pools of different concrete types"
@strict_exempt :typestable next_request! reason = "returns a request, `nothing` or `:closed`"
@strict_exempt :typestable claim_chunk! reason = "reads the layer's untyped host-side tensors"
@strict_exempt :typestable fill_slot! reason = "reads the layer's untyped host-side tensors"
@strict_exempt :typestable begin_chunk! reason = "reads the pools' host-side lists"
@strict_exempt :typestable reclaim! reason = "reads the mailbox, whose type depends on the backend"
@strict_exempt :typestable empty_slot! reason = "reads the mailbox, whose type depends on the backend"
@strict_exempt :typestable published_break reason = "reads the mailbox, whose type depends on the backend"
@strict_exempt :typestable device_wait_us reason = "reads the mailbox, whose type depends on the backend"
@strict_exempt :typestable offload_stats reason = "reads the mailbox, whose type depends on the backend"
@strict_exempt :typestable launch_wait! reason = "reads the mailbox, whose type depends on the backend"
@strict_exempt :typestable offload_publish! reason = "reads the mailbox, whose type depends on the backend"
@strict_exempt :typestable prime_pools! reason = "submits a request for each pool, of different array types"
@strict_exempt :typestable check_tasks reason = "reads the reader task, which an offload without a store lacks"
@strict_exempt :typestable next_read! reason = "returns a request or `:closed`"
@strict_exempt :typestable read_loop reason = "reads the store, whose type is defined after this file"
@strict_exempt :typestable close_uploader! reason = "reads the reader task, which an offload without a store lacks"
