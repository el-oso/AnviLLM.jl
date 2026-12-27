# The worker: one task runs every job that uses the model or the device, one at a time.
# HTTP handlers queue jobs and write what a job sends to their client themselves, outside
# the job, so that a client that stops reading holds up only its own handler.

"Thrown by [`progress!`](@ref) in a job whose client has gone; it ends the job."
struct Cancelled <: Exception end

mutable struct Job
    const work::Any # work(relay) runs on the worker; its value is the job's result
    const what::String # the request, for the watchdog's report
    # What the job sends to its client: functions of the request's `Responder`.
    const events::Channel{Any}
    @atomic cancelled::Bool
    result::Any
    error::Any # a `CapturedException` when the work threw
end
Job(work, what) = Job(work, what, Channel{Any}(Inf), false, nothing, nothing)

cancel!(job::Job) = (@atomic job.cancelled = true; nothing)

# The worker and job that the running task works for, or nothing outside a job.
const RUNNING = Base.ScopedValues.ScopedValue{Any}(nothing)

# Shuts down the process for a job that has made no progress for longer than the timeout.
# `_exit` rather than `exit`: exit runs the atexit hooks, any of which may wait on whatever
# the job is stuck on.
function stall_exit(w, job, idle)
    println(stderr, "anvillm: watchdog: no progress for ", round(idle; digits = 1), " s (limit ", w.timeout, " s) in job \"", job.what, "\"; the worker task is at:")
    flush(stderr)
    ccall(:jlbacktracet, Cvoid, (Any,), w.task) # writes to the process's stderr directly
    println(stderr, "anvillm: watchdog: exiting")
    flush(stderr)
    ccall(:_exit, Cvoid, (Cint,), 1)
    return nothing
end

"""
    Worker(backend; timeout = WATCHDOG, on_stall = stall_exit)

Runs the jobs that use `backend` (an [`Engine`](@ref) or a [`Router`](@ref)) in one task,
in the order they are queued. A job reports its progress with [`progress!`](@ref); when a job
runs for `timeout` seconds without progress, the watchdog calls `on_stall(worker, job,
seconds)`, which by default prints the job and where the worker task is to stderr and ends
the process with exit status 1. `close(worker)` closes the backend on the worker and stops it.
"""
mutable struct Worker{B}
    const backend::B
    const jobs::Channel{Job}
    const timeout::Float64
    const on_stall::Any
    @atomic job::Union{Nothing, Job}
    @atomic stamp::UInt64 # time_ns() of the running job's last progress
    task::Task
    watchdog::Task
    Worker{B}(backend, timeout, on_stall) where {B} = new{B}(backend, Channel{Job}(Inf), timeout, on_stall, nothing, UInt64(0))
end

"Seconds a job may run without progress before the watchdog stops the server."
const WATCHDOG = 300

function Worker(backend; timeout::Real = WATCHDOG, on_stall = stall_exit)
    timeout > 0 || throw(ArgumentError(lazy"timeout = $timeout must be positive"))
    w = Worker{typeof(backend)}(backend, timeout, on_stall)
    w.task = Threads.@spawn work!(w)
    # On the interactive pool, so that it runs while the worker's thread is busy.
    w.watchdog = Threads.@spawn :interactive watch(w)
    return w
end

function work!(w::Worker)
    for job in w.jobs
        try
            (@atomic job.cancelled) && throw(Cancelled()) # its client left while it waited
            @atomic w.stamp = time_ns()
            @atomic w.job = job
            # `invokelatest`: the work may be newer than the worker task's world.
            job.result = Base.ScopedValues.with(() -> Base.invokelatest(job.work, Relay(job)), RUNNING => (w, job))
        catch err
            job.error = CapturedException(err, catch_backtrace())
        finally
            @atomic w.job = nothing
            close(job.events)
        end
    end
    return nothing
end

function watch(w::Worker)
    reported = nothing # the job whose stall has been logged
    while !istaskdone(w.task)
        sleep(min(5.0, w.timeout / 4))
        job = @atomic w.job
        isnothing(job) && continue
        idle = (time_ns() - @atomic(w.stamp)) / 1.0e9
        # Logged once per stalled job, so that a stall that never ends in `on_stall` shows
        # whether the watchdog saw it.
        if idle > min(60, w.timeout / 2) && reported !== job
            reported = job
            println(stderr, "anvillm: watchdog: no progress for ", round(idle; digits = 1), " s in job \"", job.what, "\"")
            flush(stderr)
        end
        # The job may have ended after it was read; then it is no longer the worker's.
        idle > w.timeout && job === @atomic(w.job) && w.on_stall(w, job, idle)
    end
    return nothing
end

"""
    progress!(cancellable = true)

Tells the watchdog that the running job is making progress. Unless `cancellable` is false,
throws [`Cancelled`](@ref) once the job's client has gone. Does nothing outside a job.
"""
function progress!(cancellable::Bool = true)
    running = RUNNING[]
    isnothing(running) && return nothing
    w, job = running
    @atomic w.stamp = time_ns()
    cancellable && (@atomic job.cancelled) && throw(Cancelled())
    return nothing
end

"""
    uncancellable(f)

Calls `f()` so that its [`progress!`](@ref) calls still reach the running job's watchdog but
never throw [`Cancelled`](@ref): they run for a job of the same worker that no client can cancel.
"""
function uncancellable(f)
    running = RUNNING[]
    isnothing(running) && return f()
    return Base.ScopedValues.with(f, RUNNING => (first(running), Job(nothing, "uncancellable part of " * last(running).what)))
end

# Queues `work(relay)` without waiting for it; for work that no client waits for.
submit!(work, w::Worker, what) = (put!(w.jobs, Job(work, what)); nothing)

function Base.close(w::Worker)
    job = Job(_ -> close(w.backend), "close")
    put!(w.jobs, job)
    foreach(identity, job.events) # returns when the job has ended
    close(w.jobs)
    wait(w.task)
    isnothing(job.error) || throw(job.error)
    return nothing
end

# What a job sends to its client goes through the job's events, to be written by the
# request's handler (`run_job!`). Each event is a function of the handler's `Responder`.
struct Relay
    job::Job
end

relay!(f, r::Relay) = (progress!(); put!(r.job.events, f); nothing)
send_json!(r::Relay, status, data) = relay!(resp -> send_json!(resp, status, data), r)
start_sse!(r::Relay) = relay!(start_sse!, r)
sse!(r::Relay, text::AbstractString) = relay!(resp -> sse!(resp, text), r)

"""
    run_job!(work, worker, resp, what) -> result

Runs `work(relay)` on the worker for the request that `resp` answers and writes what it sends
through `relay` to the client as it comes. Returns the work's value or rethrows what it threw
(as a `CapturedException`). The job is cancelled when the client closes the connection, a
write to it fails, or a write waits longer than the worker's `timeout` (the client is then
dropped); a job still queued never starts.
"""
function run_job!(work, w::Worker, resp, what)
    job = Job(work, what)
    conn = resp.http.stream
    # A closed connection reads as EOF or an error. The request has been read, so data here
    # is a pipelined request, and then the watch ends without cancelling.
    @async try
        eof(conn.io) && cancel!(job)
    catch
        cancel!(job)
    end
    writing = Threads.Atomic{Float64}(0.0) # when the write in progress began
    stalled = Timer(min(5.0, w.timeout / 4); interval = min(5.0, w.timeout / 4)) do _
        t = writing[]
        t > 0 && time() - t > w.timeout && drop!(conn)
    end
    put!(w.jobs, job)
    try
        for event in job.events
            writing[] = time()
            event(resp)
            writing[] = 0.0
        end
    finally
        close(stalled)
        cancel!(job) # after a failed write; once the job has ended this changes nothing
    end
    isnothing(job.error) || throw(job.error)
    return job.result
end

# Shuts down the connection's socket, which fails its pending writes: a write to a client
# that stopped reading never completes otherwise, and keeps its handler and the process's
# exit waiting for it.
function drop!(c::HTTP.Connection)
    sock = c.io isa MbedTLS.SSLContext ? c.io.bio : c.io
    ccall(:shutdown, Cint, (Cint, Cint), Base._fd(sock), 2) # SHUT_RDWR
    return nothing
end

"Seconds a client may leave data unacknowledged, at most, before its connection fails."
const UNACKED = 30

const IPPROTO_TCP = 6
const TCP_USER_TIMEOUT = 18 # <netinet/tcp.h>, Linux

# Makes the kernel fail the connection's writes once data has gone unacknowledged, or the
# client's receive window has stayed zero, for `seconds`: a client that stopped reading, or a
# host that went silent after the client closed, otherwise keeps a write waiting until the
# kernel's retransmissions give up (about 15 minutes with Linux's defaults). Linux only;
# elsewhere `run_job!`'s check on stalled writes is all there is.
function bound_unacked!(c::HTTP.Connection, seconds::Real)
    Sys.islinux() || return nothing
    sock = c.io isa MbedTLS.SSLContext ? c.io.bio : c.io
    ms = Ref{Cuint}(round(Cuint, 1000 * seconds))
    iszero(ccall(:setsockopt, Cint, (Cint, Cint, Cint, Ptr{Cuint}, Cuint), Base._fd(sock), IPPROTO_TCP, TCP_USER_TIMEOUT, ms, sizeof(Cuint))) ||
        error("setting TCP_USER_TIMEOUT: ", Libc.strerror(Libc.errno()))
    return nothing
end

# (`HTTP.Server`'s `connections` are internal to HTTP.jl.)
drop_clients!(server::HTTP.Server) = lock(() -> foreach(drop!, server.connections), server.connections_lock)
