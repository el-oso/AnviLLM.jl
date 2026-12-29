@testitem "checkpoints: spacing, eviction and the restore point" begin
    using AnviLLMServer
    const S = AnviLLMServer

    cp(pos, task = 1) = S.Checkpoint(nothing, pos, task, Float32[], 0)

    # The first checkpoint is more than `min_step` tokens past where the prompt's run began, the next more than that past it.
    @test !S.checkpoint_due(S.Checkpoint[], 8192, 0, 8192)
    @test S.checkpoint_due(S.Checkpoint[], 8193, 0, 8192)
    @test !S.checkpoint_due(S.Checkpoint[], 20000, 12000, 8192)
    @test S.checkpoint_due(S.Checkpoint[], 20193, 12000, 8192)
    list = [cp(8193)]
    @test !S.checkpoint_due(list, 16385, 0, 8192)
    @test S.checkpoint_due(list, 16386, 0, 8192)
    @test !S.checkpoint_due(list, 8193, 0, 0)
    @test S.checkpoint_due(list, 8194, 0, 0)

    # Chunk boundaries, 512 apart: the checkpoints of a 40K prompt are 8704 tokens apart.
    positions = Int[]
    for reached in 512:512:40000
        S.checkpoint_due([cp(p) for p in positions], reached, 0, 8192) && push!(positions, reached)
    end
    @test positions == [8704, 17408, 26112, 34816]

    # A list that is not nearly full keeps everything.
    list = [cp(8193), cp(9000), cp(17000)]
    @test isempty(S.make_room!(list, 32, 8192, 2, 30000))
    @test [c.pos for c in list] == [8193, 9000, 17000]

    # A nearly full list drops those within `min_step` of the one before them, first one kept.
    list = [cp(8193), cp(9000), cp(17000), cp(30000)]
    evicted = S.make_room!(list, 4, 8192, 2, 40000)
    @test [c.pos for c in evicted] == [9000]
    @test [c.pos for c in list] == [8193, 17000, 30000]

    # The running request's own checkpoints stay and restart the spacing.
    list = [cp(8193), cp(9000, 2), cp(17000), cp(30000)]
    evicted = S.make_room!(list, 4, 8192, 2, 40000)
    @test [c.pos for c in evicted] == [17000]
    @test [c.pos for c in list] == [8193, 9000, 30000]

    # A full list of well-spaced checkpoints loses the oldest.
    list = [cp(10000 * i) for i in 1:3]
    @test [c.pos for c in S.make_room!(list, 3, 8192, 2, 40000)] == [10000]
    @test [c.pos for c in list] == [20000, 30000]

    # A checkpoint at the same position is replaced.
    list = [cp(10000), cp(30000)]
    @test [c.pos for c in S.make_room!(list, 32, 8192, 2, 30000)] == [30000]
    @test [c.pos for c in list] == [10000]

    # The restore point is the latest checkpoint at or below the shared prefix and past the state's own start.
    list = [cp(8704), cp(17408), cp(26112)]
    @test S.best_checkpoint(list, 0, 30000).pos == 26112
    @test S.best_checkpoint(list, 0, 26111).pos == 17408
    @test S.best_checkpoint(list, 0, 26112).pos == 26112
    @test isnothing(S.best_checkpoint(list, 0, 8703))
    @test isnothing(S.best_checkpoint(list, 17408, 20000)) # the snapshot or state already goes as far
    @test S.best_checkpoint(list, 17407, 20000).pos == 17408
    @test isnothing(S.best_checkpoint(S.Checkpoint[], 0, 100))
end

@testitem "checkpoints: the draft head's pending output is restored with a checkpoint" begin
    using AnviLLMServer
    const S = AnviLLMServer

    draft = (; speculator = (; pending = zeros(Float32, 3)))
    point = S.Checkpoint(nothing, 8704, 1, Float32[1, 2, 3], 0)
    S.restore_pending!(draft, point)
    @test draft.speculator.pending == Float32[1, 2, 3]
    other = S.SavedState(S.Snapshot(nothing), 100, 0, Float32[4, 5, 6])
    S.restore_pending!(draft, other)
    @test draft.speculator.pending == Float32[4, 5, 6]
    @test isnothing(S.restore_pending!(nothing, point))
end

@testitem "prompt cache: llama-server's policy" begin
    using AnviLLMServer
    const S = AnviLLMServer

    entry(tokens, bytes = 100) = S.CachedPrompt(Int32.(tokens), nothing, nothing, S.Checkpoint[], Float32[], bytes, 0)

    # The held prompt stays for a request that shares more than a tenth of the request and half of itself.
    @test S.keeps_held(900, 1000, 1000)
    @test S.keeps_held(500, 1000, 1000)
    @test !S.keeps_held(499, 1000, 1000)
    @test !S.keeps_held(50, 50, 1000) # a tenth of the request or less
    @test S.keeps_held(101, 150, 1000)
    @test !S.keeps_held(0, 1000, 20)

    @test S.shared_prefix(Int32[1, 2, 3], Int32[1, 2, 4, 5]) == 2
    @test iszero(S.shared_prefix(Int32[], Int32[1]))

    c = S.PromptCache(1000, 10_000)
    # A prompt a cached one contains is not stored again.
    push!(c.entries, entry(1:100, 400))
    @test occursin("already in the cache", S.admit!(c, 1:50, 100))
    @test occursin("already in the cache", S.admit!(c, 1:100, 100))
    # One over the limit is refused without disturbing the cache.
    @test occursin("more than the cache limit", S.admit!(c, 1:200, 2^30))
    @test length(c.entries) == 1
    # A prompt that extends a cached one replaces it.
    @test isnothing(S.admit!(c, 1:150, 500))
    @test isempty(c.entries)
    # The oldest go until the new one fits.
    push!(c.entries, entry([1; 2:50], 400), entry([2; 2:50], 400))
    @test isnothing(S.admit!(c, [3; 2:50], 400))
    @test length(c.entries) == 1 && first(c.entries).tokens[1] == 2
    push!(c.entries, entry([3; 2:50], 400))
    push!(c.entries, entry([4; 2:50], 400))
    S.trim!(c)
    @test length(c.entries) == 2 && c.entries[1].tokens[1] == 3

    # A request is served by the cached prompt that shares more with it than the held one, at least a quarter of that prompt.
    c = S.PromptCache(0, 10_000)
    main = entry(1:1000)
    other = entry([1:300; 5000 .+ (1:700)])
    push!(c.entries, other, main)
    request = Int32.([1:990; 9000 .+ (1:10)])
    @test S.best_cached(c, request, 0, 30) === main
    # The held prompt is better when it shares as much.
    @test isnothing(S.best_cached(c, request, 990, 1000))
    # Nothing shared with a quarter of a cached prompt.
    @test isnothing(S.best_cached(c, Int32.(1:200), 0, 30))
    @test isnothing(S.best_cached(c, Int32.(1:240), 0, 0))
    @test S.best_cached(c, Int32.(1:260), 0, 0) === other # the first of equals

    # Without a byte limit the token limit applies.
    c = S.PromptCache(0, 150)
    push!(c.entries, entry(1:100), entry(101:200))
    S.trim!(c)
    @test length(c.entries) == 1 && c.entries[1].tokens[1] == 101
end

@testitem "checkpoints: host copies of the sequence state" begin
    using AnviLLM, AnviLLMServer, Random
    const S = AnviLLMServer

    hd, nkv, nctx = 4, 2, 10
    ku = hd * nkv
    cache() = AnviLLM.KVCache(rand(Float16, ku * nctx), rand(Float16, ku * nctx), nctx)
    ring() = AnviLLM.KVCache(rand(Float16, ku * 3), rand(Float16, ku * 3), 3)
    rec() = AnviLLM.RecurrentState(rand(Float32, 5), rand(Float32, 7))
    states = ((cache(), ring()), (rec(),), (nothing,))
    aux = AnviLLM.HCAux(rand(Float32, 6), Int32.(1:nctx), zeros(Float32, 3))

    len = 6
    # The counting walk and the copy agree: a full cache's first `len` positions, a ring whole, the recurrent state whole.
    saved = AnviLLM.sequence_state((states, aux), nctx, len, AnviLLM.host_prefix)
    counter = AnviLLM.ByteCount(Ref(0))
    AnviLLM.sequence_state((states, aux), nctx, len, (a, n) -> AnviLLM.host_prefix(counter, a, n))
    expected = 2 * len * ku * 2 + 2 * 3 * ku * 2 + 4 * (5 + 7) + 4 * 6 + 4 * len
    @test counter.n[] == expected
    @test AnviLLM.save_nbytes(AnviLLM.SequenceSave(saved, len)) == expected
    @test saved[1][1][1].k == states[1][1].k[1:(len * ku)]
    @test length(saved[1][1][2].k) == 3 * ku
    @test saved[1][2][1].s == states[2][1].s
    @test saved[2].tokens == Int32.(1:len)

    # Restoring puts the first `len` positions back after the state has run other tokens.
    original = deepcopy((states, aux))
    for c in (states[1][1], states[1][2])
        rand!(c.k)
        rand!(c.v)
    end
    rand!(states[2][1].s)
    states[2][1].conv .= 0
    aux.hist .= 0
    aux.tokens .= Int32(-1)
    AnviLLM.restore_sequence!((states, aux), saved)
    @test states[1][1].k[1:(len * ku)] == original[1][1][1].k[1:(len * ku)]
    @test states[1][2].k == original[1][1][2].k
    @test states[2][1].s == original[1][2][1].s
    @test states[2][1].conv == original[1][2][1].conv
    @test aux.hist == original[2].hist
    @test aux.tokens[1:len] == Int32.(1:len)
end

@testitem "checkpoints: command line and override file keys" begin
    using AnviLLMServer, TOML
    const S = AnviLLMServer

    path, o = S.parse_serve_args(["m.gguf", "--ctx-checkpoints", "8", "--checkpoint-min-step", "4096", "--cache-ram", "1024"])
    @test o[:ctx_checkpoints] == 8 && o[:checkpoint_min_step] == 4096 && o[:cache_ram_mib] == 1024
    _, o = S.parse_serve_args(["m.gguf", "-ctxcp", "0", "-cms", "0", "-cram", "-1"])
    @test iszero(o[:ctx_checkpoints]) && iszero(o[:checkpoint_min_step]) && o[:cache_ram_mib] == -1
    _, o = S.parse_serve_args(["m.gguf", "--swa-checkpoints=3", "--checkpoint-min-step=100", "--cache-ram=0"])
    @test o[:ctx_checkpoints] == 3 && o[:checkpoint_min_step] == 100 && iszero(o[:cache_ram_mib])
    _, o = S.parse_serve_args(["m.gguf", "-j", "{}"])
    @test haskey(o, :constraint)
    # They apply to every model of a directory.
    _, o = S.parse_serve_args(["--models-dir", "/models", "-ctxcp", "4"])
    @test o[:ctx_checkpoints] == 4
    @test_throws "--ctx-checkpoints needs a non-negative integer" S.parse_serve_args(["m.gguf", "--ctx-checkpoints", "-1"])
    @test_throws "-cms needs a non-negative integer" S.parse_serve_args(["m.gguf", "-cms", "many"])
    @test_throws "--cache-ram needs an integer of at least -1" S.parse_serve_args(["m.gguf", "--cache-ram", "-2"])
    @test_throws "-ctxcp needs a value" S.parse_serve_args(["m.gguf", "-ctxcp"])
    for flag in ("--ctx-checkpoints N", "--checkpoint-min-step N", "--cache-ram N")
        @test occursin(flag, S.USAGE)
    end

    mktempdir() do dir
        file = joinpath(dir, "m.anvillm.toml")
        write_toml(t) = open(io -> TOML.print(io, t), file, "w")
        write_toml(Dict("ctx_checkpoints" => 0, "checkpoint_min_step" => 0, "cache_ram_mib" => -1))
        @test S.read_override(file) == Dict("ctx_checkpoints" => 0, "checkpoint_min_step" => 0, "cache_ram_mib" => -1)
        write_toml(Dict("ctx_checkpoints" => -1))
        @test_throws "ctx_checkpoints must be a non-negative integer" S.read_override(file)
        write_toml(Dict("checkpoint_min_step" => 1.5))
        @test_throws "checkpoint_min_step must be a non-negative integer" S.read_override(file)
        write_toml(Dict("cache_ram_mib" => -2))
        @test_throws "cache_ram_mib must be an integer of at least -1" S.read_override(file)
    end
end

@testitem "checkpoints: the memory they take" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    GiB = 2^30
    # Recurrent states and rings are what a checkpoint holds; full-attention caches are not.
    attention = [(; hd = 256, nh = 8, nkv = 4, window = 1024), (; hd = 512, nh = 8, nkv = 1, window = 0)]
    recurrent = [1000, 2000]
    ring = 4 * (2 * 512) * (1024 + 512 - 1)
    @test S.snapshot_bytes(attention, recurrent, 512) == 3000 + ring
    @test iszero(S.snapshot_bytes(attention[2:2], Int[], 512))
    _, fixed = S.state_layout(attention, recurrent, 512, 5)
    _, fixed1 = S.state_layout(attention, recurrent, 512, 1)
    @test fixed - fixed1 == 4 * S.snapshot_bytes(attention, recurrent, 512)

    l = S.MemoryLayout(10GiB, 1024, GiB, 300 * 2^20)
    @test S.checkpoint_host_bytes(l, 327680, 32, 8192) == 32 * 300 * 2^20
    @test S.checkpoint_host_bytes(l, 100_000, 32, 8192) == 12 * 300 * 2^20 # at most 100000 ÷ 8192 fit
    @test S.checkpoint_host_bytes(l, 100_000, 32, 0) == 32 * 300 * 2^20
    @test iszero(S.checkpoint_host_bytes(l, 100_000, 0, 8192))
    @test iszero(S.MemoryLayout(1, 2, 3).snapshot)
end

@testitem "streams: a comment goes out during a long prompt" begin
    using AnviLLMServer
    const S = AnviLLMServer

    struct Sink
        lines::Vector{String}
    end
    S.sse!(r::Sink, text::AbstractString) = push!(r.lines, text)

    sink = Sink(String[])
    ping = S.keepalive(sink, 0.2)
    ping(512)
    @test isempty(sink.lines)
    sleep(0.3)
    ping(1024)
    ping(1536)
    @test sink.lines == [":\n\n"]
    sleep(0.3)
    ping(2048)
    @test length(sink.lines) == 2
    @test S.SSE_PING_INTERVAL == 30
end

@testitem "checkpoints and the prompt cache share the cache-ram budget" begin
    using AnviLLMServer
    const S = AnviLLMServer

    MiB = 2^20
    # qwen4exp: 63 MiB each, 32 wanted, 8192 MiB: all fit, the rest is the cache's.
    @test S.checkpoint_count(63 * MiB, 327680, 32, 8192, 8192) == 32
    @test S.cache_limit(63 * MiB, 32, 8192) == (8192 - 32 * 63) * MiB
    # gemma-4-31B: 1200 MiB each; 6 fit in 8192 MiB, and they leave 992 MiB for the cache.
    @test S.checkpoint_count(1200 * MiB, 327680, 32, 8192, 8192) == 6
    @test S.cache_limit(1200 * MiB, 6, 8192) == (8192 - 6 * 1200) * MiB
    # A snapshot larger than the budget gets no checkpoint; a budget the checkpoints use up leaves no cache.
    @test iszero(S.checkpoint_count(9000 * MiB, 327680, 32, 8192, 8192))
    @test S.cache_limit(1024 * MiB, 8, 8192) == -1
    # The context bounds the count too.
    @test S.checkpoint_count(63 * MiB, 100_000, 32, 8192, 8192) == 12
    @test S.checkpoint_count(63 * MiB, 100_000, 32, 0, 8192) == 32
    # A model that rolls back takes none; its cache gets the whole budget.
    @test iszero(S.checkpoint_count(0, 327680, 32, 8192, 8192))
    @test S.cache_limit(0, 0, 8192) == 8192 * MiB
    # No limit: the count alone bounds the checkpoints and the cache is unlimited.
    @test S.checkpoint_count(1200 * MiB, 327680, 32, 8192, -1) == 32
    @test iszero(S.cache_limit(1200 * MiB, 32, -1))
    # No budget: no checkpoints and no cache.
    @test iszero(S.checkpoint_count(63 * MiB, 327680, 32, 8192, 0))
    @test S.cache_limit(63 * MiB, 0, 0) == -1
    l = S.MemoryLayout(1, 2, 3, 1200 * MiB)
    @test S.checkpoint_host_bytes(l, 327680, 32, 8192, 8192) == 6 * 1200 * MiB
    @test S.checkpoint_host_bytes(l, 327680, 32, 8192) == 32 * 1200 * MiB
end

@testitem "checkpoints: a host copy of a snapshot with layers that hold nothing" begin
    using AnviLLM
    # A layer of full-attention caches saves as an array of `nothing`.
    rec = AnviLLM.RecurrentState(rand(Float32, 5), rand(Float32, 7))
    aux = AnviLLM.HCAux(rand(Float32, 6), Int32.(1:4), zeros(Float32, 3))
    snap = AnviLLM.Snapshot((Any[[nothing, nothing], [(rec,)]], aux))
    host = AnviLLM.host_snapshot(snap)
    @test host.saved[1][1] == [nothing, nothing]
    @test host.saved[1][2][1][1].s == rec.s
    @test host.saved[2].hist == aux.hist
    @test_throws "unexpected device array" AnviLLM.host_snapshot(AnviLLM.Snapshot((Any[rand(Float32, 3)], nothing)))
end

@testitem "the anvillm command fixes malloc's mmap threshold, so that a freed host buffer returns to the system" begin
    # In a process of its own: the setting is process-wide, and what malloc maps depends on the heap's free chunks.
    # The command runs first (`--help` returns before any model is read). Freeing a mapped block of 30 MiB raises a
    # threshold that adapts to 30 MiB, and the next block of 28 MiB then comes from the heap; under the fixed
    # threshold it is mapped (`hblkhd` of `mallinfo2` grows by it) and unmapped when freed.
    script = """
    using AnviLLMServer
    libc = Base.Libc.Libdl.dlopen("libc.so.6"; throw_error = false)
    (isnothing(libc) || isnothing(Base.Libc.Libdl.dlsym(libc, :mallinfo2; throw_error = false))) && exit(77)
    redirect_stdout(devnull) do
        iszero(AnviLLMServer.run_cli(["--help"])) || exit(3)
    end
    mapped() = Int(ccall(:mallinfo2, NTuple{10, Csize_t}, ())[5])
    Libc.free(Libc.malloc(30 << 20))
    before = mapped()
    p = Libc.malloc(28 << 20)
    mapped() - before >= 28 << 20 || exit(1)
    Libc.free(p)
    mapped() == before || exit(2)
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    # Without the variable that makes the command leave the threshold alone.
    status = withenv(() -> run(ignorestatus(cmd)).exitcode, "MALLOC_MMAP_THRESHOLD_" => nothing)
    if status == 77
        @info "mallinfo2 is not available (it needs glibc 2.33): the mmap threshold check is skipped"
        @test_skip iszero(status)
    else
        @test iszero(status)
    end
end

@testitem "a prompt that leaves the prompt cache is collected before the request runs" setup = [Dory2Engine] begin
    const S = AnviLLMServer
    const D = Dory2Engine

    # In functions of their own, so that no frame of the test keeps the cached prompt alive.
    @noinline held_weakly(cache) = WeakRef(only(cache.entries).sequence)
    @noinline held_bytes(cache) = only(cache.entries).bytes
    mktempdir() do dir
        e = D.engine(D.file(dir))
        D.run!(e, D.request("aaaa bbbb"; probs = false))
        D.run!(e, D.request("zzzz yyyy"; probs = false))
        cache = e.prompt_cache
        first_entry = held_weakly(cache)
        # Room for one prompt: parking the second evicts the first.
        cache.limit = held_bytes(cache) + 1
        D.run!(e, D.request("qqqq rrrr"; probs = false))
        @test length(cache.entries) == 1
        @test isnothing(first_entry.value)
        # A prompt restored from the cache leaves it; its host copy is collected too.
        cache.limit = 0
        restored = held_weakly(cache)
        D.run!(e, D.request("zzzz yyyy over"; probs = false))
        @test e.resumed != (:none, 0)
        @test isnothing(restored.value)
        close(e)
    end
end
