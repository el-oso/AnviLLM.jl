# Decode speed of Mistral 5 Nano with and without its next-token-prediction head, in one process on the same tiers.
#
#   MTP=1 NMAX=2 STATIC_MIB=22528 CACHE_MIB=4096 HOST_MIB=11264 CAL=1 julia -t 4 --project=bench bench/nano/speed_mtp.jl MODEL.gguf
#
# The protocol is `speed` mode of accept.jl: the first 1K and 8K tokens of src/model.jl ("same-prompt", the text the
# decode passes then continue on) and of src/offload.jl ("other-prompt"), then PASSES (default 3) passes of 64 tokens,
# pass 1 discarded. Every cell runs plain decoding and the speculator at 1 to NMAX (default 2, the server's) drafts per
# cycle from the same prefill. Greedy speculative output must equal plain output token for token over the tokens of all
# passes. The model is loaded with `expert_mtp = true` and `draft_max = NMAX`, so the calibration must have counted
# the head's experts with the same NMAX, and STATIC_MIB is the device budget of the static experts and the head together.
# MTP=0 loads the model without the head (`expert_mtp = false`) and runs the plain cells only: plain decoding with the
# whole static budget for the model's own experts. CELLS limits the run to the cells whose names ("same-prompt 1K", ...)
# it lists, separated by commas. PREDICT=1 loads the model with next-layer expert prediction (`expert_predict = true`);
# the default, PREDICT=0, loads it without. CAL=1 reads the calibration file beside the model, CAL=0 none, and any other
# value is the path of the calibration file to read. CHAT_IDS, a file of whitespace-separated token ids (a rendered chat
# prompt), adds the cell "chat" with that prompt. MODES (default warm) lists the rounds over the cells, in
# order: warm runs each cell plain first, then the speculator; abba does so for the first and last of every four cells
# and runs the speculator first for the middle two, so that neither always finds the page cache the other left; cold
# drops the model file's pages from the page cache before each plain run and each speculator run. A cell of a round other
# than warm is named with the round first ("cold chat"). After the load and after each cell a line "MTP store" gives the
# disk tier's size and the bytes of it kept in the page cache, and "MTP cgroup" the memory of the process's cgroup. Lines starting with "MTP T" give the seconds since the start.
using AnviLLM, GGUFForge, AMDGPU, Printf

const T0 = time()
stamp(what) = (@printf("MTP T %.1f s: %s\n", time() - T0, what); flush(stdout))

# Device free memory, printed so that a log shows how close a stage came to the card's limit.
function free_gib(stage)
    @printf("MTP free device memory %s: %.2f GiB\n", stage, AnviLLM.free_device_memory(AMDGPU.ROCBackend()) / 2^30)
    return flush(stdout)
end

function load(path, mtp, nmax)
    c = get(ENV, "CAL", "0")
    cal = c == "1" ? string(first(splitext(path)), ".experts.toml") : c == "0" ? nothing : c
    mib(k, d) = parse(Int, get(ENV, k, string(d)))
    predict = parse(Bool, get(ENV, "PREDICT", "0"))
    f = read_gguf(path)
    println("Threads.nthreads() = ", Threads.nthreads(), "; static ", mib("STATIC_MIB", 0), " MiB, cache ", mib("CACHE_MIB", 4096), " MiB, host ", mib("HOST_MIB", 0), " MiB, calibration ", cal, ", prediction ", predict, ", expert_mtp ", mtp, ", NMAX ", nmax); flush(stdout)
    t0 = time()
    m = load_model(
        f, ROCArray; nctx = 9000, expert_cache_mib = mib("CACHE_MIB", 4096), expert_static_mib = mib("STATIC_MIB", 0),
        expert_host_mib = mib("HOST_MIB", 0), expert_calibration = cal, expert_mtp = mtp, expert_predict = predict,
        draft_max = nmax, chunk = 512,
    )
    head = mtp ? AnviLLM.load_draft_head(f, ROCArray, m; shared = true) : nothing
    AMDGPU.synchronize()
    @printf("load %.1f s\n", time() - t0); flush(stdout)
    free_gib("after load")
    return f, m, head
end

const N = 64
const PASSES = parse(Int, get(ENV, "PASSES", "3"))

function plain_cell(m, prompt, ctx)
    st = ModelState(m, ROCArray; nctx = ctx + (PASSES + 1) * N + 16, chunk = 512)
    prefill!(st, m, prompt, 0)
    AMDGPU.synchronize()
    greedy!(st)
    out = Int[]
    rates = Float64[]
    pos = ctx
    for rep in 1:PASSES
        reset_offload_stats!(m)
        AMDGPU.synchronize()
        t0 = time()
        for i in 0:(N - 1)
            push!(out, Int(only(Array(st.row))))
            forward!(st, m, pos + i)
            greedy!(st)
        end
        AMDGPU.synchronize()
        dt = time() - t0
        pos += N
        s = offload_stats(m)
        rep > 1 && push!(rates, N / dt)
        rep > 1 && @printf("MTP plain pass %d: %.2f tok/s; demand_misses/token %.1f\n", rep, N / dt, s.demand_misses / N); flush(stdout)
    end
    release!(st)
    return out, rates
end

function spec_cell(sp, prompt, d)
    out = [AnviLLM.start!(sp, prompt)]
    rates, acc = Float64[], NamedTuple[]
    for rep in 1:PASSES
        reset_offload_stats!(sp.m)
        c0, d0, a0 = sp.cycles, sp.drafted, sp.accepted
        AMDGPU.synchronize()
        t0 = time()
        emitted = 0
        while emitted < N
            new = AnviLLM.cycle!(sp; nmax = d)
            append!(out, new)
            emitted += length(new)
        end
        AMDGPU.synchronize()
        dt = time() - t0
        s = offload_stats(sp.m)
        c, dr, a = sp.cycles - c0, sp.drafted - d0, sp.accepted - a0
        rep > 1 && (push!(rates, emitted / dt); push!(acc, (; c, dr, a)))
        rep > 1 && @printf("MTP d=%d pass %d: %.2f tok/s (%d tokens); accepted %d of %d drafted (%.3f), %.3f per cycle over %d cycles; demand_misses/token %.1f\n", d, rep, emitted / dt, emitted, a, dr, a / dr, a / c, c, s.demand_misses / emitted); flush(stdout)
    end
    return out, rates, acc
end

# Drops every page of the model file from the page cache (pages mapped into the process stay).
function drop_file_pages(path)
    return open(path) do io
        rc = ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), fd(io), 0, 0, 4)
        iszero(rc) || error("posix_fadvise(DONTNEED) of $path failed with $rc")
    end
end

# The memory of the process's cgroup: anon, shmem (the pinned host tier), file and mapped file pages, and memory.events.
function cgroup_line(what)
    cg = "/sys/fs/cgroup" * last(split(readchomp("/proc/self/cgroup"), ":"))
    isfile("$cg/memory.stat") || return nothing
    st = Dict(first(p) => parse(Int, last(p)) >> 20 for p in split.(eachline("$cg/memory.stat")))
    @printf("MTP cgroup %s: anon %d shmem %d file %d file_mapped %d MiB; events %s\n", what, st["anon"], st["shmem"], st["file"], st["file_mapped"], join(eachline("$cg/memory.events"), ", "))
    return flush(stdout)
end

function store_line(m, what)
    cgroup_line(what)
    store = m.offload.store
    isnothing(store) && return nothing
    disk = sum(store.gate_len[l] + store.up_len[l] + store.down_len[l] for l in axes(store.tier, 1), e in axes(store.tier, 2) if store.tier[l, e] == AnviLLM.TIER_DISK; init = 0)
    @printf("MTP store %s: disk tier %.2f GiB (%d experts), page cache kept for %d experts, %.2f GiB of %.2f GiB\n", what, disk / 2^30, count(==(AnviLLM.TIER_DISK), store.tier), length(store.cached), store.cached_bytes / 2^30, store.disk_cache_bytes / 2^30)
    return flush(stdout)
end

function main(path)
    mtp = get(ENV, "MTP", "1") == "1"
    nmax = parse(Int, get(ENV, "NMAX", "2"))
    cells = haskey(ENV, "CELLS") ? strip.(split(ENV["CELLS"], ",")) : nothing
    modes = strip.(split(get(ENV, "MODES", "warm"), ","))
    all(in(("cold", "warm", "abba")), modes) || error("MODES must list cold, warm or abba; got $modes")
    f, m, head = load(path, mtp, nmax)
    stamp("loaded")
    store_line(m, "after load")
    tok = GGUFTokenizer(f)
    src = joinpath(@__DIR__, "..", "..", "src")
    corpus = Int32.(tokenize(tok, read(joinpath(src, "model.jl"), String); add_special = false))
    other = Int32.(tokenize(tok, read(joinpath(src, "offload.jl"), String); add_special = false))
    runs = Tuple{String, Vector{Int32}}[]
    for (label, ctx) in (("1K", 1024), ("8K", 8192)), (kind, text) in (("same-prompt", corpus), ("other-prompt", other))
        length(text) >= ctx + 1 || error("$kind has $(length(text)) tokens; $(ctx + 1) are needed")
        push!(runs, ("$kind $label", text[1:ctx]))
    end
    haskey(ENV, "CHAT_IDS") && push!(runs, ("chat", parse.(Int32, split(read(ENV["CHAT_IDS"], String)))))
    isnothing(cells) || filter!(r -> first(r) in cells, runs)
    for mode in modes, (i, (name, prompt)) in enumerate(runs)
        cell = mode == "warm" ? name : "$mode $name"
        ctx = length(prompt)
        function run_plain()
            mode == "cold" && drop_file_pages(path)
            reset_offload_stats!(m)
            plain, prates = plain_cell(m, prompt, ctx)
            @printf("MTP RESULT %s plain: passes %s tok/s; tokens hash %s\n", cell, join((@sprintf("%.2f", r) for r in prates), ", "), repr(hash(plain))); flush(stdout)
            stamp("$cell plain")
            return plain
        end
        function run_spec()
            st = ModelState(m, ROCArray; nctx = ctx + (PASSES + 1) * N + 16, chunk = 512)
            ds = AnviLLM.DraftState(head, ROCArray; nctx = ctx + (PASSES + 1) * N + 16, chunk = 512)
            sp = AnviLLM.Speculator(m, head, st, ds; nmax)
            free_gib("after building the Speculator ($cell)")
            outs = map(1:nmax) do d
                mode == "cold" && drop_file_pages(path)
                out, rates, acc = spec_cell(sp, prompt, d)
                c, dr, a = sum(x -> x.c, acc), sum(x -> x.dr, acc), sum(x -> x.a, acc)
                @printf("MTP RESULT %s d=%d: passes %s tok/s; accepted %d of %d drafted (%.3f), %.3f per cycle\n", cell, d, join((@sprintf("%.2f", r) for r in rates), ", "), a, dr, a / dr, a / c); flush(stdout)
                stamp("$cell d=$d")
                out
            end
            release!(sp)
            release!(ds)
            release!(st)
            return outs
        end
        # ABBA: the first and last of every four cells run plain decoding first, the middle two the speculator first.
        spec_first = mtp && mode == "abba" && mod(i - 1, 4) in (1, 2)
        outs = spec_first ? run_spec() : nothing
        plain = run_plain()
        mtp && isnothing(outs) && (outs = run_spec())
        for (d, out) in enumerate(something(outs, []))
            n = length(plain)
            same = length(out) >= n && out[1:n] == plain
            @printf("MTP RESULT %s d=%d tokens equal plain over %d: %s\n", cell, d, n, same); flush(stdout)
            same || println("MTP MISMATCH at ", findfirst(i -> out[i] != plain[i], 1:min(n, length(out))), " (lengths ", length(out), " ", n, ")"); flush(stdout)
        end
        store_line(m, "after $cell")
    end
    isnothing(head) || release!(head)
    return release!(m)
end

main(ARGS[1])
