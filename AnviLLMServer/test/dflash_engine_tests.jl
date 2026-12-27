# Engines that draft with a DFlash drafter, on the device ANVILLM_TEST_BACKEND names ("cpu" runs them on the host).
@testmodule DFlashEngine begin
    using AnviLLM, AnviLLMServer, GGUFForge, Random
    const S = AnviLLMServer

    const BACKEND = get(ENV, "ANVILLM_TEST_BACKEND", "amdgpu")
    # Elsewhere the device package's extension sets the device as it loads, as at server startup.
    BACKEND == "cpu" ? (S.DEVICE[] = Array) : withenv(S.load_device_package, "ANVILLM_DEVICE" => BACKEND)

    # The 15 tokens of the target's bigram: the letters a to o, which the byte-level vocabulary below gives one token each.
    const C = Int.(collect('a':'o'))

    # Per quantized format: the block's bytes, the offset of its Float16 scales and their values.
    const QSCALES = Dict(
        :Q4_0 => (18, 0, Float16[0.01]), :Q8_0 => (34, 0, Float16[5.0e-4]), :Q4_K => (144, 0, Float16[2.0e-4, 2.0e-4]),
        :Q5_K => (176, 0, Float16[2.0e-4, 2.0e-4]), :Q6_K => (210, 208, Float16[5.0e-5]), :Q2_K => (84, 80, Float16[5.0e-3, 5.0e-3]),
    )

    # Every tensor of `f` filled with random values that keep each sublayer's output of order one.
    function randomize!(f, rng)
        for info in f.tensor_infos
            name = info.name
            meta = GGUFForge.tensor_meta(f, name)
            raw = GGUFForge.raw_tensor_bytes(f, name)
            if meta.dtype === :Float32
                s = occursin(r"_(q|k)_norm", name) ? 2.5f0 : 1.0f0
                reinterpret(Float32, raw) .= s .* (1 .+ 0.3f0 .* randn(rng, Float32, length(raw) ÷ 4))
            elseif haskey(QSCALES, meta.dtype)
                bytes, at, scales = QSCALES[meta.dtype]
                rand!(rng, raw)
                for b in 0:(length(raw) ÷ bytes - 1)
                    raw[b * bytes .+ at .+ (1:(2 * length(scales)))] .= reinterpret(UInt8, scales)
                end
            else
                s = occursin("conv_proj", name) ? 0.02f0 : occursin("hidden", name) ? 0.05f0 : 0.5f0
                reinterpret(UInt16, raw) .= UInt16.(reinterpret.(UInt32, s .* randn(rng, Float32, length(raw) ÷ 2)) .>> 16)
            end
        end
        return f
    end

    # The synthetic muse-glimmer target as a bigram over `C`: its layers' matrices are zero, so the stream is the
    # normalized embedding row; token `C[d]` has the embedding `e_d`, output row `f[C[d]]` is `e_d`, so after `C[d]`
    # the largest logit is `f[C[d]]`'s. Its vocabulary is GPT-2's byte alphabet (token `b` is byte `b`) and 256 control
    # tokens, and its chat template writes the messages' contents, so a prompt of letters is those letters' tokens.
    function target_file(f)
        g = first(AnviLLM.synthetic_ggufs(Val(Symbol("muse-glimmer"))))
        big = ("token_embd.weight", "output.weight")
        ts = [(i.name, i.name in big ? :Float32 : GGUFForge.tensor_meta(g, i.name).dtype, collect(Int, i.dims)) for i in g.tensor_infos]
        md = copy(g.metadata)
        md["tokenizer.ggml.model"] = "gpt2"
        md["tokenizer.ggml.pre"] = "qwen35"
        md["tokenizer.ggml.tokens"] = [string.(AnviLLM.BYTE_CHARS); ["<|f$i|>" for i in 256:511]]
        md["tokenizer.ggml.token_type"] = Int32[fill(1, 256); fill(3, 256)]
        md["tokenizer.ggml.merges"] = ["<|f256|> <|f257|>"]
        md["tokenizer.ggml.eos_token_id"] = UInt32(510)
        md["tokenizer.chat_template"] = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        t = AnviLLM.synthetic_gguf(md, ts)
        E = reshape(reinterpret(Float32, GGUFForge.raw_tensor_bytes(t, "token_embd.weight")), 256, :)
        O = reshape(reinterpret(Float32, GGUFForge.raw_tensor_bytes(t, "output.weight")), 256, :)
        fill!(E, 0)
        fill!(O, 0)
        for (d, c) in enumerate(C)
            E[d, c + 1] = 1
            O[d, f[c] + 1] = 1
        end
        E[16, 511 + 1] = 1
        return t
    end

    # Files in `dir`: the target, and a drafter of random weights with a sliding layer (a ring of `6 + chunk - 1` cells)
    # and a full one, so that its drafts depend on the cells it holds; `kw` go to `dflash_synthetic`, and `block` sets its
    # block size. The bigram follows a random cycle through `C`.
    function files(dir; seed = 1, block = nothing, kw...)
        rng = Xoshiro(seed)
        cyc = shuffle(rng, C)
        f = Dict(cyc[i] => cyc[mod1(i + 1, 15)] for i in 1:15)
        target = AnviLLM.write_synthetic_gguf(joinpath(dir, "target.gguf"), target_file(f))
        df = AnviLLM.dflash_synthetic(; sliding = (true, false), kw...)
        isnothing(block) || (df.metadata["dflash.block_size"] = UInt32(block))
        drafter = AnviLLM.write_synthetic_gguf(joinpath(dir, "drafter.gguf"), randomize!(df, rng))
        return (; target, drafter, f, cyc)
    end

    engine(fs; ctx, chunk = 8, kw...) = S.Engine(fs.target; ctx, chunk, draft = fs.drafter, draft_max = 3, fit_ctx = () -> ctx, kw...)

    # A greedy request for `text`, of at most `max_tokens` tokens.
    request(text; max_tokens = 12, kw...) = Dict{String, Any}("messages" => [Dict("role" => "user", "content" => text)], "max_tokens" => max_tokens, "temperature" => 0, (String(k) => v for (k, v) in kw)...)

    # Runs `body` on `e` and returns the completion and how many tokens the speculator drafted for it (its counts start
    # at zero with each request it decodes).
    function run!(e, body)
        c = S.complete(e, body, S.gen_spec(body))
        return c, e.draft.speculator.drafted
    end

    # The drafter's cells of the positions `0:length(e.held) - 1` that its rings hold, its injected length and the lattice
    # of its last block.
    function drafter_view(e)
        ds = e.draft.state
        E = length(ds.caches[1].k) ÷ ds.caches[1].nslots
        cells = Dict{Tuple{Int, Int}, Vector{Float32}}()
        for (l, c) in enumerate(ds.caches)
            K, V = Float32.(Array(c.k)), Float32.(Array(c.v))
            for p in 0:(length(e.held) - 1)
                s = p % c.nslots
                ds.slot_pos[l][s + 1] == p && (cells[(l, p)] = [K[(s * E + 1):((s + 1) * E)]; V[(s * E + 1):((s + 1) * E)]])
            end
        end
        return (; cells, valid = ds.valid[], lat = Array(ds.blk.lat))
    end

    # Two runs that put the same positions through chunks of other widths (each at most `COLS_MAX`) give each cell the
    # same inputs, but `matvec_cols!` splits a product's sums by the number of columns, so their values may differ by
    # rounding. The tolerances are empirical: the measured differences are 0 on the CPU, for cells and lattice alike.
    # They allow two Float16 ulps of the largest cell, the cells' own rounding plus as much again, and the same relative
    # difference in the lattice the block computes from those cells. The primary check is that both runs draft the same
    # number of tokens.
    const CELL_TOL = 2 * eps(Float16)
    const LAT_TOL = 2 * eps(Float16)

    # Whether two views hold the same positions, cells within `CELL_TOL` of the largest of each other, and lattices
    # within `LAT_TOL`.
    function same_view(a, b)
        keys(a.cells) == keys(b.cells) && a.valid == b.valid || return false
        scale = maximum(v -> maximum(abs, v), values(a.cells))
        all(k -> maximum(abs, a.cells[k] .- b.cells[k]) <= CELL_TOL * scale, keys(a.cells)) || return false
        return maximum(abs, a.lat .- b.lat) <= LAT_TOL * maximum(abs, a.lat)
    end
end

@testitem "a request resumed from a snapshot, a checkpoint or the prompt cache drafts what a fresh run of the same prefix drafts" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    fs = D.files(mktempdir())
    # `n` letters of the bigram's cycle from its `from`th, and three letters that break it.
    word(n, from = 1) = String(Char.(fs.cyc[mod1.(from:(from + n - 1), 15)]))
    other = String(Char.(fs.cyc[[7, 8, 9]]))
    # Runs `requests` on `e`; the last one resumes as `kind` says. Then runs the last one again from an empty state and
    # compares what it drafted, the drafter's cells and its last lattice, within `same_view`'s bounds.
    function check(e, kind, requests...)
        @test e.state.pre.chunk <= AnviLLM.COLS_MAX
        for r in requests[1:(end - 1)]
            D.run!(e, r)
        end
        _, drafted = D.run!(e, last(requests))
        @test e.resumed == kind
        got, held = D.drafter_view(e), copy(e.held)
        S.invalidate!(e)
        isnothing(e.prompt_cache) || empty!(e.prompt_cache.entries)
        _, fresh = D.run!(e, last(requests))
        @test e.resumed == (:none, 0)
        @test drafted > 0 && drafted == fresh
        @test e.held == held
        @test D.same_view(got, D.drafter_view(e))
        return nothing
    end
    # The snapshot one token before the end of the first prompt: the second request differs from there.
    e = D.engine(fs; ctx = 256)
    check(e, (:snapshot, 19), D.request(word(20)), D.request(word(19) * other))
    # The prompt cache: the second request shares nothing with the first, which is parked; the third extends the first.
    S.invalidate!(e)
    check(e, (:state, 31), D.request(word(20)), D.request(word(20, 8)), D.request(word(36)))
    close(e)
    # A checkpoint during the first prompt, without snapshots.
    e = D.engine(fs; ctx = 256, snapshots = 0, checkpoint_min_step = 8, ctx_checkpoints = 8)
    check(e, (:checkpoint, 16), D.request(word(40)), D.request(word(30) * other))
    close(e)
end

@testitem "restoring a snapshot, a checkpoint or a cached prompt puts the drafter's saved cells back bit for bit" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    fs = D.files(mktempdir())
    word(n) = String(Char.(fs.cyc[mod1.(1:n, 15)]))
    # Overwrites the drafter's cells and records: those of its sliding layers, which snapshots hold, or with `full` all.
    function scramble!(ds; full = false)
        for (c, r) in zip(ds.caches, ds.slot_pos)
            full || c.nslots < ds.ctx || continue
            fill!(c.k, 7)
            fill!(c.v, 7)
            fill!(r, -1)
        end
        ds.valid[] = 0
        return nothing
    end
    # Restores `point` and compares the drafter with the drafter part of its snapshot: the sliding layers' cells and
    # records, the records past the point forgotten.
    function check_point(e, point)
        ds, saved = e.draft.state, point.snap.saved[2]
        scramble!(ds)
        S.restore_point!(e, point)
        for (l, c) in enumerate(ds.caches)
            c.nslots < ds.ctx || continue
            @test Array(c.k) == Array(saved.caches[l].k) && Array(c.v) == Array(saved.caches[l].v)
            @test ds.slot_pos[l] == map(p -> p >= point.pos ? -1 : p, saved.slot_pos[l])
        end
        @test ds.valid[] == min(saved.valid, point.pos)
        return nothing
    end
    e = D.engine(fs; ctx = 256)
    D.run!(e, D.request(word(20)))
    check_point(e, e.saved[end])
    # A cached prompt: every layer's cells of the positions it holds, as the drafter had them.
    want = D.drafter_view(e)
    S.park!(e, e.prompt_cache)
    scramble!(e.draft.state; full = true)
    S.unpark!(e, e.prompt_cache, e.prompt_cache.entries[end])
    got = D.drafter_view(e)
    @test got.cells == want.cells && got.valid == want.valid
    close(e)
    e = D.engine(fs; ctx = 256, snapshots = 0, checkpoint_min_step = 8, ctx_checkpoints = 8)
    D.run!(e, D.request(word(40)))
    @test length(e.checkpoints) >= 2
    check_point(e, e.checkpoints[1])
    close(e)
end

@testitem "a DFlash request cancelled in a cycle falls back, and one that fails is forgotten" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    fs = D.files(mktempdir())
    word(n) = String(Char.(fs.cyc[mod1.(1:n, 15)]))
    e = D.engine(fs; ctx = 256)
    body = D.request(word(30); max_tokens = 20)
    # The reply `body` gets from an empty state, which each request below must still get.
    want, drafted = D.run!(e, body)
    @test drafted > 0
    full = copy(e.held)
    # The 6th token of the reply arrives within a cycle: cycles take up to 4 tokens.
    stop(err) = (k = Ref(0); _ -> ((k[] += 1) == 6 && throw(err)))
    S.invalidate!(e)
    empty!(e.prompt_cache.entries)
    @test_throws S.Cancelled S.complete(e, body, S.gen_spec(body); on_reply = stop(S.Cancelled()))
    # The state is back at its latest snapshot, a prefix of the prompt and the reply so far, and the drafter holds it.
    @test 0 < length(e.held) < 30 + 6 && e.held == full[1:length(e.held)]
    @test e.draft.state.valid[] == length(e.held)
    again, _ = D.run!(e, body)
    @test again.reply.content == want.reply.content
    # Any other error forgets the state, and the drafter's with it.
    @test_throws "a test failure" S.complete(e, body, S.gen_spec(body); on_reply = stop(ErrorException("a test failure")))
    @test isempty(e.held) && isempty(e.saved) && isempty(e.checkpoints)
    again, drafted_again = D.run!(e, body)
    @test e.resumed == (:none, 0)
    @test again.reply.content == want.reply.content && drafted_again == drafted
    close(e)
end

@testitem "a restore that fails part way forgets the state and the drafter's" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    fs = D.files(mktempdir())
    word(n) = String(Char.(fs.cyc[mod1.(1:n, 15)]))
    e = D.engine(fs; ctx = 256)
    body = D.request(word(30); max_tokens = 20)
    want, drafted = D.run!(e, body)
    # The request shares 40 tokens with the state, which resumes from the snapshot at the end of the prompt. That
    # snapshot's drafter part is made too long for its cache: restoring it puts the target back, then fails on the drafter.
    other = D.request(word(40) * String(Char.(fs.cyc[[9, 10, 11]])); max_tokens = 5)
    s = e.saved[findlast(s -> s.pos <= 40, e.saved)]
    saved = s.snap.saved[2]
    caches = saved.caches
    l = findfirst(c -> c.nslots < e.draft.state.ctx, e.draft.state.caches)
    saved.caches = Base.setindex(caches, AnviLLM.KVCache(vcat(caches[l].k, caches[l].k), caches[l].v, caches[l].nslots), l)
    @test_throws BoundsError S.complete(e, other, S.gen_spec(other))
    saved.caches = caches
    @test isempty(e.held) && isempty(e.saved) && isempty(e.checkpoints)
    again, drafted_again = D.run!(e, body)
    @test e.resumed == (:none, 0)
    @test again.reply.content == want.reply.content && drafted_again == drafted
    close(e)
end

@testitem "a speculative request after a plain one drafts" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    fs = D.files(mktempdir())
    word(n) = String(Char.(fs.cyc[mod1.(1:n, 15)]))
    # Runs `second` after `first` and from an empty state, and compares the drafter's cells, as in the resume item.
    function check(e, kind, first, second)
        first()
        _, drafted = D.run!(e, second)
        @test e.resumed == kind
        got, held = D.drafter_view(e), copy(e.held)
        S.invalidate!(e)
        _, fresh = D.run!(e, second)
        @test drafted > 0 && drafted == fresh
        @test e.held == held
        @test D.same_view(got, D.drafter_view(e))
        return nothing
    end
    # Token probabilities: the first reply is decoded without the drafter, and the state falls back to the prompt's snapshot.
    e = D.engine(fs; ctx = 256)
    check(e, (:state, 9), () -> D.run!(e, D.request(word(10); n_probs = 2)), D.request(word(30)))
    # Steps run outside the speculator leave the state holding 4 tokens the drafter was not given. A target with
    # sliding-window rings continues from the snapshot at the end of the reply, which holds the drafter's state too.
    function uncaptured!(e)
        D.run!(e, D.request(word(10)))
        for _ in 1:4
            t = Int32(fs.f[e.held[end]])
            AnviLLM.forward!(e.state, e.model, t, length(e.held))
            push!(e.held, t)
        end
        @test e.draft.state.valid[] == length(e.held) - 4
        return nothing
    end
    S.invalidate!(e)
    @test AnviLLM.snapshot_nbytes(e.state) > 0
    check(e, (:snapshot, 21), () -> uncaptured!(e), D.request(word(30)))
    close(e)
    # A context within the target's window leaves no ring: the state rolls back by position and runs the uncaptured tokens again.
    e = D.engine(fs; ctx = 64)
    @test iszero(AnviLLM.snapshot_nbytes(e.state))
    check(e, (:state, 21), () -> uncaptured!(e), D.request(word(30)))
    close(e)
end

@testitem "a DFlash engine with the default lookup loads and drafts" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    # A lookup's drafts may be longer than the drafter's block: the block drafts at most `draft_max` tokens, the lookup
    # up to its own limit. Without a chunk matmul a state's chunk holds at most 16 positions, so there the engine asks for 8 and a block of 4 stands in for the drafter's
    # 16 against the default lookup's 48.
    small = !AnviLLM.has_chunk_matmul(AnviLLM.weight_backend(S.device()))
    fs = D.files(mktempdir(); block = small ? 4 : nothing)
    lookup = small ? AnviLLM.Lookup(["ngram-simple"]; spec_ngram_simple_size_n = 4, spec_ngram_simple_size_m = 6) : AnviLLM.Lookup(["ngram-simple"])
    e = D.engine(fs; ctx = 256, chunk = small ? 8 : 64, lookup)
    sp = e.draft.speculator
    @test (sp.nmax, sp.mtp_max) == (AnviLLM.lookup_limit(lookup), 3)
    @test sp.nmax >= sp.head.block_size
    word(n) = String(Char.(fs.cyc[mod1.(1:n, 15)]))
    # The prompt repeats nothing until its cycle comes round again: the drafter drafts first, then the lookup. ngram-simple
    # drafts only from a history longer than n + m + 1 tokens: 11 with the small lookup, 61 for the default lookup.
    ntok = small ? 30 : 80
    c, drafted = D.run!(e, D.request(word(10); max_tokens = ntok))
    @test c.reply.content == word(10 + ntok)[11:end]
    @test sp.lookup_drafted > 0 && drafted - sp.lookup_drafted > 0
    close(e)
    # The settings out of range, by name.
    @test_throws "draft_max = 4 drafts and the last token do not fit the DFlash drafter's block of 4; the most is 3" D.engine(D.files(mktempdir(); block = 4); ctx = 256, draft_max = 4)
    @test_throws "the lookup's longest draft, 8 tokens, must be less than chunk = 8" D.engine(fs; ctx = 256, lookup = AnviLLM.Lookup(["ngram-simple"]; spec_ngram_simple_size_n = 4, spec_ngram_simple_size_m = 8))
    @test_throws "draft_max = 8 must be less than chunk = 8" D.engine(fs; ctx = 256, draft_max = 8)
    # Without a drafter or a lookup nothing drafts, so `draft_max` does not bound the chunk; a lookup alone is named as such.
    close(S.Engine(fs.target; ctx = 256, chunk = 1, fit_ctx = () -> 256))
    small = AnviLLM.Lookup(["ngram-simple"]; spec_ngram_simple_size_n = 2, spec_ngram_simple_size_m = 2)
    @test_throws "the lookup's longest draft, 2 tokens, must be less than chunk = 2" S.Engine(fs.target; ctx = 256, chunk = 2, lookup = small, fit_ctx = () -> 256)
end

@testitem "a warmed-up DFlash engine with a lookup drafts as a fresh one" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    fs = D.files(mktempdir())
    lookup() = AnviLLM.Lookup(["ngram-mod"]; spec_ngram_mod_n_match = 1, spec_ngram_mod_n_min = 1, spec_ngram_mod_n_max = 2)
    # The fields of a lookup's drafters, as values that compare with `==`.
    plain(x::Union{Number, Symbol, AbstractString, Nothing}) = x
    plain(x::Union{AbstractArray, Tuple}) = map(plain, x)
    plain(x) = map(n -> plain(getfield(x, n)), fieldnames(typeof(x)))
    fresh = D.engine(fs; ctx = 256, lookup = lookup())
    e = S.warm!(D.engine(fs; ctx = 256, lookup = lookup()))
    @test isempty(e.held) && isempty(e.saved) && isempty(e.checkpoints)
    @test plain(e.draft.speculator.lookup) == plain(fresh.draft.speculator.lookup)
    @test Array(e.draft.speculator.pending) == Array(fresh.draft.speculator.pending)
    word = String(Char.(fs.cyc[mod1.(1:10, 15)]))
    c, drafted = D.run!(e, D.request(word; max_tokens = 20))
    want, want_drafted = D.run!(fresh, D.request(word; max_tokens = 20))
    @test c.reply.content == want.reply.content
    @test drafted == want_drafted > 0
    close(e)
    close(fresh)
end

@testitem "memory_layout counts a dflash drafter's ring and tables" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    # The synthetic drafter's formats, and those of a mixed-quantization file (Q4_0 convolutions and selector tables).
    mixed = (; attn = :Q4_0, ffn = :Q2_K, fc = :Q4_0, conv = :Q4_0, hidden = Symbol("Core.BFloat16"), tables = :Q4_0)
    ctx, chunk, snapshots = 256, 8, 2
    # The device bytes of an object's arrays.
    nbytes(x::AbstractArray) = isbitstype(eltype(x)) ? sizeof(x) : sum(nbytes, x; init = 0)
    nbytes(x::Union{Tuple, NamedTuple}) = sum(nbytes, x; init = 0)
    nbytes(x::Union{Number, Symbol, Nothing}) = 0
    nbytes(x) = sum(f -> nbytes(getfield(x, f)), fieldnames(typeof(x)); init = 0)
    # A layer's `q`, `k`, `v` and `kv` are views of its `qkv` where that is present.
    nbytes(L::AnviLLM.DFlashLayer) = nbytes(L.vecs) + nbytes(isnothing(L.mats.qkv) ? L.mats : Base.structdiff(L.mats, NamedTuple{(:q, :k, :v, :kv)}))
    for fs in (D.files(mktempdir()), D.files(mktempdir(); rank = 32, types = mixed))
        tf, df = AnviLLM.read_split_gguf(fs.target), AnviLLM.read_split_gguf(fs.drafter)
        layout(; kw...) = S.memory_layout(tf; chunk, snapshots, draft_max = 3, kw...)
        base, with = layout(head = false), layout(draft = df, head = true)
        m = AnviLLM.load_model(tf, S.DEVICE[]; nctx = ctx, warm = false)
        head = AnviLLM.load_dflash(df, S.DEVICE[], m)
        st = AnviLLM.ModelState(m, S.DEVICE[]; nctx = ctx, chunk, capture = head.target_layers)
        ds = AnviLLM.DFlashState(head, m; ctx, chunk)
        # The weights: the drafter's own tensors, its selector tables among them.
        @test with.weights - base.weights == nbytes((head.layers, head.fc, head.selector, head.enc_norm, head.out_norm))
        @test with.weights - base.weights > nbytes(head.selector) > 0
        # The state: every cache, the ring in each snapshot as well, the capture, and the inject and block buffers with
        # their matmul scratch.
        rings = sum(c -> c.nslots < ctx ? sizeof(c.k) + sizeof(c.v) : 0, ds.caches)
        @test rings > 0
        state = nbytes(ds.caches) + nbytes((ds.g, ds.k, ds.v, ds.pos, ds.packed)) + nbytes(ds.blk) + sizeof(st.pre.cap)
        # Those are all of the drafter state's arrays but its host records.
        @test nbytes(ds) == state - sizeof(st.pre.cap) + nbytes(ds.slot_pos)
        @test S.state_bytes(with, ctx) - S.state_bytes(base, ctx) == state + snapshots * rings
        @test with.per_position - base.per_position == sum(c -> c.nslots < ctx ? 0 : (sizeof(c.k) + sizeof(c.v)) ÷ ctx, ds.caches)
        # A snapshot: the rings and their records, as the engine's snapshots take them.
        @test with.snapshot - base.snapshot == AnviLLM.snapshot_nbytes(st, ds) - AnviLLM.snapshot_nbytes(st)
        foreach(AnviLLM.release!, (ds, st, head, m))
    end
end

@testitem "the router: a DFlash drafter's override file, spec_type, clamp and block options" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    import TOML
    const S = AnviLLMServer
    D = DFlashEngine
    cpu = D.BACKEND == "cpu"

    # A models directory holding the target as `m.gguf` and the override file `m.anvillm.toml`; the drafter stays outside it.
    function entry(fs, override; log = devnull)
        dir = mktempdir()
        symlink(fs.target, joinpath(dir, "m.gguf"))
        open(io -> TOML.print(io, Dict{String, Any}("ctx" => 256, override...)), joinpath(dir, "m.anvillm.toml"), "w")
        return only(S.discover_models(dir; chunk = 8, log))
    end

    fs = D.files(mktempdir(); block = 4)
    # A `draft` without `draft_max` proposes the CLI's default of 2 tokens, whatever the architecture's default is.
    e = entry(fs, Dict("draft" => fs.drafter))
    @test isnothing(e.error) && e.draft == fs.drafter && e.draft_max == 2
    # `spec_type` names the drafter's type; without it the drafter is dropped, as a draft head is.
    e = entry(fs, Dict("draft" => fs.drafter, "spec_type" => "draft-dflash"))
    @test isnothing(e.error) && e.draft == fs.drafter && e.draft_max == 2
    e = entry(fs, Dict("draft" => fs.drafter, "spec_type" => "ngram-simple"))
    @test isnothing(e.error) && isnothing(e.draft)
    # `draft_max = 0` turns speculation off: no drafter and no lookup.
    log = IOBuffer()
    over = Dict("draft" => fs.drafter, "draft_max" => 0, "spec_type" => "draft-dflash,ngram-simple", "spec_ngram_simple_size_n" => 3, "draft_min" => 1, "draft_p_cum" => 0.2)
    e = entry(fs, over; log)
    @test isnothing(e.error) && isnothing(e.draft) && isnothing(e.spec_type) && isempty(e.draft_options)
    @test occursin(r"model m: draft_max = 0 turns speculation off; ignoring spec_type, spec_ngram_simple_size_n, draft_min, draft_p_cum in .*m\.anvillm\.toml", String(take!(log)))
    entry(fs, Dict("draft" => fs.drafter, "draft_max" => 0); log)
    @test !occursin("turns speculation off", String(take!(log)))
    @test occursin("draft_max must be a non-negative integer", entry(fs, Dict("draft_max" => -1)).error)
    e = entry(fs, Dict("draft" => false, "spec_type" => "draft-dflash"))
    @test e.error == "spec_type names a DFlash drafter, but $(e.path) has no draft file (set draft in the override file)"
    plain = D.files(mktempdir(); block = 4, selector = false)
    # A drafter of another variant leaves its model out of the listing, naming the variant in the log.
    log = IOBuffer()
    dir = mktempdir()
    symlink(fs.target, joinpath(dir, "m.gguf"))
    open(io -> TOML.print(io, Dict{String, Any}("ctx" => 256, "draft" => plain.drafter)), joinpath(dir, "m.anvillm.toml"), "w")
    @test isempty(S.discover_models(dir; chunk = 8, log))
    @test occursin("the DFlash drafter is the DFLASH variant; only DFLASH2 is supported", String(take!(log)))

    # A draft_max beyond the block is clamped at discovery, with a warning naming the setting and the model.
    e = @test_logs (:warn, r"draft_max in the override file of model m is 10, which does not fit.*block of 4; using 3") entry(fs, Dict("draft" => fs.drafter, "draft_max" => 10))
    @test e.draft_max == 3

    # The block options reach the speculator; a draft head or no draft refuses them.
    over = Dict("draft" => fs.drafter, "draft_min" => 1, "draft_p_min" => 0.5, "draft_p_cum" => 0.25, "draft_sampling" => "probabilistic")
    e = entry(fs, over)
    @test e.draft_options == (; draft_min = 1, draft_p_min = 0.5, draft_p_cum = 0.25, draft_sampling = :probabilistic)
    engine = S.load_engine(e; chunk = 8, free = () -> 1 << 40)
    try
        sp = engine.draft.speculator
        @test (sp.n_min, sp.p_min, sp.p_cum, sp.probabilistic) == (1, 0.5, 0.25, true)
        args = S.router_models_json(S.Router([e], identity; log = devnull))["data"][1]["status"]["args"]
        i = findfirst(==("--spec-draft-p-cum"), args)
        @test !isnothing(i) && args[i + 1] == "0.25"
    finally
        close(engine)
    end
    # Without draft_p_min and draft_p_cum a block stops at DFLASH_P_MIN and DFLASH_P_CUM; a draft_p_min alone (0.5 or 0)
    # keeps p_cum at 0, so it stops by p_min alone.
    for (over, want) in ((Dict("draft" => fs.drafter), (S.DFLASH_P_MIN, S.DFLASH_P_CUM)), (Dict("draft" => fs.drafter, "draft_p_min" => 0.5), (0.5, 0.0)), (Dict("draft" => fs.drafter, "draft_p_min" => 0), (0.0, 0.0)), (Dict("draft" => fs.drafter, "draft_p_cum" => 0.3), (S.DFLASH_P_MIN, 0.3)))
        engine = S.load_engine(entry(fs, over); chunk = 8, free = () -> 1 << 40)
        try
            @test (engine.draft.speculator.p_min, engine.draft.speculator.p_cum) == want
        finally
            close(engine)
        end
    end
    @test (S.DFLASH_P_MIN, S.DFLASH_P_CUM) == (0.0, 0.2)
    e = entry(fs, Dict("draft" => fs.target, "draft_min" => 1))
    @test occursin("apply to a DFlash drafter", e.error) && occursin("a draft head", e.error)
    e = entry(fs, Dict("draft" => false, "draft_min" => 1))
    @test occursin("draft_min needs a draft file", e.error)
    # `--draft-max 0` turns speculation off, with the drafter and the lookup named or not.
    @test S.speculation_options(fs.drafter, 0, "draft-dflash,ngram-simple", (; spec_ngram_simple_size_n = 3)) == (nothing, 1, nothing, (;))
    @test S.speculation_options(fs.drafter, 2, "draft-dflash", (;)) == (fs.drafter, 2, "draft-dflash", (;))
    # A drafter that is not the DFLASH2 variant is refused without `spec_type` too.
    @test_throws "the drafter is the DFLASH variant; only DFLASH2 is supported" S.Engine(fs.target; ctx = 256, chunk = 8, draft = plain.drafter, fit_ctx = () -> 256)
    @test_throws "the drafter is the DFLASH variant" S.serve(fs.target; draft = plain.drafter, ctx = 256, chunk = 8, port = 1)
    @test_throws "need a draft file" S.Engine(fs.target; ctx = 256, chunk = 8, draft_p_min = 0.1, fit_ctx = () -> 256)
    @test_throws "apply to a DFlash drafter" S.Engine(fs.target; ctx = 256, chunk = 8, draft = fs.target, draft_min = 1, fit_ctx = () -> 256)
end

@testitem "context shift is judged by the chunk the state holds, not the chunk requested" setup = [DFlashEngine] begin
    using AnviLLM, AnviLLMServer
    const S = AnviLLMServer
    D = DFlashEngine
    # The synthetic target's sliding layers have a window of 64. A request for a chunk of 512 is capped without a chunk
    # matmul, and the state's ring is `window + held - 1` positions; a context just above it cannot shift.
    held = AnviLLM.state_chunk(AnviLLM.weight_backend(S.device()), 512, false)
    fs = D.files(mktempdir())
    @test_throws "keep a ring of $(64 + held - 1) positions" S.Engine(fs.target; ctx = 64 + held, chunk = 512, context_shift = true, fit_ctx = () -> 64 + held)
    @test_throws "keep a ring of $(64 + held - 1) positions" S.Engine(fs.target; ctx = 64 + held, chunk = 512, context_shift = true)
end
