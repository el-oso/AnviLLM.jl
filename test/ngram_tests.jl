# The lookup drafters against what llama.cpp's common/ngram-map.cpp, ngram-mod.cpp and
# ngram-cache.cpp produce for the same history. Each expected draft below was worked out by
# hand from that code (positions are its 0-based `tokens[i]`). These items run on the host only.

@testitem "ngram-simple: the tokens after the latest earlier match, none from position 0 or when short" begin
    using AnviLLM
    const AL = AnviLLM
    d = AL.NgramSimple(2, 3)
    out = Int[]
    # tokens[0:7] = 0 1 2 3 4 5 9 1, sampled 2: the pattern (1, 2) is at 1; 3 tokens follow it.
    @test AL.lookup_draft!(out, d, [0, 1, 2, 3, 4, 5, 9, 1, 2]) == [3, 4, 5]
    # A match at position 0 is no match.
    @test isempty(AL.lookup_draft!(out, d, [1, 2, 3, 4, 5, 9, 1, 2]))
    # The latest earlier match counts: (1, 2) at 1 and at 6, drafted from 6.
    @test AL.lookup_draft!(out, d, [0, 1, 2, 3, 4, 5, 1, 2, 8, 9, 1, 2]) == [8, 9, 1]
    # A draft shorter than n (here 1 token left after the match) is dropped.
    @test isempty(AL.lookup_draft!(out, d, [0, 0, 0, 0, 0, 4, 5, 4, 5]))
    # n + m + 1 tokens are needed.
    @test isempty(AL.lookup_draft!(out, d, [0, 1, 2, 3, 4, 1, 2]))
    @test AL.lookup_draft!(out, AL.NgramSimple(12, 48), vcat(0, 1:100, 1:12)) == collect(13:60)
end

@testitem "ngram-map-k: the key's continuation, shortened to what the last draft kept" begin
    using AnviLLM
    const AL = AnviLLM
    d = AL.NgramMap(2, 3, 1; key_only = true)
    out = Int[]
    prompt = [0, 1, 2, 3, 4, 5, 9, 1]
    AL.lookup_begin!(d, prompt)
    # The key (1, 2) is at 1: its 3 following tokens.
    @test AL.lookup_draft!(out, d, [prompt; 2]) == [3, 4, 5]
    @test d.last_draft_created && length(d.keys) == 1 && d.keys[1].key_num == 1
    AL.lookup_accept!(d, 1)
    # The next draft for the key is as long as the last one was kept.
    @test AL.lookup_draft!(out, d, [prompt; 2; 8; 1; 2]) == [3]
    @test d.keys[1].key_num == 2
    # A key whose last draft kept nothing drafts nothing from then on, though the draft counts as made.
    AL.lookup_accept!(d, 0)
    @test isempty(AL.lookup_draft!(out, d, [prompt; 2; 8; 1; 2; 7; 1; 2]))
    @test d.last_draft_created && d.keys[1].key_num == 3
    # No draft, and none recorded, before 2n + m tokens.
    @test isempty(AL.lookup_draft!(out, d, [1, 2, 3, 4, 5, 6]))
    @test !d.last_draft_created
end

@testitem "ngram-map-k4v: values counted, a clear majority needed, the latest match drafted" begin
    using AnviLLM
    const AL = AnviLLM
    out = Int[]
    # Key (1, 2) is followed by (5, 6) at 1 and 5 and by (7, 8) at 9: (5, 6) has 2 of 3.
    prompt = [0, 1, 2, 5, 6, 1, 2, 5, 6, 1, 2, 7, 8, 1]
    d = AL.NgramMap(2, 2, 2; key_only = false)
    AL.lookup_begin!(d, prompt)
    # One hit is under min_hits.
    @test isempty(AL.lookup_draft!(out, d, [prompt; 2]))
    @test !d.last_draft_created && d.keys[1].key_num == 1
    # The draft is what follows the latest earlier place of the key (7, 8), not the commonest value.
    @test AL.lookup_draft!(out, d, [prompt; 2; 9; 1; 2]) == [7, 8]
    key = d.keys[1]
    @test key.key_num == 2 && key.stat_idx == 9
    @test [(v.value_idx, v.value_num) for v in key.values] == [(3, 2), (11, 1), (0, 0), (0, 0)]
    @test d.last_draft_key == 1 && d.last_draft_value == 1
    AL.lookup_accept!(d, 1)
    @test key.values[1].n_accepted == 1

    # Two values with one occurrence each: neither is twice the other, no draft.
    prompt = [0, 1, 2, 5, 6, 1, 2, 7, 8, 3, 4, 3, 1]
    d = AL.NgramMap(2, 2, 2; key_only = false)
    AL.lookup_begin!(d, prompt)
    @test isempty(AL.lookup_draft!(out, d, [prompt; 2]))
    @test isempty(AL.lookup_draft!(out, d, [prompt; 2; 9; 1; 2]))
    @test [(v.value_idx, v.value_num) for v in d.keys[1].values] == [(3, 1), (7, 1), (0, 0), (0, 0)]
    @test !d.last_draft_created
end

@testitem "ngram-map: a request with a shorter prompt drops the keys and positions it leaves out" begin
    using AnviLLM
    const AL = AnviLLM
    out = Int[]
    prompt = [0, 1, 2, 5, 6, 1, 2, 5, 6, 1, 2, 7, 8, 1]
    d = AL.NgramMap(2, 2, 1; key_only = true)
    AL.lookup_begin!(d, prompt)
    @test AL.lookup_draft!(out, d, [prompt; 2]) == [7, 8]
    @test d.keys[1].key_idx == 9 && any(!iszero, d.key_map)
    # The next request's prompt has 6 tokens: positions from 6 - 2 - 2 = 2 on are forgotten.
    AL.lookup_begin!(d, prompt[1:6])
    @test isempty(d.keys) && d.key_map_last_idx == 1 && d.size_last_begin == 6
    @test all(k -> iszero(k) || k < 2, d.key_map)
end

@testitem "ngram-mod: follows the table, drops short drafts, and resets after poor acceptance" begin
    using AnviLLM
    const AL = AnviLLM
    out = Int[]
    prompt = [5, 6, 7, 8, 5, 6, 7, 9]
    d = AL.NgramMod(2, 1, 4)
    AL.lookup_begin!(d, prompt)
    # Four distinct n-grams: (5, 6), (6, 7), (7, 8), (8, 5).
    @test d.used == 4 && d.i_last == 6
    # (5, 6) -> 7, (6, 7) -> 9 (the later one wins), (7, 9) is unknown: the draft ends there, after 2 tokens.
    @test AL.lookup_draft!(out, d, [prompt; 5; 6]) == [7, 9]
    @test d.n_draft_last == 2
    # n_min = 3: the same draft is too short.
    d3 = AL.NgramMod(2, 3, 4)
    AL.lookup_begin!(d3, prompt)
    @test isempty(AL.lookup_draft!(out, d3, [prompt; 5; 6]))
    # Five drafts in a row of which under a quarter was kept empty the table.
    for _ in 1:4
        AL.lookup_draft!(out, d, [prompt; 5; 6])
        AL.lookup_accept!(d, 0)
    end
    @test d.n_low == 4 && d.used == 4
    AL.lookup_draft!(out, d, [prompt; 5; 6])
    AL.lookup_accept!(d, 0)
    @test iszero(d.used) && iszero(d.n_low) && iszero(d.i_last)
    @test isempty(AL.lookup_draft!(out, d, [prompt; 5; 6]))
    # A draft that was kept resets the streak.
    d = AL.NgramMod(2, 1, 4)
    AL.lookup_begin!(d, prompt)
    AL.lookup_draft!(out, d, [prompt; 5; 6])
    AL.lookup_accept!(d, 0)
    @test d.n_low == 1
    AL.lookup_draft!(out, d, [prompt; 5; 6])
    AL.lookup_accept!(d, 1)
    @test iszero(d.n_low)
    # New tokens enter the table 32 positions after the last one that did.
    d = AL.NgramMod(2, 1, 4)
    AL.lookup_begin!(d, prompt)
    long = [prompt; repeat([1, 2], 20)]
    AL.lookup_draft!(out, d, [long; 1])
    @test d.i_last == length(long) - 2
    @test AL.lookup_draft!(out, d, [long; 1; 2]) == [1, 2, 1, 2]
end

@testitem "ngram-cache: drafts from the context table, then the static one; the file format is llama.cpp's" begin
    using AnviLLM
    const AL = AnviLLM
    out = Int[]
    # After 1 2 3 1 2 3 1 2 (the last token is the sampled one) the 4-gram (2, 3, 1, 2) was followed
    # by 3 once, (3, 1, 2, 3) by 1, (1, 2, 3, 1) by 2 twice, so the draft cycles 3 1 2 3 1 2 3 1, 8 tokens.
    d = AL.NgramCache()
    hist = [1, 2, 3, 1, 2, 3, 1, 2]
    @test AL.lookup_draft!(out, d, hist) == [3, 1, 2, 3, 1, 2, 3, 1]
    @test d.context[(1, 2, 3, 1)] == Dict(Int32(2) => Int32(2))
    @test d.context[(1, -1, -1, -1)] == Dict(Int32(2) => Int32(3))
    # The same history again counts nothing twice.
    AL.lookup_draft!(out, d, hist)
    @test d.context[(1, -1, -1, -1)] == Dict(Int32(2) => Int32(3))
    # A new request counts its whole history again, as llama.cpp's `cache_size = 0` does.
    AL.lookup_begin!(d, hist)
    AL.lookup_draft!(out, d, hist)
    @test d.context[(1, -1, -1, -1)] == Dict(Int32(2) => Int32(6))

    # Only the static table knows the last two tokens (1, 2): 3 had 10 of 12, over the 50 % bar.
    st = AL.NgramCache()
    st.static[(1, 2, -1, -1)] = Dict(Int32(3) => Int32(10), Int32(4) => Int32(2))
    @test AL.lookup_draft!(out, st, [9, 7, 1, 2]) == [3]
    # 2 of 6 is under it.
    st.static[(1, 2, -1, -1)] = Dict(Int32(3) => Int32(2), Int32(4) => Int32(2), Int32(5) => Int32(2))
    @test isempty(AL.lookup_draft!(out, st, [9, 7, 1, 2]))
    # Fewer than 4 tokens are no history for the longest n-gram.
    @test isempty(AL.lookup_draft!(out, st, [1, 2]))

    # The dynamic table asks for more (4 samples and 75 %); the static counts weight the followers.
    dy = AL.NgramCache()
    dy.cache_size = 4
    dy.dynamic[(2, -1, -1, -1)] = Dict(Int32(6) => Int32(5), Int32(7) => Int32(1))
    dy.static[(1, 2, -1, -1)] = Dict(Int32(6) => Int32(2))
    @test AL.lookup_draft!(out, dy, [9, 7, 1, 2]) == [6]
    empty!(dy.static)
    dy.dynamic[(2, -1, -1, -1)] = Dict(Int32(6) => Int32(2), Int32(7) => Int32(1))   # 3 samples
    @test isempty(AL.lookup_draft!(out, dy, [9, 7, 1, 2]))

    # The file: each n-gram's four tokens, the number of followers, then each follower and its count.
    mktempdir() do dir
        table = AL.NgramTable((1, 2, -1, -1) => AL.NgramPart(Int32(3) => Int32(4)))
        path = joinpath(dir, "cache.bin")
        AL.ngram_cache_save(path, table)
        @test reinterpret(Int32, read(path)) == Int32[1, 2, -1, -1, 1, 3, 4]
        @test AL.ngram_cache_load(path) == table
        write(path, Int32[1, 2, -1, -1, 2, 3, 4])
        @test_throws "ends inside the followers" AL.ngram_cache_load(path)
        write(path, UInt8[1, 2, 3])
        @test_throws "not a multiple of 4 bytes" AL.ngram_cache_load(path)

        # The dynamic file is merged with the run's counts and written when the run ends.
        write(path, Int32[2, -1, -1, -1, 1, 6, 5])
        c = AL.Lookup(["ngram-cache"]; lookup_cache_dynamic = path)
        @test only(c.drafters).dynamic[(2, -1, -1, -1)] == Dict(Int32(6) => Int32(5))
        AL.lookup_begin!(c, [1, 2, 3])
        AL.lookup_draft!(c, [1, 2, 3, 2, 6], 8)
        AL.lookup_close!(c)
        saved = AL.ngram_cache_load(path)
        @test saved[(2, -1, -1, -1)] == Dict(Int32(6) => Int32(6), Int32(3) => Int32(1))
        @test_throws SystemError AL.NgramCache(static = joinpath(dir, "missing.bin"))
    end
end

@testitem "lookup: types in llama.cpp's order, cut to the room left, accept goes to the drafter that drafted" begin
    using AnviLLM
    const AL = AnviLLM
    prompt = [0, 1, 2, 3, 4, 5, 9, 1]
    # ngram-simple comes before ngram-map-k whatever the order asked for.
    l = AL.Lookup(["ngram-map-k", "ngram-simple"]; spec_ngram_simple_size_n = 2, spec_ngram_simple_size_m = 3, spec_ngram_map_k_size_n = 2, spec_ngram_map_k_size_m = 4)
    @test l.drafters[1] isa AL.NgramSimple && l.drafters[2] isa AL.NgramMap
    @test AL.lookup_limit(l) == 4
    AL.lookup_begin!(l, prompt)
    @test AL.lookup_draft!(l, [prompt; 2], 8) == [3, 4, 5] && l.source == 1
    # Cut to nmax, and no room is no draft.
    @test AL.lookup_draft!(l, [prompt; 2], 2) == [3, 4] && l.source == 1
    @test isempty(AL.lookup_draft!(l, [prompt; 2], 0)) && iszero(l.source)
    # Neither drafter finds the key (1, 7).
    @test isempty(AL.lookup_draft!(l, [prompt; 7], 8)) && iszero(l.source)
    # Accept goes to the drafter of the latest draft only.
    m = AL.Lookup(["ngram-map-k"]; spec_ngram_map_k_size_n = 2, spec_ngram_map_k_size_m = 3)
    AL.lookup_begin!(m, prompt)
    @test AL.lookup_draft!(m, [prompt; 2], 8) == [3, 4, 5]
    AL.lookup_accept!(m, 2)
    @test only(m.drafters).keys[1].values[1].n_accepted == 2
    AL.lookup_draft!(m, [prompt; 7], 8)
    AL.lookup_accept!(m, 0)
    @test only(m.drafters).keys[1].values[1].n_accepted == 2

    # Defaults are llama.cpp's.
    dflt = AL.Lookup(collect(AL.LOOKUP_TYPES))
    @test (dflt.drafters[1].n, dflt.drafters[1].m) == (12, 48)
    @test (dflt.drafters[2].size_key, dflt.drafters[2].size_value, dflt.drafters[2].min_hits, dflt.drafters[2].key_only) == (12, 48, 1, true)
    @test (dflt.drafters[3].size_key, dflt.drafters[3].size_value, dflt.drafters[3].min_hits, dflt.drafters[3].key_only) == (12, 48, 1, false)
    @test (dflt.drafters[4].n_match, dflt.drafters[4].n_min, dflt.drafters[4].n_max) == (24, 48, 64)
    @test dflt.drafters[5].n_draft == 8
    @test AL.lookup_limit(dflt) == 64

    @test_throws "must be between 1 and 1024" AL.Lookup(["ngram-simple"]; spec_ngram_simple_size_n = 0)
    @test_throws "min hits" AL.Lookup(["ngram-map-k4v"]; spec_ngram_map_k4v_min_hits = 0)
    @test_throws "unknown lookup type" AL.Lookup(["ngram-foo"])

    @test AL.spec_types_from_names("ngram-mod,draft-mtp") == (["ngram-mod"], true, nothing)
    @test AL.spec_types_from_names("draft-dflash") == (String[], false, :dflash)
    @test AL.spec_types_from_names("draft-dflash,draft-dflash2")[3] === :dflash2
    @test_throws "not supported" AL.spec_types_from_names("draft-dspark")
    @test AL.spec_types_from_names("none") == (String[], false, nothing)
    @test AL.spec_types_from_names("ngram-map-k, ngram-map-k4v") == (["ngram-map-k", "ngram-map-k4v"], false, nothing)
    @test_throws "not supported" AL.spec_types_from_names("draft-simple")
    @test_throws "unknown speculative type" AL.spec_types_from_names("ngram")
end

@testitem "lookup drafters: type-stable, and no allocation once warm" begin
    using AnviLLM, StrictMode
    const AL = AnviLLM

    @test StrictMode.assert_enabled()
    V = Vector{Int}
    for (f, types) in [
            (AL.lookup_draft!, (V, AL.NgramSimple, V)), (AL.lookup_draft!, (V, AL.NgramMap, V)),
            (AL.lookup_draft!, (V, AL.NgramMod, V)), (AL.lookup_draft!, (V, AL.NgramCache, V)),
            (AL.lookup_accept!, (AL.NgramMap, Int)), (AL.lookup_accept!, (AL.NgramMod, Int)),
            (AL.lookup_begin!, (AL.NgramMap, V)), (AL.lookup_begin!, (AL.NgramMod, V)),
        ]
        fs = findings(f, types; guarantees = (:typestable,))
        @test all(x -> x.status === :pass, fs) && !isempty(fs)
    end

    # A repetitive history, so that every drafter has a draft and its tables are populated.
    prompt = repeat(collect(1:30), 4)
    hist = [prompt; 1]
    out = Int[]
    drafters = (
        AL.NgramSimple(4, 8), AL.NgramMap(4, 8, 1; key_only = true), AL.NgramMap(4, 8, 1; key_only = false),
        AL.NgramMod(4, 2, 8),
    )
    draft(d, out, hist) = (AL.lookup_draft!(out, d, hist); AL.lookup_accept!(d, 3); nothing)
    for d in drafters
        AL.lookup_begin!(d, prompt)
        AL.lookup_draft!(out, d, hist)
        @test !isempty(out)
        @test iszero(steady_state_report(draft, d, out, hist; warmups = 5, repeats = 3).bytes)
    end

    l = AL.Lookup(["ngram-map-k", "ngram-mod"]; spec_ngram_map_k_size_n = 4, spec_ngram_map_k_size_m = 8, spec_ngram_mod_n_match = 4, spec_ngram_mod_n_min = 2, spec_ngram_mod_n_max = 8)
    AL.lookup_begin!(l, prompt)
    for (f, types) in [(AL.lookup_draft!, (typeof(l), V, Int)), (AL.lookup_accept!, (typeof(l), Int))]
        fs = findings(f, types; guarantees = (:typestable,))
        @test all(x -> x.status === :pass, fs) && !isempty(fs)
    end
    ldraft(l, hist) = (AL.lookup_draft!(l, hist, 8); AL.lookup_accept!(l, 3); nothing)
    @test iszero(steady_state_report(ldraft, l, hist; warmups = 5, repeats = 3).bytes)
end
