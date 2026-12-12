@testitem "serve flags: --spec-type, the n-gram options and the lookup caches" begin
    using AnviLLMServer
    const S = AnviLLMServer

    path, o = S.parse_serve_args(
        [
            "m.gguf", "--draft", "d.gguf", "--spec-type", "ngram-mod,draft-mtp", "--spec-ngram-mod-n-match=8",
            "--spec-ngram-mod-n-min", "4", "--spec-ngram-simple-size-m", "20", "-lcs", "s.bin", "--lookup-cache-dynamic=d.bin",
            "--spec-ngram-max", "12",
        ]
    )
    @test path == "m.gguf" && o[:spec_type] == "ngram-mod,draft-mtp" && o[:spec_ngram_max] == 12
    @test Dict(pairs(o[:lookup_options])) == Dict(pairs((; spec_ngram_mod_n_match = 8, spec_ngram_mod_n_min = 4, spec_ngram_simple_size_m = 20, lookup_cache_static = "s.bin", lookup_cache_dynamic = "d.bin")))

    _, o = S.parse_serve_args(["m.gguf"])
    @test !haskey(o, :lookup_options) && !haskey(o, :spec_type)
    @test_throws "need --spec-type" S.parse_serve_args(["m.gguf", "--spec-ngram-mod-n-max", "8"])
    @test_throws "need --spec-type" S.parse_serve_args(["m.gguf", "-lcd", "x"])
    @test_throws "needs an integer" S.parse_serve_args(["m.gguf", "--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "many"])
    @test_throws "applies to one model" S.parse_serve_args(["--models-dir", "d", "--spec-type", "ngram-mod"])

    # The types: draft-mtp goes with --draft, and the lookup types need it for now.
    @test isnothing(S.spec_lookup(nothing, "d.gguf", (;)))
    @test isnothing(S.spec_lookup("draft-mtp", "d.gguf", (;)))
    l = S.spec_lookup("ngram-simple,draft-mtp", "d.gguf", (; spec_ngram_simple_size_n = 3))
    @test only(l.drafters).n == 3
    @test_throws "needs --draft" S.spec_lookup("draft-mtp", nothing, (;))
    @test_throws "add it to --spec-type" S.spec_lookup("ngram-simple", "d.gguf", (;))
    @test_throws "give --draft" S.spec_lookup("ngram-simple", nothing, (;))
    @test_throws "not supported" S.spec_lookup("draft-simple", "d.gguf", (;))
    @test_throws "must be between 1 and 1024" S.spec_lookup("ngram-simple,draft-mtp", "d.gguf", (; spec_ngram_simple_size_n = 0))
end
