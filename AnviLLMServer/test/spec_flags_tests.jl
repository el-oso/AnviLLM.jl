@testitem "serve flags: --spec-type, the n-gram options and the lookup caches" begin
    using AnviLLMServer
    const S = AnviLLMServer

    path, o = S.parse_serve_args(
        [
            "m.gguf", "--draft", "d.gguf", "--spec-type", "ngram-mod,draft-mtp", "--spec-ngram-mod-n-match=8",
            "--spec-ngram-mod-n-min", "4", "--spec-ngram-simple-size-m", "20", "-lcs", "s.bin", "--lookup-cache-dynamic=d.bin",
        ]
    )
    @test path == "m.gguf" && o[:spec_type] == "ngram-mod,draft-mtp"
    @test Dict(pairs(o[:lookup_options])) == Dict(pairs((; spec_ngram_mod_n_match = 8, spec_ngram_mod_n_min = 4, spec_ngram_simple_size_m = 20, lookup_cache_static = "s.bin", lookup_cache_dynamic = "d.bin")))

    _, o = S.parse_serve_args(["m.gguf"])
    @test !haskey(o, :lookup_options) && !haskey(o, :spec_type)
    @test_throws "need --spec-type" S.parse_serve_args(["m.gguf", "--spec-ngram-mod-n-max", "8"])
    @test_throws "need --spec-type" S.parse_serve_args(["m.gguf", "-lcd", "x"])
    @test_throws "needs an integer" S.parse_serve_args(["m.gguf", "--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "many"])
    @test_throws "applies to one model" S.parse_serve_args(["--models-dir", "d", "--spec-type", "ngram-mod"])

    # The types: draft-mtp goes with --draft; the n-gram types also run without it.
    @test isnothing(S.spec_lookup(nothing, "d.gguf", (;)))
    @test isnothing(S.spec_lookup("draft-mtp", "d.gguf", (;)))
    l = S.spec_lookup("ngram-simple,draft-mtp", "d.gguf", (; spec_ngram_simple_size_n = 3))
    @test only(l.drafters).n == 3
    @test only(S.spec_lookup("ngram-simple", nothing, (;)).drafters) isa S.AnviLLM.NgramSimple
    @test_throws "needs --draft" S.spec_lookup("draft-mtp", nothing, (;))
    @test_throws "add it to --spec-type" S.spec_lookup("ngram-simple", "d.gguf", (;))
    @test_throws "not supported" S.spec_lookup("draft-simple", "d.gguf", (;))
    @test_throws "must be between 1 and 1024" S.spec_lookup("ngram-simple,draft-mtp", "d.gguf", (; spec_ngram_simple_size_n = 0))
end

@testitem "override files: spec_type, the n-gram options and the lookup caches" begin
    using AnviLLMServer
    import TOML
    const S = AnviLLMServer

    mktempdir() do dir
        file = joinpath(dir, "m.anvillm.toml")
        static = joinpath(dir, "static.bin")
        touch(static)
        put(d) = open(io -> TOML.print(io, d), file, "w")
        put(Dict("spec_type" => "ngram-mod", "spec_ngram_mod_n_match" => 8, "lookup_cache_static" => "static.bin", "lookup_cache_dynamic" => "dyn.bin"))
        o = S.read_override(file)
        @test o["spec_type"] == "ngram-mod" && o["spec_ngram_mod_n_match"] == 8
        @test o["lookup_cache_static"] == static && o["lookup_cache_dynamic"] == joinpath(dir, "dyn.bin")
        put(Dict("spec_ngram_mod_n_match" => 8))
        @test_throws "needs spec_type" S.read_override(file)
        put(Dict("spec_type" => "ngram-mod", "spec_ngram_mod_n_max" => "many"))
        @test_throws "must be an integer" S.read_override(file)
        put(Dict("draft_min" => 1, "draft_p_min" => 0.5, "draft_p_cum" => 0.2, "draft_sampling" => "probabilistic"))
        o = S.read_override(file)
        @test o["draft_sampling"] == "probabilistic" && o["draft_p_cum"] == 0.2
        put(Dict("draft_p_min" => 2))
        @test_throws "draft_p_min must be a number from 0 to 1" S.read_override(file)
        for x in (1.5, -0.1, true, "0.2")
            put(Dict("draft_p_cum" => x))
            @test_throws "draft_p_cum must be a number from 0 to 1" S.read_override(file)
        end
        put(Dict("draft" => false, "draft_p_cum" => 0.2))
        @test_throws "draft_p_cum needs a draft file" S.read_override(file)
        put(Dict("draft_sampling" => "beam"))
        @test_throws "draft_sampling must be" S.read_override(file)
        put(Dict("draft" => false, "draft_min" => 1))
        @test_throws "draft_min needs a draft file" S.read_override(file)
        put(Dict("spec_type" => "ngram-bogus"))
        @test_throws "unknown speculative type" S.read_override(file)
        put(Dict("spec_type" => "ngram-cache", "lookup_cache_static" => "missing.bin"))
        @test_throws "does not exist" S.read_override(file)
    end
end

@testmodule DFlashDrafts begin
    import AnviLLM
    # A synthetic DFlash drafter file of block size `block`; without `selector` it is a DFLASH file, not DFLASH2.
    function drafter(dir, name; block = 8, selector = true)
        df = AnviLLM.dflash_synthetic(; selector)
        df.metadata["dflash.block_size"] = UInt32(block)
        return AnviLLM.write_synthetic_gguf(joinpath(dir, name), df)
    end
end

@testitem "a dflash draft file selects DFlash without --spec-type" setup = [DFlashDrafts] begin
    using AnviLLMServer
    const S = AnviLLMServer

    mktempdir() do dir
        d = DFlashDrafts.drafter(dir, "d.gguf")
        _, o = S.parse_serve_args(["m.gguf", "--draft", d])
        @test S.draft_kind(o[:draft]) === :dflash
        @test S.draft_kind("missing.gguf") === :mtp
        @test isnothing(S.draft_kind(nothing))
        @test isnothing(S.spec_lookup(nothing, d, (;)))
        @test isnothing(S.spec_lookup("draft-dflash", d, (;)))
        @test isnothing(S.spec_lookup("draft-dflash2", d, (;)))
        @test only(S.spec_lookup("ngram-simple,draft-dflash", d, (;)).drafters) isa S.AnviLLM.NgramSimple
        @test_throws "add it to --spec-type" S.spec_lookup("ngram-simple", d, (;))
        @test_throws "draft-mtp needs an MTP head" S.spec_lookup("draft-mtp", d, (;))
        @test_throws "needs a --draft file of architecture dflash" S.spec_lookup("draft-dflash", "missing.gguf", (;))
        @test_throws "needs a --draft file of architecture dflash" S.spec_lookup("draft-dflash", nothing, (;))
        @test_throws "not supported" S.spec_lookup("draft-dspark", d, (;))
    end
end

@testitem "-md and --spec-draft-n-max are aliases of --draft and --draft-max" begin
    using AnviLLMServer
    const S = AnviLLMServer

    for flag in ("-md", "--spec-draft-model", "--model-draft")
        _, o = S.parse_serve_args(["m.gguf", flag, "d.gguf"])
        @test o[:draft] == "d.gguf"
    end
    _, o = S.parse_serve_args(["m.gguf", "-md", "d.gguf", "--spec-draft-n-max=5", "--spec-draft-n-min", "1", "--draft-p-min", "0.25", "--spec-draft-sampling", "probabilistic"])
    @test o[:draft_max] == 5 && o[:draft_min] == 1 && o[:draft_p_min] == 0.25 && o[:draft_sampling] === :probabilistic
    _, o = S.parse_serve_args(["m.gguf", "--spec-draft-p-min", "0"])
    @test o[:draft_p_min] == 0.0
    @test S.parse_serve_args(["m.gguf", "--spec-draft-p-cum", "0.3"])[2][:draft_p_cum] == 0.3
    @test_throws "--spec-draft-p-cum needs a number from 0 to 1" S.parse_serve_args(["m.gguf", "--spec-draft-p-cum", "1.5"])
    @test_throws "need a draft file" S.serve("m.gguf"; draft_p_cum = 0.2)
    @test_throws "--spec-draft-p-cum applies to one model" S.parse_serve_args(["--models-dir", "/models", "--spec-draft-p-cum", "0.2"])
    @test redirect_stderr(() -> S.run_cli(["serve", "--spec-draft-p-cum", "0.2", @__FILE__]), devnull) == 2
    @test S.parse_serve_args(["m.gguf", "--spec-draft-n-max", "0"])[2][:draft_max] == 0
    @test S.parse_serve_args(["m.gguf", "--draft-max", "0"])[2][:draft_max] == 0
    @test_throws "needs an integer of at least 0" S.parse_serve_args(["m.gguf", "--spec-draft-n-max", "-1"])
    @test_throws "need a draft file" S.serve("m.gguf"; draft_min = 3)
    @test_throws "needs an integer of at least 0" S.parse_serve_args(["m.gguf", "--spec-draft-n-min", "-1"])
    @test_throws "needs a number from 0 to 1" S.parse_serve_args(["m.gguf", "--spec-draft-p-min", "2"])
    @test_throws "greedy or probabilistic" S.parse_serve_args(["m.gguf", "--spec-draft-sampling", "beam"])
    @test_throws "applies to one model" S.parse_serve_args(["--models-dir", "d", "--spec-draft-n-max", "3"])
    @test_throws "applies to one model" S.parse_serve_args(["--models-dir", "d", "-md", "x.gguf"])
end

@testitem "--draft-max 20 with a block-16 drafter is clamped to 15 with a warning" setup = [DFlashDrafts] begin
    using AnviLLMServer
    const S = AnviLLMServer

    mktempdir() do dir
        d16 = DFlashDrafts.drafter(dir, "d16.gguf"; block = 16)
        @test_logs (:warn, r"--draft-max is 20.*block of 16.*using 15") @test S.clamp_draft_max(d16, 20) == 15
        @test_logs (:warn, r"draft_max in the override file of model m is 16") @test S.clamp_draft_max(d16, 16, "draft_max in the override file of model m") == 15
        @test_logs @test S.clamp_draft_max(d16, 15) == 15
        @test_logs @test S.clamp_draft_max(d16, 3) == 3
        @test_logs @test S.clamp_draft_max("missing.gguf", 20) == 20
        @test_logs @test S.clamp_draft_max(nothing, 20) == 20
    end
end

@testitem "draft-dflash2 with a non-DFLASH2 drafter is refused naming the variant" setup = [DFlashDrafts] begin
    using AnviLLMServer
    const S = AnviLLMServer

    mktempdir() do dir
        plain = DFlashDrafts.drafter(dir, "plain.gguf"; selector = false)
        @test_throws "the DFLASH variant" S.spec_lookup("draft-dflash2", plain, (;))
        @test_throws "draft-dflash needs a DFLASH2 drafter; $plain is the DFLASH variant" S.spec_lookup("draft-dflash", plain, (;))
    end
end
