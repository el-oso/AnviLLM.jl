@testitem "command line: RoPE scaling options" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer

    _, o = S.parse_serve_args(["m.gguf"])
    @test !haskey(o, :rope)
    _, o = S.parse_serve_args(
        [
            "m.gguf", "--rope-scaling", "yarn", "--rope-scale", "4", "--rope-freq-base=5e5", "--yarn-orig-ctx", "4096",
            "--yarn-ext-factor", "0.5", "--yarn-attn-factor", "1.5", "--yarn-beta-slow", "2", "--yarn-beta-fast=16",
        ]
    )
    @test o[:rope] == RopeScaling(; type = :yarn, freq_scale = 0.25, freq_base = 5.0f5, orig_ctx = 4096, ext_factor = 0.5, attn_factor = 1.5, beta_slow = 2, beta_fast = 16)
    # `--rope-scale N` and `--rope-freq-scale 1/N` set the same value; the later wins.
    _, o = S.parse_serve_args(["m.gguf", "--rope-freq-scale", "0.5", "--rope-scale", "8"])
    @test o[:rope].freq_scale === 0.125f0
    _, o = S.parse_serve_args(["m.gguf", "--rope-scale", "8", "--rope-freq-scale", "0.5"])
    @test o[:rope].freq_scale === 0.5f0
    # llama.cpp's unset values.
    _, o = S.parse_serve_args(["m.gguf", "--rope-freq-scale", "0", "--yarn-ext-factor", "-1"])
    @test o[:rope] == RopeScaling()
    # Applies to every model of a models directory.
    _, o = S.parse_serve_args(["--models-dir", "/models", "--rope-scaling", "linear", "--rope-scale", "2"])
    @test o[:rope] == RopeScaling(; type = :linear, freq_scale = 0.5)

    @test_throws "--rope-scaling needs none, linear or yarn, got \"longrope\"" S.parse_serve_args(["m.gguf", "--rope-scaling", "longrope"])
    @test_throws "--rope-scaling needs a value" S.parse_serve_args(["m.gguf", "--rope-scaling"])
    @test_throws "--rope-scale needs a positive number, got \"0\"" S.parse_serve_args(["m.gguf", "--rope-scale", "0"])
    @test_throws "--rope-scale needs a number, got \"fast\"" S.parse_serve_args(["m.gguf", "--rope-scale", "fast"])
    @test_throws "--rope-scale needs a number, got \"inf\"" S.parse_serve_args(["m.gguf", "--rope-scale", "inf"])
    @test_throws "--rope-freq-base needs a non-negative number" S.parse_serve_args(["m.gguf", "--rope-freq-base", "-1"])
    @test_throws "--rope-freq-scale needs a number, got \"4x\"" S.parse_serve_args(["m.gguf", "--rope-freq-scale", "4x"])
    @test_throws "--yarn-orig-ctx needs a non-negative integer, got \"1.5\"" S.parse_serve_args(["m.gguf", "--yarn-orig-ctx", "1.5"])
    @test_throws "--yarn-beta-fast needs a number" S.parse_serve_args(["m.gguf", "--yarn-beta-fast", "NaN"])
end

@testitem "override files: RoPE scaling keys" begin
    using AnviLLMServer, AnviLLM, TOML
    const S = AnviLLMServer

    mktempdir() do dir
        file = joinpath(dir, "m.anvillm.toml")
        write_toml(d) = open(io -> TOML.print(io, d), file, "w")
        write_toml(Dict("rope_scaling" => "yarn", "rope_scale" => 4, "yarn_orig_ctx" => 4096, "rope_freq_base" => 5.0e5, "yarn_beta_fast" => 16))
        o = S.read_override(file)
        @test S.entry_rope(o, RopeScaling()) == RopeScaling(; type = :yarn, freq_scale = 0.25, orig_ctx = 4096, freq_base = 5.0f5, beta_fast = 16)
        # An override replaces the command line's value of the same option and keeps the others.
        base = RopeScaling(; type = :linear, freq_scale = 0.5, ext_factor = 0.5)
        @test S.entry_rope(o, base) == RopeScaling(; type = :yarn, freq_scale = 0.25, orig_ctx = 4096, freq_base = 5.0f5, beta_fast = 16, ext_factor = 0.5)
        @test S.entry_rope(Dict{String, Any}(), base) == base

        write_toml(Dict("rope_scaling" => "longrope"))
        @test_throws "rope_scaling: --rope-scaling needs none, linear or yarn" S.read_override(file)
        write_toml(Dict("rope_scale" => 0))
        @test_throws "rope_scale: --rope-scale needs a positive number" S.read_override(file)
        write_toml(Dict("rope_scale" => 2, "rope_freq_scale" => 0.5))
        @test_throws "rope_scale and rope_freq_scale set the same value" S.read_override(file)
        write_toml(Dict("yarn_orig_ctx" => "big"))
        @test_throws "yarn_orig_ctx: --yarn-orig-ctx needs a non-negative integer" S.read_override(file)
    end
end

@testitem "a context above the training context is capped, as llama-server caps its slot" begin
    using AnviLLMServer, AnviLLM
    const S = AnviLLMServer
    md = Dict{String, Any}("general.architecture" => "qwen35", "qwen35.context_length" => UInt32(8192))
    @test (@test_logs (:warn, "the slot context (16384) exceeds the training context of the model (8192) - capping") S.slot_ctx(md, 16384, RopeScaling())) == 8192
    @test (@test_logs S.slot_ctx(md, 8192, RopeScaling())) == 8192
    # YaRN with a scale other than the file's raises the training context to orig_ctx / scale.
    yarn = RopeScaling(; type = :yarn, freq_scale = 0.25, orig_ctx = 8192)
    @test (@test_logs S.slot_ctx(md, 30000, yarn)) == 30000
    @test (@test_logs (:warn, r"capping") S.slot_ctx(md, 40000, yarn)) == 32768
    # A file without a context length is not capped.
    @test (@test_logs S.slot_ctx(Dict{String, Any}("general.architecture" => "qwen35"), 10^6, RopeScaling())) == 10^6
end

# AnviLLMServer/test/data/rope_llamacpp.json: llama-server's (llama.cpp b1b770d, CPU) top-20 log-probabilities of the
# token after a 26 or 27 token prompt, under RoPE scaling settings; the prompts are short, so that a wrong
# frequency or attention factor at any position shows. Our values differ from its by the forward pass's rounding
# (measured: mean |difference| 0.06 to 0.19 over the 20 tokens, at most 0.5), so the bound is 0.3 on the mean and 1 at most.
@testitem "RoPE scaling: logprobs against llama-server's (real GGUF)" tags = [:real_model] begin
    using AnviLLM, AMDGPU, GGUFForge, JSON

    models = ("/home/el_oso/Documents/claude/ornith15/models", "/home/el_oso/Documents/claude/models")
    cases = JSON.parsefile(joinpath(@__DIR__, "data", "rope_llamacpp.json"))
    logprobs(logits) = logits .- (maximum(logits) + log(sum(exp.(logits .- maximum(logits)))))
    for model in unique(c["model"] for c in cases)
        dir = findfirst(d -> isfile(joinpath(d, model)), models)
        if isnothing(dir)
            @info "skipping the RoPE scaling logits test for $model: not found"
            continue
        end
        for c in filter(c -> c["model"] == model, cases)
            r = c["rope"]
            rope = r["type"] == "none" ? RopeScaling() : RopeScaling(; type = Symbol(r["type"]), freq_scale = r["freq_scale"], orig_ctx = r["orig_ctx"])
            m = load_model(GGUFForge.read_gguf(joinpath(models[dir], model)), ROCArray; nctx = 256, rope)
            prompt = Int32.(c["prompt"])
            # One token at a time, and in chunks of 8 positions (`prefill!`'s kernels, several chunks).
            st = ModelState(m, ROCArray; nctx = 256)
            logits = nothing
            for (t, id) in enumerate(prompt)
                logits = Float64.(Array(forward!(st, m, id, t - 1)))
            end
            pst = ModelState(m, ROCArray; nctx = 256, chunk = 8)
            plogits = Float64.(Array(prefill!(pst, m, prompt)))
            release!(m)
            for (how, lp) in (("forward!", logprobs(logits)), ("prefill!", logprobs(plogits)))
                d = [abs(lp[Int(e["id"]) + 1] - e["logprob"]) for e in c["top"]]
                @info "RoPE scaling against llama-server" model name = c["name"] how mean = sum(d) / length(d) max = maximum(d)
                @test argmax(lp) - 1 == c["top"][1]["id"]
                @test sum(d) / length(d) < 0.3
                @test maximum(d) < 1.0
            end
        end
    end
end

@testitem "router: an override ctx above the training context is capped (real GGUF)" tags = [:real_model] begin
    using AnviLLMServer, AnviLLM, AMDGPU, TOML
    const S = AnviLLMServer

    path = "/home/el_oso/Documents/claude/ornith15/models/Ornith-1.5-9B-Q4_K_M.gguf"
    if !isfile(path)
        @info "skipping the router context cap test: $path not found"
    else
        mktempdir() do dir
            symlink(path, joinpath(dir, "m.gguf"))
            # YaRN with scale 4 over an original context of 2048 makes the training context 8192.
            override = Dict("ctx" => 16384, "draft" => false, "rope_scaling" => "yarn", "rope_scale" => 4, "yarn_orig_ctx" => 2048)
            open(io -> TOML.print(io, override), joinpath(dir, "m.anvillm.toml"), "w")
            entry = only(S.discover_models(dir))
            @test entry.trained == 8192
            @test entry.ctx == 16384
            engine = S.load_engine(entry)
            try
                @test engine.nctx == 8192
                @test engine.state.nctx == 8192
            finally
                close(engine)
            end
        end
    end
end
