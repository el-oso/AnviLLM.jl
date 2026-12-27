# Tests agree.jl's verdict, trailer removal and session-file reader on synthetic data; no model is loaded.
#
#   julia --project=ENV bench/cuda/agree_selftest.jl
#
# Takes the same environment as agree.jl (AGREE_DEVICE, ANVILLM_LIBGGML_BASE), since including it loads the
# device package and the Float64 modules. The dory2 case runs a synthetic dory2 file on the device.
using Test, AnviLLM, GGUFForge

module Agree
    include(joinpath(@__DIR__, "agree.jl"))
end

# The F64 logits rise by 1e-3 per token, so the argmax is the last token (id 99) and id k trails it by
# (99 - k) * 1e-3. AnviLLM's logits add a bounded difference of amplitude s.
lf = collect((1:100) ./ 1000)
la(s) = lf .+ s .* sin.(1:100)

@testset "agree.jl self-test" begin
    @testset "judge" begin
        r = Agree.judge(la(1.0e-4), lf, 99)
        @test r.top == 99 && iszero(r.gap) && r.pass

        r = Agree.judge(la(0.05), lf, 98)
        @test r.top == 99 && 0 < r.gap <= r.bound <= Agree.BOUND_MAX && r.pass

        r = Agree.judge(la(1.0e-4), lf, 0)
        @test r.gap > r.bound && !r.pass

        r = Agree.judge(la(1.0), lf, 99)
        @test r.top == 99 && r.bound > Agree.BOUND_MAX && !r.pass
    end

    @testset "strip_trailer" begin
        session = "\nllama_completion: saving final output to session file '/tmp/x/session.bin'\n"
        @test Agree.strip_trailer(Vector{UInt8}("text" * " [end of text]\n" * session * "\n\n")) == b"text"
        @test Agree.strip_trailer(Vector{UInt8}("text\n" * session * "\n\n")) == b"text\n"
        @test_throws "does not end with the session-file line" Agree.strip_trailer(Vector{UInt8}("text [end of text]\n\n\n"))
        @test_throws "does not end with the session-file line" Agree.strip_trailer(Vector{UInt8}("text" * session * "\n"))
    end

    @testset "dory2 chunk schedule" begin
        @test Agree.dory2_chunks(5, 9, 2, :last_loop) == [2, 2, 1, 1, 1, 1, 1]
        @test Agree.dory2_chunks(12, 12, 4, :last_loop) == [4, 4, 3, 1]
        @test Agree.dory2_chunks(5, 9, 2, :per_loop) == [9]
        @test_throws "must be at least 2" Agree.dory2_chunks(1, 3, 2, :last_loop)
        @test_throws "expected :per_loop or :last_loop" Agree.dory2_chunks(5, 9, 2, :every_loop)
    end

    # The dory2 verdict path end to end on a synthetic file: AnviLLM's greedy run (prompt in chunks of 4, then one
    # token at a time) against the Float64 pass with `dory2_chunks`' schedule. Under last_loop the same pass run as one
    # chunk is another computation (the shared cache holds other keys), so its measured bound is far larger: this
    # shows that the verdict uses the engine's schedule. The divergence saved to a file (AGREE_SAVE) and judged from it
    # (`agree.jl --judge`) gives the in-process verdict exactly.
    @testset "dory2 verdict ($mode)" for mode in (:per_loop, :last_loop)
        path = AnviLLM.dory2_synthetic(seed = 5)
        f = read_gguf(path)
        ids = Int32.(mod.(7 .* (1:12) .+ 3, 512))
        m = load_model(f, Agree.DevArray; loops = 2, loop_kv = mode)
        gen, steps = Agree.greedy_run(m, Agree.DevArray, ids, 4, Set{Int}(); chunk = 4)
        release!(m)
        @test length(gen) == 4
        seq = vcat(Int.(ids), Int.(gen[1:3]))
        lf = Agree.reference_logits(f, seq; loops = 2, kv_mode = mode, chunk = Agree.dory2_chunks(12, 15, 4, mode))
        v = Agree.judge(steps[4], lf, gen[4])
        @test v.pass && v.bound < 1.0e-2
        one = Agree.judge(steps[4], Agree.reference_logits(f, seq; loops = 2, kv_mode = mode, chunk = 15), gen[4])
        @test mode === :per_loop ? one.bound < 1.0e-2 : one.bound > 0.1

        d = (; name = "synthetic", model = path, model_bytes = filesize(path), loops = 2, kv_mode = mode, seq, a = Int(gen[4]), la = steps[4], chunks = Agree.dory2_chunks(12, 15, 4, mode))
        @test Agree.judge_divergence(f, d) == v
        dir = joinpath(mktempdir(), "saved")
        Agree.save_all(dir, [d])
        file = joinpath(dir, "synthetic.divergence")
        @test Agree.load_divergence(file) == d
        @test Agree.judge_divergence(read_gguf(path), Agree.load_divergence(file)) == v
        @test isnothing(Agree.judge_saved(dir))
        @test_throws "is not empty" Agree.save_all(dir, [d])
        # A file the `saved` list does not name, as from an earlier run, is refused.
        cp(file, joinpath(dir, "stale.divergence"))
        @test_throws "not the ones its `saved` list names" Agree.judge_saved(dir)
        rm(joinpath(dir, "stale.divergence"))
        empty = joinpath(mktempdir(), "none")
        Agree.save_all(empty, [])
        @test isnothing(Agree.judge_saved(empty))
        rm(joinpath(empty, "saved"))
        @test_throws "no `saved` list" Agree.judge_saved(empty)
        # A damaged count is refused before anything is allocated, and a cut file before a short read.
        bytes = read(file)
        write(file, bytes[1:(end - 1)])
        @test_throws "runs past the end of the file" Agree.load_divergence(file)
        damaged = copy(bytes)
        damaged[5:12] .= 0xff
        write(file, damaged)
        @test_throws "runs past the end of the file" Agree.load_divergence(file)
        # A count of 2^61 Int64s: its byte count, 2^64, wraps around to 0 in Int64.
        at = 4 + sum(s -> 8 + ncodeunits(s), (d.name, d.model)) + 8 + 8 + 8 + ncodeunits(String(d.kv_mode)) + 1
        @test only(reinterpret(Int64, bytes[at:(at + 7)])) == length(d.seq)
        damaged = copy(bytes)
        damaged[at:(at + 7)] = reinterpret(UInt8, [Int64(2)^61])
        write(file, damaged)
        @test_throws "runs past the end of the file" Agree.load_divergence(file)
        write(file, bytes)
        @test Agree.load_divergence(file) == d
    end

    @testset "session_ids" begin
        dir = mktempdir()
        function session(name, version, n, ids)
            path = joinpath(dir, name)
            open(io -> write(io, Agree.SESSION_MAGIC, UInt32(version), UInt32(n), Int32.(ids)), path, "w")
            return path
        end
        @test Agree.session_ids(session("ok.bin", Agree.SESSION_VERSION, 3, [5, 0, 262143])) == [5, 0, 262143]
        @test_throws "not a llama.cpp session file of version" Agree.session_ids(session("v.bin", 10, 1, [5]))
        @test_throws "claims 1000 token ids, more than its 24 bytes hold" Agree.session_ids(session("short.bin", Agree.SESSION_VERSION, 1000, [5, 6, 7]))
    end
end
