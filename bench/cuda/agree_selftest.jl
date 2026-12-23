# Tests agree.jl's verdict, trailer removal and session-file reader on synthetic data; no model is loaded.
#
#   julia --project=ENV bench/cuda/agree_selftest.jl
#
# Takes the same environment as agree.jl (AGREE_DEVICE, ANVILLM_LIBGGML_BASE), since including it loads the
# device package and the Float64 modules.
using Test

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
