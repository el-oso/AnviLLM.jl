# Checks the package-free helpers of common.jl and llamacpp.jl on the CPU; loads no model and no GPU package.
#
#   julia --project=AnviLLMServer bench/dflash/accept_selfcheck.jl
include(joinpath(@__DIR__, "llamacpp.jl"))
using Test

@testset "common.jl helpers" begin
    @test top2([1.0, 3.0, 2.5]) == (0.5, 0.5 / 3)
    @test top2(Float32[-4, -1, -2])[1] == 1

    margins = [0.5, 0.5, 1.0e-3, 0.5]
    @test agreement([1, 2, 3, 4], [1, 2, 3, 4], margins, 1.0e-3) == (:equal, 0)
    @test agreement([1, 2, 9, 7, 7], [1, 2, 3, 4], margins, 1.0e-3) == (:near_tie, 3)   # lengths differ past it
    @test agreement([1, 2, 9, 4], [1, 2, 3, 4], margins, 1.0e-4) == (:mismatch, 3)
    @test agreement([5, 2, 3, 4], [1, 2, 3, 4], [1.0e-6, 0.5, 0.5, 0.5], 1.0e-3) == (:mismatch, 1)   # the first token must agree
    @test agreement([1, 2, 3, 9], [1, 2, 3, 4], margins, 1.0e-3) == (:mismatch, 4)
    @test_throws "equal tokens but lengths 3 and 4" agreement([1, 2, 3], [1, 2, 3, 4], margins, 1.0e-3)

    @test isnothing(first_difference([1, 2], [1, 2]))
    @test first_difference([1, 2], [1, 3]) == 2
    @test first_difference([1, 2], [1, 2, 3]) == 3
    @test first_difference(Int[], [4]) == 1

    # A lattice of 2 rows with k = 2: row values are the 2 candidates, then predecessor 0's successor scores, then
    # predecessor 1's. Row 1 (from the anchor, predecessor 0) takes candidate 2 (score 5 over 4); row 2 then reads
    # predecessor 1's scores and takes candidate 1 (score 3 over 1).
    k = 2
    lat = Float32[10, 11, 4, 5, 9, 9, 20, 21, 0, 0, 3, 1]
    tokens, gaps, ms, ps = walk_margins(lat, k, 2)
    @test tokens == [11, 20]
    @test gaps == [1.0, 2.0]
    @test ms ≈ [1 / 5, 2 / 3]
    @test ps ≈ [1 / (1 + exp(-1)), 1 / (1 + exp(-2))]
    @test walk_margins(lat, k, 1)[1] == [11]

    mktempdir() do dir
        path = joinpath(dir, "x.csv")
        write_csv(path, "d,prompt,first_draft,accepted,draft_cycles", [(3, "a", ids_string([1, 2, 3]), 6, 4), (3, "b", "", 2, 4), (7, "a", "5", 1, 1)])
        rows = read_csv(path)
        @test length(rows) == 3
        @test parse_ids(rows[1]["first_draft"]) == [1, 2, 3]
        @test parse_ids(rows[2]["first_draft"]) == Int[]
        @test acceptance(rows, 3, "accepted", "draft_cycles") == 1.0
        @test acceptance(rows, 7, "accepted", "draft_cycles") == 1.0

        # A run replaces the file's rows of its own (draft_max, prompt) pairs and keeps the others.
        update_csv(path, "d,prompt,first_draft,accepted,draft_cycles", [(7, "a", "9", 2, 1), (7, "b", "8", 0, 1)])
        rows = read_csv(path)
        @test [(r["d"], r["prompt"], r["first_draft"]) for r in rows] == [("3", "a", "1 2 3"), ("3", "b", ""), ("7", "a", "9"), ("7", "b", "8")]
        update_csv(path, "d,prompt,first_draft,accepted,draft_cycles", [(3, "b", "4", 1, 1)])
        @test [(r["d"], r["prompt"], r["first_draft"]) for r in read_csv(path)] == [("3", "a", "1 2 3"), ("7", "a", "9"), ("7", "b", "8"), ("3", "b", "4")]
        @test_throws "not d,x" update_csv(path, "d,x", [])
    end
end

@testset "shape_suffix" begin
    few = "HIPKernel{typeof(gpu_few_kernel!), Tuple{ROCDeviceVector{Float32, 1}, Val{6656}, Val{19968}, Val{16}, Int64}}"
    @test shape_suffix(few) == " K=6656 M=19968 H=16"
    @test shape_suffix("HIPKernel{typeof(gpu_rmsnorm_kernel!), Tuple{ROCDeviceVector{Float32, 1}, Int64}}") == ""
    @test shape_suffix("HIPKernel{typeof(gpu_x!), Tuple{Val{4}, Val{8}}}") == " V1=4 V2=8"
end

@testset "llamacpp.jl log parsing" begin
    log = """
    srv  log_server_r: done request: POST /completion 127.0.0.1 200
    slot update_slots: id  0 | task 3 | DRAFT pos0 = 120: 11 12 13
    slot update_slots: id  0 | task 3 | DRAFT pos0 = 123: 14 15 16
    slot print_timing: id  0 | task 3 | draft acceptance = 0.66667 (    4 accepted /     6 generated), mean len =  3.00
    """
    s = parse_server_log(log)
    @test s.first_draft == [11, 12, 13]
    @test s.cycles == 2
    @test s.accepted == 4 && s.generated == 6
    @test s.mean_len == 3.0
    e = parse_server_log("no drafts here\n")
    @test isempty(e.first_draft) && iszero(e.cycles) && isnan(e.mean_len)
end
