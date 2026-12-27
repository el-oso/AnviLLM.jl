# Checks the Float64 dory2 pass (bench/remeasure/dory2_f64_math.jl) against llama.cpp PR 32766's dory2 graph on the
# CPU, on a real GGUF.
#
#   julia --threads=N --project=bench bench/dory2/f64_vs_llamacpp.jl MODEL.gguf OUTDIR
#
# For each of the six bench/nano/prompts files (tokenized as they stand, special tokens parsed, the first 64 ids
# kept), each number of loops k in F64CPP_LOOPS (default 1,2,3,4) and each KV mode in F64CPP_MODES (default
# per_loop,last_loop), `dump_llamacpp` (bench/dory2/dump_llamacpp.cpp, built into OUTDIR) runs the ids through
# llama.cpp in ubatches of F64CPP_UBATCH (default 64, one ubatch) with `--override-kv dory2.num_loops=int:k` and
# `dory2.recurrent_kv_cache_mode=str:MODE`, and saves `result_norm` and the `l_out` of the virtual layers below. Then
# `reference_hidden` runs the same ids with `loops = k`, `kv_mode = MODE` and `chunk` = F64CPP_UBATCH. The two
# never run at the same time. With one ubatch, last_loop equals per_loop on both sides: each loop's attention reads
# only the keys of its own loop. A smaller F64CPP_UBATCH makes later chunks read the shared cache.
#
# The verdict is agree.jl's (`judge`) with llama.cpp in AnviLLM's place, at every position: the logits ℓcpp and ℓ64
# are the output head in Float64 applied to llama.cpp's and the Float64 pass's final norm; a is the argmax of ℓcpp.
# A position passes when a is f, the argmax of ℓ64; where it is not, when ℓ64[f] - ℓ64[a] <= B <= BOUND_MAX = 1, with
# B twice the largest centered error ℓcpp - ℓ64 over the 64 best competing tokens other than a and f. The script
# fails after all configurations when any position fails. Each line also gives, for information, the largest B over
# all positions and the number of positions where it exceeds BOUND_MAX.
#
# Localization aid, not part of the verdict: for each prompt, the relative error ‖h_cpp - h64‖ / ‖h64‖ (over all
# positions) of the output of virtual layer n_input - 1 (h_in), of the last recurrent layer of each loop, and of the
# last layer.
#
# Environment: F64CPP_LOOPS, F64CPP_MODES, F64CPP_UBATCH, F64CPP_PROMPTS (comma-separated prompt names; default all
# six),
# F64CPP_THREADS (llama.cpp's threads; default Threads.nthreads()), LLAMA_DORY2 (the llama.cpp checkout with
# build-cpu; default ~/Documents/claude/llama.cpp-dory2), ANVILLM_LIBGGML_BASE (the libggml-base the Float64 pass
# dequantizes with; see `AnviLLM.libggml_base`).
using AnviLLM, GGUFForge, LinearAlgebra, Printf

ENV["AGREE_DEVICE"] = "cpu"
module Agree
    include(joinpath(@__DIR__, "..", "cuda", "agree.jl"))
end
module F64Dory2
    include(joinpath(@__DIR__, "..", "remeasure", "dory2_f64_math.jl"))
end

const NTOKENS = 64
csv(name, default) = split(get(ENV, name, default), ',')

# A file written by dump_llamacpp: four int64 dims, then float32 values; checked to be `rows × cols`.
function read_dump(path, rows, cols)
    return open(path) do io
        ne = read!(io, Vector{Int64}(undef, 4))
        ne == [rows, cols, 1, 1] || error("$path has dims $ne, expected [$rows, $cols, 1, 1]")
        Float64.(read!(io, Matrix{Float32}(undef, rows, cols)))
    end
end

# All logits (row i is token i - 1) of the columns of `H`: `output.weight`, or the tied `token_embd.weight`, 8192
# rows at a time.
function logits(f, H)
    head = haskey(f.index, "output.weight") ? "output.weight" : "token_embd.weight"
    vocab = f.tensor_infos[f.index[head]].dims[2]
    L = Matrix{Float64}(undef, vocab, size(H, 2))
    for r0 in 0:8192:(vocab - 1)
        rows = r0:min(r0 + 8191, vocab - 1)
        L[rows .+ 1, :] = F64Dory2.weight_rows(f, head, rows)' * H
    end
    return L
end

function main(model, outdir)
    llama = get(ENV, "LLAMA_DORY2", joinpath(homedir(), "Documents", "claude", "llama.cpp-dory2"))
    lib = joinpath(llama, "build-cpu", "bin")
    mkpath(outdir)
    dumper = joinpath(outdir, "dump_llamacpp")
    run(`g++ -O2 -std=c++17 -Wno-deprecated-declarations -I$llama/include -I$llama/ggml/include $(joinpath(@__DIR__, "dump_llamacpp.cpp")) -L$lib -lllama -lggml -lggml-base -Wl,-rpath,$lib -o $dumper`)
    loops = parse.(Int, csv("F64CPP_LOOPS", "1,2,3,4"))
    modes = Symbol.(csv("F64CPP_MODES", "per_loop,last_loop"))
    prompts = csv("F64CPP_PROMPTS", join(Agree.PROMPTS, ','))
    threads = parse(Int, get(ENV, "F64CPP_THREADS", string(Threads.nthreads())))
    ubatch = parse(Int, get(ENV, "F64CPP_UBATCH", "64"))
    BLAS.set_num_threads(Threads.nthreads())

    f = read_gguf(model)
    d = F64Dory2.dory2_shape(f.metadata)
    tok = GGUFTokenizer(f)
    ids = Dict(p => Int.(tokenize(tok, read(joinpath(@__DIR__, "..", "nano", "prompts", p * ".txt"), String); parse_special = true)) for p in prompts)
    foreach(p -> resize!(ids[p], min(NTOKENS, length(ids[p]))), prompts)
    @printf("model %s; prompts %s; ids %s; ubatch %d; llama.cpp threads %d, Julia threads %d\n", model, join(prompts, ", "), join([length(ids[p]) for p in prompts], ", "), ubatch, threads, Threads.nthreads())

    fails = String[]
    for k in loops, mode in modes
        last = d.ninput + d.nrec * k + d.nout - 1
        seams = vcat(d.ninput - 1, [d.ninput - 1 + d.nrec * i for i in 1:k], last)
        for p in prompts
            t0 = time()
            dir = mktempdir(outdir; cleanup = false)
            idfile = joinpath(dir, "ids.txt")
            write(idfile, join(ids[p], '\n') * "\n")
            N = length(ids[p])
            log, out = joinpath(dir, "llama.log"), joinpath(dir, "llama.out")
            cmd = `$dumper $model $idfile $dir $(join(seams, ',')) $ubatch $threads --override-kv dory2.num_loops=int:$k --override-kv dory2.recurrent_kv_cache_mode=str:$mode`
            ok = success(pipeline(cmd; stdout = out, stderr = log))
            text = read(log, String)
            ok || error("dump_llamacpp failed for $p, k = $k, $mode (files kept in $dir):\n", read(out, String), text)
            for key in ("dory2.num_loops", "dory2.recurrent_kv_cache_mode")
                occursin(Regex("Using metadata override.*'$key'"), text) || error("llama.cpp's log does not show the override of $key:\n$text")
            end
            t_cpp = time() - t0

            t1 = time()
            taps = Dict(il => zeros(0, 0) for il in seams)
            h64 = F64Dory2.reference_hidden(f, ids[p]; loops = k, kv_mode = mode, chunk = ubatch, verbose = false, taps)
            t_f64 = time() - t1
            hcpp = read_dump(joinpath(dir, "result_norm.bin"), d.n, N)
            rel = [norm(read_dump(joinpath(dir, "l_out-$il.bin"), d.n, N) - taps[il]) / norm(taps[il]) for il in seams]
            rel_norm = norm(hcpp - h64) / norm(h64)

            L = logits(f, hcat(h64, hcpp))
            disagree, bmax, bdis, nbig, gapmax, bad = 0, 0.0, 0.0, 0, 0.0, Int[]
            for t in 1:N
                lf, lc = view(L, :, t), view(L, :, N + t)
                v = Agree.judge(lc, lf, argmax(lc) - 1)
                bmax = max(bmax, v.bound)
                nbig += v.bound > Agree.BOUND_MAX
                if v.top != argmax(lc) - 1
                    disagree += 1
                    bdis = max(bdis, v.bound)
                    gapmax = max(gapmax, v.gap)
                    v.pass || push!(bad, t - 1)
                end
            end
            verdict = isempty(bad) ? "PASS" : "FAIL"
            isempty(bad) || push!(fails, "$p k=$k $mode (positions $(join(bad, ',')))")
            @printf(
                "VERDICT %s k=%d %-9s %-20s N=%d disagree=%d B=%.4f maxgap=%.4f B(all)=%.4f B(all)>1 at %d | rel l_out %s; result_norm %.3e | llama.cpp %.1f s, Float64 %.1f s, total %.1f s\n",
                verdict, k, mode, p, N, disagree, bdis, gapmax, bmax, nbig,
                join(["$il:" * @sprintf("%.3e", r) for (il, r) in zip(seams, rel)], " "), rel_norm, t_cpp, t_f64, time() - t0
            )
            flush(stdout)
            isempty(bad) ? rm(dir; recursive = true) : println("  dumps and llama.cpp's log kept in ", dir)
        end
    end
    isempty(fails) || error("positions where llama.cpp leaves the Float64 path beyond its bound: ", join(fails, "; "))
    println("all configurations pass")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: f64_vs_llamacpp.jl MODEL.gguf OUTDIR")
    main(ARGS[1], ARGS[2])
end
