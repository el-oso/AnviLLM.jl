# Verify time by chunk length T inside DFlash cycles, per product route variant, on Muse Glimmer 1.5 with a DFlash drafter:
#
#   julia -t 4 --project=AnviLLMServer bench/dflash/verify_step.jl TARGET DRAFTER
#
# DRAFT_MAX (one value, d), PROMPTS (the first two by default) and NVERIFY (rounds, 30) come from the environment.
# For each variant in VARIANTS (comma list, default "base,cols8,few3"), `PRODUCT_ROUTES` is changed for the target's
# product shapes (`TARGET_SHAPES`) at T = 1 to d + 1, a new state and speculator are made, and `verify_sweep` of
# cycle_breakdown.jl prints the verify median per T (`VERIFY` lines, with the variant on a `VARIANT` line before them):
#
#   base   the table as it is
#   cols8  `:cols` at every T <= COLS_MAX
#   few3   `:few` at every T in FEW_COLS
#   colsN / fewN   `:cols` at T <= N (the table above N), or `:few` at T >= N
#
# Then, with the table as it is and a state without graphs (every verify runs directly), NPROF rounds of phased cycles
# at T = 1 to d + 1 with a timing event pair around every launch: `PROFILE T label launches_per_cycle device_µs_per_cycle`
# for the verify phase, and `PROFILETOTAL T launches device_µs`.
include(joinpath(@__DIR__, "cycle_breakdown.jl"))

# The (K, M) of Muse Glimmer 1.5's products: gate and up, down, qkv, output projection, logits.
const TARGET_SHAPES = ((6656, 19968), (19968, 6656), (6656, 8704), (4096, 6656), (6656, 202048))
const VARIANTS = String.(split(get(ENV, "VARIANTS", "base,cols8,few3"), ','))

# The route `variant` gives a product at `T` columns, `nothing` for the table's own.
function variant_route(variant, T)
    variant == "base" && return nothing
    mc = match(r"^cols(\d+)$", variant)
    isnothing(mc) || return T <= parse(Int, mc[1]) ? :cols : nothing
    mf = match(r"^few(\d+)$", variant)
    isnothing(mf) || return T >= parse(Int, mf[1]) && T in AnviLLM.FEW_COLS ? :few : nothing
    throw(ArgumentError("unknown variant $variant"))
end

# Runs `f()` with `PRODUCT_ROUTES` changed as `variant` says for the target shapes at T = 1:Tmax, then restores it.
function with_routes(f, variant, Tmax)
    R = AnviLLM.PRODUCT_ROUTES
    saved = copy(R)
    try
        for (K, M) in TARGET_SHAPES, T in 1:Tmax
            r = variant_route(variant, T)
            isnothing(r) && continue
            R[(:Q4KFormat, K, M, T)] = (route = r, us = NaN, log = :T3r)
        end
        println("VARIANT ", variant, ": ", join(("$K×$M T=$T $(R[(:Q4KFormat, K, M, T)].route)" for (K, M) in TARGET_SHAPES for T in 1:Tmax if haskey(R, (:Q4KFormat, K, M, T))), ", "))
        flush(stdout)
        return f()
    finally
        empty!(R)
        merge!(R, saved)
    end
end

# NPROF rounds of phased cycles at T = 1:(d + 1) with every verify launch timed; per T and kernel label, launches and
# device µs per cycle.
function verify_profile(sp, prompt, d, rounds)
    AnviLLM.start!(sp, prompt)
    sums = Dict{Tuple{Int, String}, Tuple{Float64, Int}}()
    for _ in 1:rounds, T in 1:(d + 1)
        _, _, _, path, Tv, kernels = phased_cycle!(sp, T - 1; prof = true)
        Tv == T || error("a cycle limited to $(T - 1) drafts verified $Tv positions")
        path === :direct || error("the profiled verify took the $path path, not :direct")
        dt, cnt = kernels[:verify]
        for (l, v) in dt
            s = get(sums, (T, l), (0.0, 0))
            sums[(T, l)] = (s[1] + v, s[2] + cnt[l])
        end
    end
    return sums
end

function main(target, drafter)
    println("pathof(AnviLLM) = ", pathof(AnviLLM))
    d = only(DRAFT_MAX)
    dir = target_dir(target)
    f0 = read_gguf(target)
    tok = GGUFTokenizer(f0)
    ids = prompt_ids(f0, tok, dir)
    nctx = context_length(ids)
    f, m = load_target(target, nctx)
    head = load_dflash(read_gguf(drafter), ROCArray, m)
    report("after loading the target and the drafter")
    names = haskey(ENV, "PROMPTS") ? PROMPTS : ALL_PROMPTS[1:2]
    for variant in VARIANTS
        with_routes(variant, d + 1) do
            st = ModelState(m, ROCArray; nctx, chunk = 512, capture = head.target_layers)
            ds = DFlashState(head, m; ctx = nctx, chunk = 512)
            sp = Speculator(m, head, st, ds; nmax = d, p_min = P_MIN)
            foreach(p -> verify_sweep(sp, p, ids[p], d, NVERIFY), names)
            release!(sp)
            foreach(release!, (ds, st))
        end
    end
    st = ModelState(m, ROCArray; nctx, chunk = 512, capture = head.target_layers, graphs = false)
    ds = DFlashState(head, m; ctx = nctx, chunk = 512)
    sp = Speculator(m, head, st, ds; nmax = d, p_min = P_MIN)
    COUNT[] = true
    sums = Dict{Tuple{Int, String}, Tuple{Float64, Int}}()
    for p in names
        mergewith!((a, b) -> a .+ b, sums, verify_profile(sp, ids[p], d, NPROF))
    end
    COUNT[] = false
    n = NPROF * length(names)
    for T in 1:(d + 1)
        ks = sort([(l, v...) for ((t, l), v) in sums if t == T]; by = x -> -x[2])
        for (l, v, c) in ks
            @printf("PROFILE %d %s %.1f %.1f\n", T, replace(l, ' ' => '@'), c / n, v / n)
        end
        @printf("PROFILETOTAL %d %.1f %.1f\n", T, sum(x -> x[3], ks) / n, sum(x -> x[2], ks) / n)
    end
    flush(stdout)
    release!(sp)
    report("at the end")
    foreach(release!, (ds, st, head, m))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
