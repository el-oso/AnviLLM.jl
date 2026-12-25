# Host references for `matmul_few!`: random Q4_K and BF16 weights and wide-range activations, the
# Float64 product of the exactly dequantized weights, each variant's error bound, and an
# emulation of the kernel's lanes on the host (`few_emulate`). Needs `AnviLLM` and
# `LinearAlgebra` loaded by the includer.

const FEW_U = 2.0^-24  # Float32 unit roundoff
const FEW_U16SQ = 2.0^-22  # (Float16 unit roundoff)^2

# `M` rows of `K ÷ 256` random Q4_K blocks, as the kernels' `UInt32` words.
function q4k_random(rng, M, K)
    nb = M * (K ÷ 256)
    bytes = rand(rng, UInt8, 144 * nb)
    for b in 0:(nb - 1)
        d = Float16(0.001 + 0.02 * rand(rng))
        dmin = Float16(0.001 + 0.02 * rand(rng))
        bytes[(144b + 1):(144b + 4)] = reinterpret(UInt8, [d, dmin])
    end
    return collect(reinterpret(UInt32, bytes))
end

# `K × T` activations: standard normal, except in each column one 32-value block whose
# magnitudes span 1e-6 to 1e3 with random signs, and another below `127 * floatmin(Float32)`
# (`Val(:int8)` takes it as zeros). With `big`, a third block holds values of about 5000 of one
# sign, so that a lane's 16-value sum passes 65504.
function few_activations(rng, K, T; big = false)
    x = randn(rng, Float32, K, T)
    for t in 1:T
        b1, b2, b3 = 32 .* randperm(rng, K ÷ 32)[1:3] .- 32
        mags = [1.0e-6; 1.0e3; exp10.(-6 .+ 9 .* rand(rng, 30))]
        x[(b1 + 1):(b1 + 32), t] = Float32.(mags .* rand(rng, (-1, 1), 32))
        x[(b2 + 1):(b2 + 32), t] = Float32.(exp10.(-40 .+ 2 .* rand(rng, 32)) .* rand(rng, (-1, 1), 32))
        big && (x[(b3 + 1):(b3 + 32), t] = Float32.(5000 .* (0.9 .+ 0.2 .* rand(rng, 32))))
    end
    return x
end

# Q4_K rows `rows` (1-based) of `w`, decoded independently of the kernels' helpers (ggml's
# `get_scale_min_k4` and `dequantize_row_q4_K`): the quants `q` (`length(rows) × K`), each
# sub-block's `d * sc` (`a`) and `dmin * m` (`c`), each block's `d` and `dmin` and each sub-block's `sc` and `m`.
function q4k_decode(w::AbstractVector{UInt32}, rows, K)
    NU = K ÷ 256
    bytes = reinterpret(UInt8, w)
    n = length(rows)
    q = zeros(n, K)
    a = zeros(n, 8NU)
    c = zeros(n, 8NU)
    dmin = zeros(n, NU)
    dd = zeros(n, NU)
    sca = zeros(n, 8NU)
    m = zeros(n, 8NU)
    for (i, r) in enumerate(rows), u in 0:(NU - 1)
        o = 144 * ((r - 1) * NU + u)
        blk = view(bytes, (o + 1):(o + 144))
        d = Float64(reinterpret(Float16, blk[1] | UInt16(blk[2]) << 8))
        dm = Float64(reinterpret(Float16, blk[3] | UInt16(blk[4]) << 8))
        sc8 = view(blk, 5:16)
        qs = view(blk, 17:144)
        dmin[i, u + 1] = dm
        dd[i, u + 1] = d
        for s in 0:7
            if s < 4
                sc, mn = sc8[s + 1] & 63, sc8[s + 5] & 63
            else
                sc = (sc8[s + 5] & 0x0f) | ((sc8[s - 3] >> 6) << 4)
                mn = (sc8[s + 5] >> 4) | ((sc8[s + 1] >> 6) << 4)
            end
            a[i, 8u + s + 1] = d * sc
            c[i, 8u + s + 1] = dm * mn
            m[i, 8u + s + 1] = mn
            sca[i, 8u + s + 1] = sc
        end
        for j in 0:3, l in 0:31
            q[i, 256u + 64j + l + 1] = qs[32j + l + 1] & 0x0f
            q[i, 256u + 64j + 32 + l + 1] = qs[32j + l + 1] >> 4
        end
    end
    return (; q, a, c, d = dd, dmin, sc = sca, m)
end

# The dequantized weights (`length(rows) × K`).
q4k_weights(dec) = dec.q .* repeat(dec.a, inner = (1, 32)) .- repeat(dec.c, inner = (1, 32))

# Per group `s` of `width` values (column `s` of the result's second axis): `Σ_k f(q_k) * g(x_k)` over them.
function few_subsums(qf, xg, width = 32)
    n, K = size(qf)
    T = size(xg, 2)
    out = zeros(n, K ÷ width, T)
    for s in 1:(K ÷ width)
        ks = (width * s - width + 1):(width * s)
        out[:, s, :] = view(qf, :, ks) * view(xg, ks, :)
    end
    return out
end

"""
    few_bound(variant, dec, x) -> (y64, bound)

The Float64 product of the dequantized rows `dec` (from `q4k_decode`) with the `K × T`
activations `x`, and a bound on `|y - y64|` for `matmul_few!`'s `variant`, following the
kernel's order of operations (units of wavefront 0, then 1, 2 and 3, each unit's sub-blocks
in order, then the four wavefronts' sums added in order). Each `Float32` rounding of a
value `z` contributes `u * (|z| + 2E)`, with `z` exact and `E` the bound so far (a running
error bound, Higham §3.3). Terms per variant:

- `Val(:f16x2)`: each activation's split `x ≈ hi + lo` loses at most `u16² |x| + 2^-25`
  (Float16 denormals kept); each sub-block's four tile multiplies err by at most
  `4u (|C| + Σ |a b|)` per output (assumed of the hardware: products exact, at most two
  roundings per tile multiply, or one truncation). The minimum term is `dmin Σ_s m_s S_s`
  with `S_s` the `Float32` sum of the sub-block's 32 activations added in pairs (5 roundings
  deep: at most `5.01u Σ |x|`) and the sum over `s` 8 chained multiply-adds (at most
  `8.01u Σ_s m_s |S_s|` of the computed `S_s`, fused or not).
- `Val(:f16x2)` with BF16 rows (`BF16Rows`): each weight is rounded to one `Float16`, losing at
  most `2^-25`, and each activation split into two `Float16` parts, losing `u16² |x| + 2^-25`;
  these losses are added once. Per 16-value step, two tile multiplies
  add straight into the lane's running sum, each erring by `4u (|C| + Σ |a b|)`.
- `Val(:int8)`: rounding each 32 values to `Int8` with scale `s` loses at most
  `s (1/2 + 2^-12)` per value, times `Σ |w|`, and a block of scale 0 (below `floatmin`) all
  of its values, `Σ |w| |x|`; the tile products are exact `Int32`, and so is `c sc` in
  `Float32`. Each unit's `sd = Σ_s dx_s (c_s sc_s)` and `sm = Σ_s m_s sx_s` carry their own
  running bounds (a product and a sum rounding per sub-block, and the rounding of the stored
  `sx`), which `acc - dmin sm` and then `+ d sd` scale by `dmin` and `d`, each with a product
  and a sum rounding. Multiply-adds are counted unfused, which also bounds the fused ones.
"""
function few_bound(variant::Val, dec, x::AbstractMatrix{Float32})
    K, T = size(x)
    NU = K ÷ 256
    W = few_weights(dec)
    n = size(W, 1)
    x64 = Float64.(x)
    y64 = W * x64
    E = zeros(n, T)
    sub = few_terms(variant, dec, x, x64)
    for i in 1:n, t in 1:T
        e = 0.0
        tot = 0.0
        for wave in 0:3
            acc = 0.0
            for u in wave:4:(NU - 1)
                acc, e = few_unit_bound(variant, sub, dec, i, t, u, acc, e)
            end
            if iszero(wave)
                tot = acc
            else
                tot += acc
                e += FEW_U * (abs(tot) + 2e)
            end
        end
        E[i, t] = e + few_input(sub, i, t)
    end
    return y64, E
end

function few_terms(::Val{:f16x2}, dec, x, x64)
    K, T = size(x)
    ax = abs.(x64)
    return (;
        C = few_subsums(dec.q, x64), Q = few_subsums(dec.q, ax), SQ = few_subsums(dec.q, ones(K, 1)),
        S = few_subsums(ones(1, K), x64)[1, :, :], X = few_subsums(ones(1, K), ax)[1, :, :],
    )
end

function few_unit_bound(::Val{:f16x2}, sub, dec, i, t, u, acc, e)
    for s in (8u + 1):(8u + 8)
        a = dec.a[i, s]
        Q = sub.Q[i, s, t]
        e += a * (16 * FEW_U * Q * (1 + 2.0^-10) + FEW_U16SQ * Q + 2.0^-25 * sub.SQ[i, s, 1])
        z = a * sub.C[i, s, t]
        acc += z
        e += FEW_U * (abs(z) + abs(acc) + 2e)
    end
    cm = ab = xa = 0.0
    for s in (8u + 1):(8u + 8)
        m = dec.m[i, s]
        cm += m * sub.S[s, t]
        ab += m * abs(sub.S[s, t])
        xa += m * sub.X[s, t]
    end
    dmin = dec.dmin[i, u + 1]
    e += dmin * (5.01 * FEW_U * xa + 8.01 * FEW_U * (ab + 5.01 * FEW_U * xa))
    z = dmin * cm
    acc -= z
    e += FEW_U * (abs(z) + abs(acc) + 2e)
    return acc, e
end

function few_terms(::Val{:int8}, dec, x, x64)
    K, T = size(x)
    NS = K ÷ 32
    xt = similar(x64)
    xq = similar(x64)
    D = zeros(NS, T)
    for t in 1:T, s in 1:NS
        ks = (32s - 31):(32s)
        d, q = AnviLLM.few_round(ntuple(k -> x[ks[k], t], Val(32)))
        D[s, t] = d
        xq[ks, t] .= q
        xt[ks, t] .= Float64(d) .* q
    end
    return (;
        CQ = few_subsums(dec.q, xq), D, SX = few_subsums(ones(1, K), xt)[1, :, :],
        WA = few_subsums(abs.(q4k_weights(dec)), ones(K, 1))[:, :, 1], WX = few_subsums(abs.(q4k_weights(dec)), abs.(x64)),
    )
end

# The unit's exact counterpart is `d Σ_s sc_s Σ_k q_k x̃_k - dmin Σ_s m_s Σ_k x̃_k` (`x̃` the rounded
# activations), formed as `sd = Σ_s dx_s (c_s sc_s)` and `sm = Σ_s m_s sx_s`, then `acc - dmin sm + d sd`.
# Every multiply-add is counted unfused (a product and a sum rounding), which bounds the fused one too.
function few_unit_bound(::Val{:int8}, sub, dec, i, t, u, acc, e)
    sd = esd = sm = esm = 0.0
    for s in (8u + 1):(8u + 8)
        e += iszero(sub.D[s, t]) ? sub.WX[i, s, t] : sub.WA[i, s] * sub.D[s, t] * (0.5 + 2.0^-12)
        # `dx * Float32(c * sc)`: `c * sc` is exact in `Int32` and in `Float32` (|c sc| < 32 * 127 * 15 * 63 < 2^24).
        z = sub.D[s, t] * dec.sc[i, s] * sub.CQ[i, s, t]
        ep = FEW_U * abs(z)
        sd += z
        esd += ep + FEW_U * (abs(sd) + 2 * (esd + ep))
        # `m * sx`, with `sx = dx * Float32(Σ q)` rounded once (`Σ q` is exact).
        m = dec.m[i, s]
        ex = FEW_U * abs(sub.SX[s, t])
        z = m * sub.SX[s, t]
        ep = m * ex + FEW_U * (abs(z) + 2m * ex)
        sm += z
        esm += ep + FEW_U * (abs(sm) + 2 * (esm + ep))
    end
    for (scale, v, ev, sign) in ((dec.dmin[i, u + 1], sm, esm, -1), (dec.d[i, u + 1], sd, esd, 1))
        z = scale * v
        ep = scale * ev + FEW_U * (abs(z) + 2scale * ev)
        acc += sign * z
        e += ep + FEW_U * (abs(acc) + 2 * (e + ep))
    end
    return acc, e
end

# --- BF16 weights ---------------------------------------------------------------------------

"""
    BF16Rows(W)

BF16 weight rows for `few_bound`: `W` (`n × K`) holds the exact values.
"""
struct BF16Rows
    W::Matrix{Float64}
end

few_weights(dec) = q4k_weights(dec)
few_weights(dec::BF16Rows) = dec.W
# The loss on the inputs a variant's terms add once, outside the running sums.
few_input(sub, i, t) = haskey(sub, :inputs) ? sub.inputs[i, t] : 0.0

# `Float32` values rounded to BF16 (to nearest, ties to even), as bits.
bf16_bits(x::Float32) = (b = reinterpret(UInt32, x); UInt16((b + 0x00007fff + ((b >> 16) & 0x01)) >> 16))
bf16_value(b::UInt16) = reinterpret(Float32, UInt32(b) << 16)

"""
    bf16_random(rng, M, K) -> (words, W)

`M` rows of `K` BF16 weights, as the kernels' `UInt32` words (two values per word, the first in
the low half) and as their exact values `W` (`M × K`). The weights are normal with deviation 0.05,
except that each row holds 4 values in `[2^-24, 2^-17)` and 4 below `2^-25`, which one `Float16`
holds only to within `2^-25`, and every other row one of ±65280, the largest BF16 magnitude below
65504.
"""
function bf16_random(rng, M, K)
    w = 0.05f0 .* randn(rng, Float32, K, M)
    for r in 1:M
        ks = randperm(rng, K)[1:8]
        for (j, k) in enumerate(ks)
            lg = j <= 4 ? -24 + 7 * rand(rng) : -32 + 7 * rand(rng)
            w[k, r] = Float32(exp2(lg)) * rand(rng, (-1, 1))
        end
        isodd(r) && (w[rand(rng, setdiff(1:K, ks)), r] = 65280.0f0 * rand(rng, (-1, 1)))
    end
    bits = bf16_bits.(w)
    W = permutedims(Float64.(bf16_value.(bits)))
    v = vec(bits)
    words = [UInt32(v[2i - 1]) | UInt32(v[2i]) << 16 for i in 1:(length(v) ÷ 2)]
    return words, W
end

# Per 16-value step: `Z`, the exact sum of the products, and `S`, the sum of the magnitudes of
# the parts' products (each value at most its magnitude plus its loss); `inputs`, the losses over
# the whole row: the weight rounded to one `Float16` (`2^-25`, below `2^-17` only) and the
# activation split into two (`u16² |x| + 2^-25`).
function few_terms(::Val{:f16x2}, dec::BF16Rows, x, x64)
    absW, absX = abs.(dec.W), abs.(x64)
    dW = fill(2.0^-25, size(absW))
    dX = FEW_U16SQ .* absX .+ 2.0^-25
    return (;
        Z = few_subsums(dec.W, x64, 16), S = few_subsums(absW .+ dW, absX .+ dX, 16),
        inputs = dW * absX .+ absW * dX .+ dW * dX,
    )
end

# The unit's 16 steps, each two tile multiplies into the running sum: each multiply takes a sum
# that cancellation can leave as large as the exact one's magnitude, its bound and the step's `S`.
function few_unit_bound(::Val{:f16x2}, sub, dec::BF16Rows, i, t, u, acc, e)
    for s in (16u + 1):(16u + 16)
        S = sub.S[i, s, t]
        for _ in 1:2
            e += 4 * FEW_U * (abs(acc) + e + S)
        end
        acc += sub.Z[i, s, t]
    end
    return acc, e
end

"""
    with_bf16_parts(f, P)

`f()` with `AnviLLM.few_bf16_parts` returning `Val(P)`, in the newest world; the definition it
had is restored afterwards.
"""
function with_bf16_parts(f, P)
    old = AnviLLM.few_bf16_parts(nothing)
    Core.eval(AnviLLM, :(few_bf16_parts(backend) = Val($P)))
    try
        return Base.invokelatest(f)
    finally
        Core.eval(AnviLLM, :(few_bf16_parts(backend) = $old))
    end
end

# --- The kernel's lanes on the host ---------------------------------------------------------

# One wavefront of 32 tasks: each lane's `mma_tile` and `mma_tile_i8` wait until all 32 lanes
# have called it, and the last computes the tile product for all of them (products and sums
# in Float64, rounded to Float32 once).
mutable struct FewWave
    frags::Vector{Any}
    outs::Vector{Any}
    n::Int
    gen::Int
    cond::Base.Condition
end
FewWave() = FewWave(Vector{Any}(undef, 32), Vector{Any}(undef, 32), 0, 0, Base.Condition())

function few_wave_mma(e::FewWave, a, b, c, f)
    lane = task_local_storage(:few_lane)::Int
    e.frags[lane + 1] = (a, b, c)
    e.n += 1
    g = e.gen
    if e.n == 32
        A = zeros(16, 16)
        B = zeros(16, 16)
        for l in 0:31, k in 0:7
            fa, fb, _ = e.frags[l + 1]
            A[l % 16 + 1, 8 * (l ÷ 16) + k + 1] = f(fa, k, true)
            B[8 * (l ÷ 16) + k + 1, l % 16 + 1] = f(fb, k, false)
        end
        D = A * B
        for l in 0:31
            fc = e.frags[l + 1][3]
            e.outs[l + 1] = ntuple(v -> convert(eltype(fc), fc[v] + D[8 * (l ÷ 16) + v, l % 16 + 1]), Val(8))
        end
        e.n = 0
        e.gen += 1
        notify(e.cond)
    else
        while e.gen == g
            wait(e.cond)
        end
    end
    return e.outs[lane + 1]
end

few_f16val(x::NTuple{8, Float16}, k, _) = Float64(x[k + 1])
function few_i8val(x::NTuple{2, UInt32}, k, signed)
    b = (x[k ÷ 4 + 1] >> (8 * (k % 4))) % UInt8
    return Float64(signed ? reinterpret(Int8, b) : b)
end
AnviLLM.mma_tile(a::NTuple{8, Float16}, b::NTuple{8, Float16}, c::NTuple{8, Float32}, e::FewWave) = few_wave_mma(e, a, b, c, few_f16val)::NTuple{8, Float32}
AnviLLM.mma_tile_i8(a::NTuple{2, UInt32}, b::NTuple{2, UInt32}, c::NTuple{8, Int32}, e::FewWave) = few_wave_mma(e, a, b, c, few_i8val)::NTuple{8, Int32}

"""
    few_emulate(variant, w, x::Matrix{Float32}, M; pair = nothing, fmt = Q4KFormat()) -> y::Matrix{Float32}

`matmul_few!`'s result computed on the host by the kernel's own per-lane functions
(`few_lane`, `few_park!`, `few_total`, `few_store!`, for `Val(:int8)` `few_quant_sub!`, and for
`Val(:f16x2)` `few_pre_sub!`), with every wavefront's 32 lanes run as
tasks around a host tile multiply. `w` holds weights of format `fmt`.
"""
function few_emulate(variant::Val, w::Vector{UInt32}, x::Matrix{Float32}, M; pair = nothing, fmt = AnviLLM.Q4KFormat())
    K, T = size(x)
    NU = K ÷ 256
    xv = vec(copy(x))
    y = zeros(Float32, M * T)
    xs = if variant === Val(:int8)
        q = zeros(Int8, NU * AnviLLM.FEW_UNIT_BYTES)
        for u in 0:(NU - 1), s in 0:7, t in 0:(T - 1)
            AnviLLM.few_quant_sub!(q, xv, pair, t, u, s, K)
        end
        q
    else
        p = zeros(Int8, AnviLLM.few_scratch_length(AnviLLM.QWeight(w, fmt, K, M), T, variant))
        nsub = T * K ÷ 32
        GC.@preserve p for i in 0:(nsub - 1)
            AnviLLM.few_pre_sub!(p, xv, pair, i, nsub)
        end
        p
    end
    H = T <= 8 ? 8 : 16
    loads = AnviLLM.few_loads(pair)
    GC.@preserve w xs xv y for g in 1:cld(M, 16)
        row0 = (g - 1) * 16
        accs = map(0:3) do wave
            e = FewWave()
            tasks = map(0:31) do lane
                @task begin
                    task_local_storage(:few_lane, lane)
                    AnviLLM.few_lane(variant, fmt, w, xs, nothing, row0, wave, lane, T, Val(K), Val(M), Val(H), loads, e)
                end
            end
            foreach(schedule, tasks)
            map(fetch, tasks)
        end
        part = zeros(Float32, 3 * 8 * 32)
        for wave in 1:3, lane in 0:31
            AnviLLM.few_park!(part, accs[wave + 1][lane + 1], wave, lane)
        end
        for lane in 0:31
            AnviLLM.few_store!(y, AnviLLM.few_total(part, accs[1][lane + 1], lane), row0, lane, T, M, 0, M)
        end
    end
    return reshape(y, M, T)
end
