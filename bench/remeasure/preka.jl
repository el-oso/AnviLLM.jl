# The hand-written `@roc` kernels that preceded the KernelAbstractions port in `src/quant/`.
# Kept here only as the "before" side of `cmp.jl`'s before/after timing comparison: same
# lane tiling, same vector loads, same arithmetic as the KA kernels, but dispatched through
# `AMDGPU.@roc` directly and reduced with `shfl_xor` inside the kernel body. The launch
# wrappers perform no host-side argument validation. Not part of the package.
module PreKA

using AMDGPU
using AMDGPU: Device

const Q6K_BLOCK_BYTES = 210

@inline byte(s0, s1, s2, i) = ((i < 4 ? s0 : i < 8 ? s1 : s2) >> (8 * (i % 4))) & 0xff

@inline function scale_min(s0, s1, s2, jj)
    if jj < 4
        return Float32(byte(s0, s1, s2, jj) & 63), Float32(byte(s0, s1, s2, jj + 4) & 63)
    else
        sc = (byte(s0, s1, s2, jj + 4) & 0x0f) | ((byte(s0, s1, s2, jj - 4) >> 6) << 4)
        mn = (byte(s0, s1, s2, jj + 4) >> 4) | ((byte(s0, s1, s2, jj) >> 6) << 4)
        return Float32(sc), Float32(mn)
    end
end

@inline unval(::Val{N}) where {N} = N

# Physical shuffle width: capped at the hardware wavefront, a power of two.
const WF = Int(AMDGPU.HIP.wavefrontsize(AMDGPU.device()))

@inline function tiling(L)
    Lphys = min(WF, nextpow(2, L))
    nreps = cld(L, Lphys)
    return Lphys, nreps
end

function q4k_mv_id!(y, w, x, ids, Kv, Mv, XSv, Lpv, NRv)
    K = unval(Kv); M = unval(Mv); XSTRIDE = unval(XSv)
    Lphys = unval(Lpv); nreps = unval(NRv)
    NSB = K ÷ 256
    L = 4 * NSB
    tid = Int(workitemIdx().x) - 1
    rows_per_wg = 256 ÷ Lphys
    slot = Int(workgroupIdx().y) - 1
    rloc, plane = divrem(tid, Lphys)
    r = (Int(workgroupIdx().x) - 1) * rows_per_wg + rloc
    if r >= M
        return
    end
    e = Int(ids[slot + 1])
    wp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    xp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{Float32}}, 1}, pointer(x))
    acc = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            sb, j = divrem(lane, 4)
            base = ((e * M + r) * NSB + sb) * 36
            dm = w[base + 1]
            d = Float32(reinterpret(Float16, UInt16(dm & 0xffff)))
            dmin = Float32(reinterpret(Float16, UInt16(dm >> 16)))
            s0 = w[base + 2]; s1 = w[base + 3]; s2 = w[base + 4]
            sc1, m1 = scale_min(s0, s1, s2, 2j)
            sc2, m2 = scale_min(s0, s1, s2, 2j + 1)
            xoff = slot * XSTRIDE + sb * 256 + j * 64
            qoff = base + 4 + j * 8
            dot1 = 0.0f0; dot2 = 0.0f0; xs1 = 0.0f0; xs2 = 0.0f0
            Base.Cartesian.@nexprs 2 qi -> begin
                qv = unsafe_load(wp, (qoff >> 2) + qi, Val(16))
                Base.Cartesian.@nexprs 4 vi -> begin
                    xa = unsafe_load(xp, (xoff >> 2) + (qi - 1) * 4 + vi, Val(16))
                    xb = unsafe_load(xp, ((xoff + 32) >> 2) + (qi - 1) * 4 + vi, Val(16))
                    q = qv[vi].value
                    Base.Cartesian.@nexprs 4 bi -> begin
                        qb = (q >> (8 * (bi - 1))) & 0xff
                        dot1 += Float32(qb & 0x0f) * xa[bi].value
                        dot2 += Float32(qb >> 4) * xb[bi].value
                        xs1 += xa[bi].value
                        xs2 += xb[bi].value
                    end
                end
            end
            acc += d * (sc1 * dot1 + sc2 * dot2) - dmin * (m1 * xs1 + m2 * xs2)
        end
    end
    o = Lphys ÷ 2
    while o >= 1
        acc += Device.shfl_xor(acc, Cint(o))
        o ÷= 2
    end
    if iszero(plane)
        y[slot * M + r + 1] = acc
    end
    return
end

function launch!(y, w, x, ids, K, M, xstride)
    L = 4 * (K ÷ 256)
    Lphys, nreps = tiling(L)
    rows_per_wg = 256 ÷ Lphys
    gx = cld(M, rows_per_wg)
    @roc groupsize = 256 gridsize = (gx, length(ids)) q4k_mv_id!(
        y, w, x, ids, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps)
    )
    return nothing
end

function q4k_mv_id2!(y1, y2, w1, w2, x, ids, Kv, Mv, XSv, Lpv, NRv)
    K = unval(Kv); M = unval(Mv); XSTRIDE = unval(XSv)
    Lphys = unval(Lpv); nreps = unval(NRv)
    NSB = K ÷ 256
    L = 4 * NSB
    tid = Int(workitemIdx().x) - 1
    rows_per_wg = 256 ÷ Lphys
    slot = Int(workgroupIdx().y) - 1
    rloc, plane = divrem(tid, Lphys)
    r = (Int(workgroupIdx().x) - 1) * rows_per_wg + rloc
    if r >= M
        return
    end
    e = Int(ids[slot + 1])
    wp1 = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w1))
    wp2 = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w2))
    xp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{Float32}}, 1}, pointer(x))
    acc1 = 0.0f0; acc2 = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            sb, j = divrem(lane, 4)
            base = ((e * M + r) * NSB + sb) * 36
            dm1 = w1[base + 1]; dm2 = w2[base + 1]
            d1 = Float32(reinterpret(Float16, UInt16(dm1 & 0xffff))); dmin1 = Float32(reinterpret(Float16, UInt16(dm1 >> 16)))
            d2 = Float32(reinterpret(Float16, UInt16(dm2 & 0xffff))); dmin2 = Float32(reinterpret(Float16, UInt16(dm2 >> 16)))
            s01 = w1[base + 2]; s11 = w1[base + 3]; s21 = w1[base + 4]
            s02 = w2[base + 2]; s12 = w2[base + 3]; s22 = w2[base + 4]
            sc11, m11 = scale_min(s01, s11, s21, 2j); sc21, m21 = scale_min(s01, s11, s21, 2j + 1)
            sc12, m12 = scale_min(s02, s12, s22, 2j); sc22, m22 = scale_min(s02, s12, s22, 2j + 1)
            xoff = slot * XSTRIDE + sb * 256 + j * 64
            qoff = base + 4 + j * 8
            dot11 = 0.0f0; dot21 = 0.0f0; dot12 = 0.0f0; dot22 = 0.0f0; xs1 = 0.0f0; xs2 = 0.0f0
            Base.Cartesian.@nexprs 2 qi -> begin
                qv1 = unsafe_load(wp1, (qoff >> 2) + qi, Val(16))
                qv2 = unsafe_load(wp2, (qoff >> 2) + qi, Val(16))
                Base.Cartesian.@nexprs 4 vi -> begin
                    xa = unsafe_load(xp, (xoff >> 2) + (qi - 1) * 4 + vi, Val(16))
                    xb = unsafe_load(xp, ((xoff + 32) >> 2) + (qi - 1) * 4 + vi, Val(16))
                    q1 = qv1[vi].value
                    q2 = qv2[vi].value
                    Base.Cartesian.@nexprs 4 bi -> begin
                        qb1 = (q1 >> (8 * (bi - 1))) & 0xff
                        qb2 = (q2 >> (8 * (bi - 1))) & 0xff
                        dot11 += Float32(qb1 & 0x0f) * xa[bi].value
                        dot21 += Float32(qb1 >> 4) * xb[bi].value
                        dot12 += Float32(qb2 & 0x0f) * xa[bi].value
                        dot22 += Float32(qb2 >> 4) * xb[bi].value
                        xs1 += xa[bi].value
                        xs2 += xb[bi].value
                    end
                end
            end
            acc1 += d1 * (sc11 * dot11 + sc21 * dot21) - dmin1 * (m11 * xs1 + m21 * xs2)
            acc2 += d2 * (sc12 * dot12 + sc22 * dot22) - dmin2 * (m12 * xs1 + m22 * xs2)
        end
    end
    o = Lphys ÷ 2
    while o >= 1
        acc1 += Device.shfl_xor(acc1, Cint(o))
        acc2 += Device.shfl_xor(acc2, Cint(o))
        o ÷= 2
    end
    if iszero(plane)
        y1[slot * M + r + 1] = acc1
        y2[slot * M + r + 1] = acc2
    end
    return
end

function launch2!(y1, y2, w1, w2, x, ids, K, M, xstride)
    L = 4 * (K ÷ 256)
    Lphys, nreps = tiling(L)
    rows_per_wg = 256 ÷ Lphys
    gx = cld(M, rows_per_wg)
    @roc groupsize = 256 gridsize = (gx, length(ids)) q4k_mv_id2!(
        y1, y2, w1, w2, x, ids, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps)
    )
    return nothing
end

function q4k_mv_id_rw!(ystage, w, x, ids, rw, Kv, Mv, XSv, Lpv, NRv)
    K = unval(Kv); M = unval(Mv); XSTRIDE = unval(XSv)
    Lphys = unval(Lpv); nreps = unval(NRv)
    NSB = K ÷ 256
    L = 4 * NSB
    tid = Int(workitemIdx().x) - 1
    rows_per_wg = 256 ÷ Lphys
    slot = Int(workgroupIdx().y) - 1
    rloc, plane = divrem(tid, Lphys)
    r = (Int(workgroupIdx().x) - 1) * rows_per_wg + rloc
    if r >= M
        return
    end
    e = Int(ids[slot + 1])
    wp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{UInt32}}, 1}, pointer(w))
    xp = reinterpret(Core.LLVMPtr{NTuple{4, VecElement{Float32}}, 1}, pointer(x))
    acc = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            sb, j = divrem(lane, 4)
            base = ((e * M + r) * NSB + sb) * 36
            dm = w[base + 1]
            d = Float32(reinterpret(Float16, UInt16(dm & 0xffff)))
            dmin = Float32(reinterpret(Float16, UInt16(dm >> 16)))
            s0 = w[base + 2]; s1 = w[base + 3]; s2 = w[base + 4]
            sc1, m1 = scale_min(s0, s1, s2, 2j)
            sc2, m2 = scale_min(s0, s1, s2, 2j + 1)
            xoff = slot * XSTRIDE + sb * 256 + j * 64
            qoff = base + 4 + j * 8
            dot1 = 0.0f0; dot2 = 0.0f0; xs1 = 0.0f0; xs2 = 0.0f0
            Base.Cartesian.@nexprs 2 qi -> begin
                qv = unsafe_load(wp, (qoff >> 2) + qi, Val(16))
                Base.Cartesian.@nexprs 4 vi -> begin
                    xa = unsafe_load(xp, (xoff >> 2) + (qi - 1) * 4 + vi, Val(16))
                    xb = unsafe_load(xp, ((xoff + 32) >> 2) + (qi - 1) * 4 + vi, Val(16))
                    q = qv[vi].value
                    Base.Cartesian.@nexprs 4 bi -> begin
                        qb = (q >> (8 * (bi - 1))) & 0xff
                        dot1 += Float32(qb & 0x0f) * xa[bi].value
                        dot2 += Float32(qb >> 4) * xb[bi].value
                        xs1 += xa[bi].value
                        xs2 += xb[bi].value
                    end
                end
            end
            acc += d * (sc1 * dot1 + sc2 * dot2) - dmin * (m1 * xs1 + m2 * xs2)
        end
    end
    o = Lphys ÷ 2
    while o >= 1
        acc += Device.shfl_xor(acc, Cint(o))
        o ÷= 2
    end
    if iszero(plane)
        ystage[slot * M + r + 1] = rw[slot + 1] * acc
    end
    return
end

function reduce_experts!(yout, ystage, Mv, NUv)
    M = unval(Mv); NUc = unval(NUv)
    r = Int(workitemIdx().x) - 1 + (Int(workgroupIdx().x) - 1) * 256   # always launched with groupsize=256
    if r >= M
        return
    end
    acc = 0.0f0
    for s in 0:(NUc - 1)
        acc += ystage[s * M + r + 1]
    end
    yout[r + 1] = acc
    return
end

function launch_rw!(ystage, yout, w, x, ids, rw, K, M, xstride)
    L = 4 * (K ÷ 256)
    Lphys, nreps = tiling(L)
    rows_per_wg = 256 ÷ Lphys
    gx = cld(M, rows_per_wg)
    nu = length(ids)
    @roc groupsize = 256 gridsize = (gx, nu) q4k_mv_id_rw!(
        ystage, w, x, ids, rw, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps)
    )
    @roc groupsize = 256 gridsize = cld(M, 256) reduce_experts!(yout, ystage, Val(M), Val(nu))
    return nothing
end

function q6k_mv_id!(y, w, x, ids, Kv, Mv, XSv, Lpv, NRv)
    K = unval(Kv); M = unval(Mv); XSTRIDE = unval(XSv)
    Lphys = unval(Lpv); nreps = unval(NRv)
    NSB = K ÷ 256
    L = 16 * NSB
    tid = Int(workitemIdx().x) - 1
    rows_per_wg = 256 ÷ Lphys
    slot = Int(workgroupIdx().y) - 1
    rloc, plane = divrem(tid, Lphys)
    r = (Int(workgroupIdx().x) - 1) * rows_per_wg + rloc
    if r >= M
        return
    end
    e = Int(ids[slot + 1])
    acc = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            sb, c = divrem(lane, 16)
            half, cp = divrem(c, 8)
            qv, is = divrem(cp, 2)
            base = ((e * M + r) * NSB + sb) * Q6K_BLOCK_BYTES
            ql_base = base + half * 64
            qh_base = base + 128 + half * 32
            sc_base = base + 192 + half * 8
            d_base = base + 208
            d16 = UInt16(w[d_base + 1]) | (UInt16(w[d_base + 2]) << 8)
            d = Float32(reinterpret(Float16, d16))
            sc = Float32(reinterpret(Int8, w[sc_base + is + 2 * qv + 1]))
            xoff = slot * XSTRIDE + sb * 256 + half * 128 + qv * 32 + is * 16
            qloff = iseven(qv) ? 0 : 32
            nibhi = qv >= 2
            qhshift = 2 * qv
            bp = reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w))
            qlv = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{16, VecElement{UInt8}}, 1}, bp + (ql_base + qloff + is * 16)), 1, Val(2))
            qhv = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{16, VecElement{UInt8}}, 1}, bp + (qh_base + is * 16)), 1, Val(2))
            dot = 0.0f0
            Base.Cartesian.@nexprs 16 i -> begin
                qlbyte = qlv[i].value
                nib = nibhi ? (qlbyte >> 4) : (qlbyte & 0x0f)
                qhbyte = qhv[i].value
                qhb = (qhbyte >> qhshift) & 0x03
                qval = Float32(Int32(nib | (qhb << 4)) - 32)
                dot += qval * x[xoff + i]
            end
            acc += d * sc * dot
        end
    end
    o = Lphys ÷ 2
    while o >= 1
        acc += Device.shfl_xor(acc, Cint(o))
        o ÷= 2
    end
    if iszero(plane)
        y[slot * M + r + 1] = acc
    end
    return
end

function launch_q6k!(y, w, x, ids, K, M, xstride)
    L = 16 * (K ÷ 256)
    Lphys, nreps = tiling(L)
    rows_per_wg = 256 ÷ Lphys
    gx = cld(M, rows_per_wg)
    @roc groupsize = 256 gridsize = (gx, length(ids)) q6k_mv_id!(
        y, w, x, ids, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps)
    )
    return nothing
end

function q6k_mv_id_rw!(ystage, w, x, ids, rw, Kv, Mv, XSv, Lpv, NRv)
    K = unval(Kv); M = unval(Mv); XSTRIDE = unval(XSv)
    Lphys = unval(Lpv); nreps = unval(NRv)
    NSB = K ÷ 256
    L = 16 * NSB
    tid = Int(workitemIdx().x) - 1
    rows_per_wg = 256 ÷ Lphys
    slot = Int(workgroupIdx().y) - 1
    rloc, plane = divrem(tid, Lphys)
    r = (Int(workgroupIdx().x) - 1) * rows_per_wg + rloc
    if r >= M
        return
    end
    e = Int(ids[slot + 1])
    acc = 0.0f0
    for rep in 0:(nreps - 1)
        lane = plane + rep * Lphys
        if lane < L
            sb, c = divrem(lane, 16)
            half, cp = divrem(c, 8)
            qv, is = divrem(cp, 2)
            base = ((e * M + r) * NSB + sb) * Q6K_BLOCK_BYTES
            ql_base = base + half * 64
            qh_base = base + 128 + half * 32
            sc_base = base + 192 + half * 8
            d_base = base + 208
            d16 = UInt16(w[d_base + 1]) | (UInt16(w[d_base + 2]) << 8)
            d = Float32(reinterpret(Float16, d16))
            sc = Float32(reinterpret(Int8, w[sc_base + is + 2 * qv + 1]))
            xoff = slot * XSTRIDE + sb * 256 + half * 128 + qv * 32 + is * 16
            qloff = iseven(qv) ? 0 : 32
            nibhi = qv >= 2
            qhshift = 2 * qv
            bp = reinterpret(Core.LLVMPtr{UInt8, 1}, pointer(w))
            qlv = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{16, VecElement{UInt8}}, 1}, bp + (ql_base + qloff + is * 16)), 1, Val(2))
            qhv = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{16, VecElement{UInt8}}, 1}, bp + (qh_base + is * 16)), 1, Val(2))
            dot = 0.0f0
            Base.Cartesian.@nexprs 16 i -> begin
                qlbyte = qlv[i].value
                nib = nibhi ? (qlbyte >> 4) : (qlbyte & 0x0f)
                qhbyte = qhv[i].value
                qhb = (qhbyte >> qhshift) & 0x03
                qval = Float32(Int32(nib | (qhb << 4)) - 32)
                dot += qval * x[xoff + i]
            end
            acc += d * sc * dot
        end
    end
    o = Lphys ÷ 2
    while o >= 1
        acc += Device.shfl_xor(acc, Cint(o))
        o ÷= 2
    end
    if iszero(plane)
        ystage[slot * M + r + 1] = rw[slot + 1] * acc
    end
    return
end

function launch_rw_q6k!(ystage, yout, w, x, ids, rw, K, M, xstride)
    L = 16 * (K ÷ 256)
    Lphys, nreps = tiling(L)
    rows_per_wg = 256 ÷ Lphys
    gx = cld(M, rows_per_wg)
    nu = length(ids)
    @roc groupsize = 256 gridsize = (gx, nu) q6k_mv_id_rw!(
        ystage, w, x, ids, rw, Val(K), Val(M), Val(xstride), Val(Lphys), Val(nreps)
    )
    @roc groupsize = 256 gridsize = cld(M, 256) reduce_experts!(yout, ystage, Val(M), Val(nu))
    return nothing
end

end # module PreKA
