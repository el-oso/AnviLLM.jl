@testmodule RefCPU begin

    export ref_dot_q4k, ref_dot_q6k, ref_row_q4k, ref_row_q6k, ref_row_q4_0, ref_row_q8_0, ref_row_q5k, ref_row_f32

    # Independent correctness oracle: a plain scalar translation of ggml's own published
    # dequantize_row_* functions (ggml-quants.c), fused with a dot product, over one block at
    # a time. Deliberately does not share any of AnviLLM's
    # vectorized-load/tiled-reduction machinery, so it tests that machinery rather than
    # assuming it.

    @inline _refbyte(s0, s1, s2, i) = ((i < 4 ? s0 : i < 8 ? s1 : s2) >> (8 * (i % 4))) & 0xff
    @inline function _refscale_min(s0, s1, s2, jj)
        if jj < 4
            return Float64(_refbyte(s0, s1, s2, jj) & 63), Float64(_refbyte(s0, s1, s2, jj + 4) & 63)
        else
            sc = (_refbyte(s0, s1, s2, jj + 4) & 0x0f) | ((_refbyte(s0, s1, s2, jj - 4) >> 6) << 4)
            mn = (_refbyte(s0, s1, s2, jj + 4) >> 4) | ((_refbyte(s0, s1, s2, jj) >> 6) << 4)
            return Float64(sc), Float64(mn)
        end
    end

    """
        ref_dot_q4k(w, base, x, xoff) -> Float64

    Dot product of one Q4_K superblock (word offset `base`, 0-indexed) against
    `x[xoff+1:xoff+256]`, computed by dequantizing exactly as ggml's `dequantize_row_q4_K`
    does.
    """
    function ref_dot_q4k(w::AbstractVector{UInt32}, base::Integer, x::AbstractVector{Float32}, xoff::Integer)
        dm = w[base + 1]
        d = Float64(reinterpret(Float16, UInt16(dm & 0xffff)))
        dmin = Float64(reinterpret(Float16, UInt16(dm >> 16)))
        s0 = w[base + 2]
        s1 = w[base + 3]
        s2 = w[base + 4]
        qbyte(b) = (w[base + 5 + (b ÷ 4)] >> (8 * (b % 4))) & 0xff
        acc = 0.0
        is = 0
        qoff = 0
        for _ in 1:4
            sc1, m1 = _refscale_min(s0, s1, s2, is)
            sc2, m2 = _refscale_min(s0, s1, s2, is + 1)
            d1 = d * sc1
            mm1 = dmin * m1
            d2 = d * sc2
            mm2 = dmin * m2
            for l in 0:31
                acc += (d1 * (qbyte(qoff + l) & 0x0f) - mm1) * Float64(x[xoff + qoff * 2 + l + 1])
            end
            for l in 0:31
                acc += (d2 * (qbyte(qoff + l) >> 4) - mm2) * Float64(x[xoff + qoff * 2 + 32 + l + 1])
            end
            qoff += 32
            is += 2
        end
        return acc
    end

    """
        ref_dot_q6k(w, base, x, xoff) -> Float64

    Dot product of one Q6_K superblock (byte offset `base`, 0-indexed) against
    `x[xoff+1:xoff+256]`, computed by dequantizing exactly as ggml's `dequantize_row_q6_K`
    does.
    """
    function ref_dot_q6k(w::AbstractVector{UInt8}, base::Integer, x::AbstractVector{Float32}, xoff::Integer)
        d = Float64(reinterpret(Float16, UInt16(w[base + 209]) | (UInt16(w[base + 210]) << 8)))
        qlb(b) = w[base + 1 + b]
        qhb(b) = w[base + 129 + b]
        scb(b) = reinterpret(Int8, w[base + 193 + b])
        acc = 0.0
        for nIdx in 0:1
            ql_off = nIdx * 64
            qh_off = nIdx * 32
            sc_off = nIdx * 8
            n = nIdx * 128
            for l in 0:31
                is = l ÷ 16
                qlv1 = qlb(ql_off + l)
                qlv2 = qlb(ql_off + l + 32)
                qhv = qhb(qh_off + l)
                q1 = Float64(Int8((qlv1 & 0x0f) | (((qhv >> 0) & 0x03) << 4)) - 32)
                q2 = Float64(Int8((qlv2 & 0x0f) | (((qhv >> 2) & 0x03) << 4)) - 32)
                q3 = Float64(Int8((qlv1 >> 4) | (((qhv >> 4) & 0x03) << 4)) - 32)
                q4 = Float64(Int8((qlv2 >> 4) | (((qhv >> 6) & 0x03) << 4)) - 32)
                sc1 = Float64(scb(sc_off + is + 0))
                sc2 = Float64(scb(sc_off + is + 2))
                sc3 = Float64(scb(sc_off + is + 4))
                sc4 = Float64(scb(sc_off + is + 6))
                acc += d * sc1 * q1 * Float64(x[xoff + n + l + 1])
                acc += d * sc2 * q2 * Float64(x[xoff + n + l + 32 + 1])
                acc += d * sc3 * q3 * Float64(x[xoff + n + l + 64 + 1])
                acc += d * sc4 * q4 * Float64(x[xoff + n + l + 96 + 1])
            end
        end
        return acc
    end

    """
        ref_dot_q5k(w, base, x, xoff) -> Float64

    Dot product of one Q5_K superblock (word offset `base`, 0-indexed) against
    `x[xoff+1:xoff+256]`, dequantized as ggml's `dequantize_row_q5_K` does.
    """
    function ref_dot_q5k(w::AbstractVector{UInt32}, base::Integer, x::AbstractVector{Float32}, xoff::Integer)
        byte(b) = (w[base + 1 + (b ÷ 4)] >> (8 * (b % 4))) & 0xff
        dm = w[base + 1]
        d = Float64(reinterpret(Float16, UInt16(dm & 0xffff)))
        dmin = Float64(reinterpret(Float16, UInt16(dm >> 16)))
        s0 = w[base + 2]
        s1 = w[base + 3]
        s2 = w[base + 4]
        acc = 0.0
        y = 0
        for (k, j) in enumerate(0:64:255)
            is = 2 * (k - 1)
            sc1, m1 = _refscale_min(s0, s1, s2, is)
            sc2, m2 = _refscale_min(s0, s1, s2, is + 1)
            u1 = 1 << (2 * (k - 1))
            u2 = u1 << 1
            ql = 48 + 32 * (k - 1)
            for l in 0:31
                q = Float64((byte(ql + l) & 0x0f) + ((byte(16 + l) & u1) != 0 ? 16 : 0))
                acc += (d * sc1 * q - dmin * m1) * Float64(x[xoff + y + l + 1])
            end
            for l in 0:31
                q = Float64((byte(ql + l) >> 4) + ((byte(16 + l) & u2) != 0 ? 16 : 0))
                acc += (d * sc2 * q - dmin * m2) * Float64(x[xoff + y + 32 + l + 1])
            end
            y += 64
        end
        return acc
    end

    """
        ref_dot_q4_0(w, base, x, xoff) -> Float64

    Dot product of one Q4_0 block (byte offset `base`, 0-indexed) against
    `x[xoff+1:xoff+32]`, dequantized as ggml's `dequantize_row_q4_0` does.
    """
    function ref_dot_q4_0(w::AbstractVector{UInt8}, base::Integer, x::AbstractVector{Float32}, xoff::Integer)
        d = Float64(reinterpret(Float16, UInt16(w[base + 1]) | (UInt16(w[base + 2]) << 8)))
        acc = 0.0
        for j in 0:15
            q = w[base + 3 + j]
            acc += (Float64(Int(q & 0x0f) - 8) * d) * Float64(x[xoff + j + 1])
            acc += (Float64(Int(q >> 4) - 8) * d) * Float64(x[xoff + j + 16 + 1])
        end
        return acc
    end

    """
        ref_dot_q8_0(w, base, x, xoff) -> Float64

    Dot product of one Q8_0 block (byte offset `base`, 0-indexed) against
    `x[xoff+1:xoff+32]`, dequantized as ggml's `dequantize_row_q8_0` does.
    """
    function ref_dot_q8_0(w::AbstractVector{UInt8}, base::Integer, x::AbstractVector{Float32}, xoff::Integer)
        d = Float64(reinterpret(Float16, UInt16(w[base + 1]) | (UInt16(w[base + 2]) << 8)))
        return sum((Float64(reinterpret(Int8, w[base + 3 + j])) * d) * Float64(x[xoff + j + 1]) for j in 0:31)
    end

    ref_row_q4k(w, e, r, K, M, x) = sum(ref_dot_q4k(w, ((e * M + r) * (K ÷ 256) + sb) * 36, x, sb * 256) for sb in 0:(K ÷ 256 - 1))
    ref_row_q6k(w, e, r, K, M, x) = sum(ref_dot_q6k(w, ((e * M + r) * (K ÷ 256) + sb) * 210, x, sb * 256) for sb in 0:(K ÷ 256 - 1))
    ref_row_q5k(w, e, r, K, M, x) = sum(ref_dot_q5k(w, ((e * M + r) * (K ÷ 256) + sb) * 44, x, sb * 256) for sb in 0:(K ÷ 256 - 1))
    ref_row_f32(w, e, r, K, M, x) = sum(Float64(w[(e * M + r) * K + k + 1]) * Float64(x[k + 1]) for k in 0:(K - 1))
    ref_row_q4_0(w, e, r, K, M, x) = sum(ref_dot_q4_0(w, ((e * M + r) * (K ÷ 32) + b) * 18, x, b * 32) for b in 0:(K ÷ 32 - 1))
    ref_row_q8_0(w, e, r, K, M, x) = sum(ref_dot_q8_0(w, ((e * M + r) * (K ÷ 32) + b) * 34, x, b * 32) for b in 0:(K ÷ 32 - 1))

end
