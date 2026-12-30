# AMDGPU extension: overrides AnviLLM's generic cross-lane reduction width with this
# card's real hardware wavefront size, instead of the vendor-agnostic default of 32, and
# its generic shared-memory tree reduction with a register-only wavefront shuffle, which
# pays no `@synchronize` barrier cost, provides lane exchanges (`lane_xor`, by DPP within
# rows of 16 lanes) and `mma_tile` through RDNA4's matrix multiply instruction, the work
# counters and occupancy query of the persistent junction kernel, HIP graphs for recorded
# steps, and a precompile workload that runs every recipe.
module AnviLLMAMDGPUExt

using AnviLLM: AnviLLM
using AMDGPU: AMDGPU, ROCBackend
using PrecompileTools: @setup_workload, @compile_workload

# Read per call rather than memoized: `AMDGPU.device()` is the task's current device, and
# a process can hold devices with different wavefront widths (32 on RDNA, 64 on CDNA), so
# the width must follow whichever device the kernel is dispatched to. `HIP.wavefrontsize`
# is a field of the `HIPDevice` AMDGPU caches at initialization, not a driver query, so the
# whole call costs a few nanoseconds.
AnviLLM.default_reduction_width(::ROCBackend) = Int(AMDGPU.HIP.wavefrontsize(AMDGPU.device()))

# Butterfly (XOR) shuffle reduction of `acc` across the calling lane's `Lphys`-wide
# wavefront segment. Valid because `plane` is the lane's 0-based position *within its own
# segment* and segments never straddle a wavefront boundary (`Lphys` is capped at the
# wavefront width, by `tiling` in `common.jl`) — so XORing the hardware lane id by a power
# of two in `1:Lphys÷2` only ever pairs lanes inside the same segment. After the loop,
# every lane in the segment holds the full segment sum (the classic shuffle all-reduce
# property), not only the `plane == 0` lane — a stronger guarantee than the generic
# `@localmem` path makes, but callers only ever read the `plane == 0` result, so both
# methods satisfy the same contract. `buf`/`li` are unused: no shared memory or barrier is
# needed.
@inline function AnviLLM.tree_reduce!(buf, li, plane, Lphys, acc, ::ROCBackend)
    o = Lphys ÷ 2
    while o >= 1
        acc += AMDGPU.Device.shfl_xor(acc, Int32(o))
        o ÷= 2
    end
    return acc
end

@inline AnviLLM.lane_xor(v::Float32, mask, ::ROCBackend) = AMDGPU.Device.shfl_xor(v, Int32(mask))
@inline AnviLLM.lane_xor(v::Float32, ::Val{M}, b::ROCBackend) where {M} = AnviLLM.lane_xor(v, M, b)

# Masks below 16 stay within a row of 16 lanes, which DPP's row_xmask (dpp_ctrl 0x160 + mask)
# exchanges as an operand of a vector instruction instead of through local memory.
for M in (1, 2, 4, 8)
    ir = """
    declare i32 @llvm.amdgcn.update.dpp.i32(i32, i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg)
    define i32 @entry(i32 %v) #0 {
      %r = call i32 @llvm.amdgcn.update.dpp.i32(i32 0, i32 %v, i32 $(0x0160 + M), i32 15, i32 15, i1 false)
      ret i32 %r
    }
    attributes #0 = { alwaysinline }
    """
    @eval @inline AnviLLM.lane_xor(v::Float32, ::Val{$M}, ::ROCBackend) =
        reinterpret(Float32, Base.llvmcall(($ir, "entry"), Int32, Tuple{Int32}, reinterpret(Int32, v)))
end

# `v_dot4_i32_iu8`: four byte products added to `c`, each operand's bytes signed or not.
for (f, sa) in ((:dot4_us, "false"), (:dot4_ss, "true"))
    ir = """
    declare i32 @llvm.amdgcn.sudot4(i1 immarg, i32, i1 immarg, i32, i32, i1 immarg)
    define i32 @entry(i32 %a, i32 %b, i32 %c) #0 {
      %r = call i32 @llvm.amdgcn.sudot4(i1 $sa, i32 %a, i1 true, i32 %b, i32 %c, i1 false)
      ret i32 %r
    }
    attributes #0 = { alwaysinline }
    """
    @eval @inline AnviLLM.$f(a::UInt32, b::UInt32, c::Int32, ::ROCBackend) =
        Base.llvmcall(($ir, "entry"), Int32, Tuple{UInt32, UInt32, Int32}, a, b, c)
end

# An empty inline assembly with `w` as an in-out operand and the sums `s` as inputs: no
# instruction, but `w` is a result of it, so its uses wait for `s`.
@generated function AnviLLM.order_after(w::UInt32, s::NTuple{N, Float32}, ::ROCBackend) where {N}
    args = join(("float %s$i" for i in 1:N), ", ")
    cons = join(fill("v", N), ",")
    ir = """
    define i32 @entry(i32 %w, $args) #0 {
      %r = call i32 asm "", "=v,0,$cons"(i32 %w, $args)
      ret i32 %r
    }
    attributes #0 = { alwaysinline }
    """
    return :(Base.llvmcall($((ir, "entry")), UInt32, Tuple{UInt32, $(ntuple(_ -> Float32, N)...)}, w, s...))
end

# FP8 keys take their queries from global memory with loads that the compiler may issue as
# scalar loads: the addresses are the same in every lane and the array is not written while
# the kernel reads it, which `!invariant.load` states. The 8 values of a load are 32 bytes
# of scalar registers in place of 8 local-memory reads per lane.
function AnviLLM.uniform_queries(::AnviLLM.F8E4M3Format, qs, q::AMDGPU.Device.ROCDeviceArray, qb, n, ::ROCBackend)
    checkbounds(q, (qb + 1):(qb + n))
    return AnviLLM.UniformQueries(q, qb)
end
@inline function AnviLLM.queries8(u::AnviLLM.UniformQueries{<:AMDGPU.Device.ROCDeviceArray}, i0)
    ir = """
    define <8 x float> @entry(i64 %p) #0 {
      %a = inttoptr i64 %p to ptr addrspace(1)
      %v = load <8 x float>, ptr addrspace(1) %a, align 4, !invariant.load !0
      ret <8 x float> %v
    }
    attributes #0 = { alwaysinline }
    !0 = !{}
    """
    p = reinterpret(Int64, pointer(u.q) + 4 * (u.base + i0))
    v = Base.llvmcall((ir, "entry"), NTuple{8, VecElement{Float32}}, Tuple{Int64}, p)
    return map(x -> x.value, v)
end

const WMMA = AMDGPU.Device.WMMA_RDNA4

# gfx12's transposed 16-byte load: within each group of 8 lanes, lane `j` supplies the
# address of one 8-value row of 16-bit values and receives column `j` of the 8 × 8 block
# the group addressed. So lane `l` of a 32-lane wavefront receives the column it holds of
# `mma_tile`'s second input (column `l % 16`, rows `8 * (l ÷ 16) .+ (0:7)`) when it
# addresses row `8 * (l ÷ 16) + l % 8` of the tile at column `8 * ((l ÷ 8) % 2)`: see
# `tile_load8`.
AnviLLM.has_tile_load(::ROCBackend) = startswith(AMDGPU.HIP.gcn_arch(AMDGPU.device()), "gfx12")

# The device and driver that key the tuned attention grids in the tuning file.
function AnviLLM.tuning_identity(::ROCBackend)
    dev = AMDGPU.device()
    driver = Ref{Cint}()
    AMDGPU.HIP.hipDriverGetVersion(driver)
    return "$(AMDGPU.HIP.gcn_arch(dev)) | $(AMDGPU.HIP.name(dev)) | $(AnviLLM.multiprocessor_count(ROCBackend())) multiprocessors | hip runtime $(AMDGPU.HIP.runtime_version()) | hip driver $(driver[])"
end
AnviLLM.tuning_device(::ROCBackend) = AMDGPU.device_id()
AnviLLM.multiprocessor_count(::ROCBackend) = Int(AMDGPU.HIP.attribute(AMDGPU.device(), AMDGPU.HIP.hipDeviceAttributeMultiprocessorCount))

@inline function AnviLLM.tile_load8(a::AbstractVector{Float16}, i0, ::ROCBackend)
    ir = """
    declare <8 x i16> @llvm.amdgcn.global.load.tr.b128.v8i16(ptr addrspace(1))
    define <8 x i16> @entry(i64 %p) #0 {
      %q = inttoptr i64 %p to ptr addrspace(1)
      %r = call <8 x i16> @llvm.amdgcn.global.load.tr.b128.v8i16(ptr addrspace(1) %q)
      ret <8 x i16> %r
    }
    attributes #0 = { alwaysinline }
    """
    p = reinterpret(Int64, reinterpret(Core.LLVMPtr{Float16, 1}, pointer(a)) + 2 * i0)
    v = Base.llvmcall((ir, "entry"), NTuple{8, VecElement{Int16}}, Tuple{Int64}, p)
    return map(x -> reinterpret(Float16, x.value), v)
end

# gfx12's FP8 conversions (`v_cvt_pk_f32_fp8`, `v_cvt_f32_fp8`) decode OCP E4M3 exactly as
# `AnviLLM.f8_e4m3_decode` does, apart from the payload of a NaN. Other architectures lack
# them (gfx11, gfx90a) or decode another format (gfx942's are FNUZ), so the methods using them
# are defined only when the device is gfx12; elsewhere the software decode runs.
AnviLLM.has_fp8_decode(::ROCBackend) = startswith(AMDGPU.HIP.gcn_arch(AMDGPU.device()), "gfx12")

const F8Source = Union{AMDGPU.Device.ROCDeviceArray, NTuple{<:Any, UInt8}}

function define_fp8_decode!()
    @eval @inline function AnviLLM.f8_e4m3_decode4(::F8Source, w::UInt32)
        ir = """
        declare <2 x float> @llvm.amdgcn.cvt.pk.f32.fp8(i32, i1 immarg)
        define <4 x float> @entry(i32 %w) #0 {
          %a = call <2 x float> @llvm.amdgcn.cvt.pk.f32.fp8(i32 %w, i1 false)
          %b = call <2 x float> @llvm.amdgcn.cvt.pk.f32.fp8(i32 %w, i1 true)
          %r = shufflevector <2 x float> %a, <2 x float> %b, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
          ret <4 x float> %r
        }
        attributes #0 = { alwaysinline }
        """
        v = Base.llvmcall((ir, "entry"), NTuple{4, VecElement{Float32}}, Tuple{UInt32}, w)
        return map(x -> x.value, v)
    end
    # `v_cvt_pk_fp8_f32` rounds like `f8_e4m3_encode` for magnitudes up to 464 and gives NaN
    # beyond, so the values are clamped to ±448 first (ggml saturates there); a NaN is made
    # 0x7F, as ggml stores it.
    @eval @inline function AnviLLM.f8_e4m3_encode4(::F8Source, x1::Float32, x2::Float32, x3::Float32, x4::Float32)
        ir = """
        declare i32 @llvm.amdgcn.cvt.pk.fp8.f32(float, float, i32, i1 immarg)
        define i32 @entry(float %a, float %b, float %c, float %d) #0 {
          %lo = call i32 @llvm.amdgcn.cvt.pk.fp8.f32(float %a, float %b, i32 0, i1 false)
          %r = call i32 @llvm.amdgcn.cvt.pk.fp8.f32(float %c, float %d, i32 %lo, i1 true)
          ret i32 %r
        }
        attributes #0 = { alwaysinline }
        """
        clamped = map(x -> clamp(x, -448.0f0, 448.0f0), (x1, x2, x3, x4))
        w = Base.llvmcall((ir, "entry"), UInt32, Tuple{Float32, Float32, Float32, Float32}, clamped...)
        nan = ntuple(k -> (UInt32(isnan((x1, x2, x3, x4)[k])) * 0xff) << (8 * (k - 1)), Val(4))
        mask = nan[1] | nan[2] | nan[3] | nan[4]
        return w & ~mask | mask & 0x7f7f7f7f
    end
    @eval @inline function AnviLLM.f8_e4m3_decode(::F8Source, b::UInt8)
        ir = """
        declare float @llvm.amdgcn.cvt.f32.fp8(i32, i32 immarg)
        define float @entry(i32 %b) #0 {
          %r = call float @llvm.amdgcn.cvt.f32.fp8(i32 %b, i32 0)
          ret float %r
        }
        attributes #0 = { alwaysinline }
        """
        return Base.llvmcall((ir, "entry"), Float32, Tuple{UInt32}, UInt32(b))
    end
    return nothing
end

function __init__()
    # A package that depends on this extension loads it while it precompiles, when methods
    # cannot be added to it.
    iszero(ccall(:jl_generating_output, Cint, ())) || return nothing
    AMDGPU.functional() && AnviLLM.has_fp8_decode(ROCBackend()) && define_fp8_decode!()
    return nothing
end

# RDNA4 (gfx12) has the 16×16×16 Float16 → Float32 tile multiply with `mma_tile`'s lane layout.
AnviLLM.has_mma_tile(::ROCBackend) = startswith(AMDGPU.HIP.gcn_arch(AMDGPU.device()), "gfx12")

@inline function AnviLLM.mma_tile(a::NTuple{8, Float16}, b::NTuple{8, Float16}, c::NTuple{8, Float32}, ::ROCBackend)
    d = WMMA.mma(WMMA.FragmentA{Float16}(map(VecElement, a)), WMMA.FragmentB{Float16}(map(VecElement, b)), WMMA.FragmentC_F32(map(VecElement, c)))
    return map(v -> v.value, d.data)
end

# gfx12's `v_wmma_i32_16x16x16_iu8`, A signed and B unsigned, in `mma_tile`'s lane layout.
AnviLLM.has_mma_tile_i8(::ROCBackend) = startswith(AMDGPU.HIP.gcn_arch(AMDGPU.device()), "gfx12")

const WMMA_IU8_IR = """
declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 immarg, <2 x i32>, i1 immarg, <2 x i32>, <8 x i32>, i1 immarg)
define <8 x i32> @entry(<2 x i32> %a, <2 x i32> %b, <8 x i32> %c) #0 {
  %d = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 true, <2 x i32> %a, i1 false, <2 x i32> %b, <8 x i32> %c, i1 false)
  ret <8 x i32> %d
}
attributes #0 = { alwaysinline }
"""

@inline function AnviLLM.mma_tile_i8(a::NTuple{2, UInt32}, b::NTuple{2, UInt32}, c::NTuple{8, Int32}, ::ROCBackend)
    d = Base.llvmcall(
        (WMMA_IU8_IR, "entry"), NTuple{8, VecElement{Int32}}, Tuple{NTuple{2, VecElement{UInt32}}, NTuple{2, VecElement{UInt32}}, NTuple{8, VecElement{Int32}}},
        map(VecElement, a), map(VecElement, b), map(VecElement, c),
    )
    return map(v -> v.value, d)
end

# The mma attention kernel reads a key as 32 bytes from each of 16 rows `nkv * hd * sizeof(T)`
# apart. With 512-byte head slices (hd = 256 in Float16) it takes up to 1.5 times as long when
# an array starts at a multiple of 512 bytes, and not when it starts 256 bytes past one;
# the pool places allocations at either. Shapes with other head slices are not affected.
AnviLLM.cache_alloc_len(::ROCBackend, ::Type{T}, len) where {T} = len + 512 ÷ sizeof(T)
function AnviLLM.cache_array(::ROCBackend, to_device, ::Type{T}, len) where {T}
    whole = to_device(zeros(T, len + 512 ÷ sizeof(T)))
    skip = mod(256 - UInt(pointer(whole)), 512) ÷ sizeof(T)
    a = view(whole, (skip + 1):(skip + len))
    AMDGPU.unsafe_free!(whole)  # the view keeps the allocation until it is freed
    return a
end

# --- Recorded steps: HIP graphs ------------------------------------------------------------

const HIP = AMDGPU.HIP

AnviLLM.has_graphs(::ROCBackend) = true
AnviLLM.graph_handle(::ROCBackend) = HIP.HIPGraphExec

# Records on the task's stream, where the launches go. An executable graph is updated in
# place when HIP accepts the new graph (the same nodes with new grids or arguments), else
# instantiated anew: HIP rejects an update when the nodes differ, as when attention goes
# from one chunk to several and launches other kernels.
function AnviLLM.record_launches(f, ::ROCBackend, old)
    graph = HIP.capture(f)
    !isnothing(old) && updated!(old, graph) && return old
    return HIP.instantiate(graph)
end

function updated!(exec, graph)
    node = Ref{HIP.hipGraphNode_t}()
    result = Ref{HIP.hipGraphExecUpdateResult}()
    st = HIP.unchecked_hipGraphExecUpdate(exec, graph, node, result)
    return st == HIP.hipSuccess && result[] == HIP.hipGraphExecUpdateSuccess
end

AnviLLM.replay!(exec::HIP.HIPGraphExec, ::ROCBackend) = (HIP.launch(exec); nothing)

# --- Expert offload (src/offload.jl) ---------------------------------------------------------

function AnviLLM.host_alloc(::ROCBackend, ::Type{T}, n::Integer, coherent::Bool = false) where {T}
    p = Ref{Ptr{Cvoid}}()
    HIP.hipHostMalloc(p, n * sizeof(T), coherent ? HIP.hipHostMallocCoherent : HIP.hipHostMallocDefault)
    return unsafe_wrap(Array, Ptr{T}(p[]), n)
end

function AnviLLM.copy_to_device_async!(dst::AbstractArray, offset::Integer, src::Ptr, nbytes::Integer)
    HIP.hipMemcpyAsync(Ptr{Cvoid}(pointer(dst)) + offset, Ptr{Cvoid}(src), nbytes, HIP.hipMemcpyHostToDevice, AMDGPU.stream())
    return nothing
end

function AnviLLM.copy_to_host_async!(dst::AbstractVector, src::AbstractArray, nbytes::Integer)
    HIP.hipMemcpyAsync(Ptr{Cvoid}(pointer(dst)), Ptr{Cvoid}(pointer(src)), nbytes, HIP.hipMemcpyDeviceToHost, AMDGPU.stream())
    return nothing
end

AnviLLM.stream_sync!(::ROCBackend) = (HIP.hipStreamSynchronize(AMDGPU.stream()); nothing)
function AnviLLM.stream_done(::ROCBackend)
    st = HIP.unchecked_hipStreamQuery(AMDGPU.stream())
    st == HIP.hipSuccess && return true
    st == HIP.hipErrorNotReady && return false
    throw(HIP.HIPError(st))
end

AnviLLM.event_create(::ROCBackend) = (r = Ref{HIP.hipEvent_t}(); HIP.hipEventCreateWithFlags(r, HIP.hipEventDisableTiming); r[])
AnviLLM.event_record!(::ROCBackend, ev) = (HIP.hipEventRecord(ev, AMDGPU.stream()); nothing)
function AnviLLM.event_done(::ROCBackend, ev)
    st = HIP.unchecked_hipEventQuery(ev)
    st == HIP.hipSuccess && return true
    st == HIP.hipErrorNotReady && return false
    throw(HIP.HIPError(st))
end
AnviLLM.event_destroy!(::ROCBackend, ev) = (HIP.hipEventDestroy(ev); nothing)

AnviLLM.host_free(::ROCBackend, v::Vector) = (HIP.hipHostFree(pointer(v)); nothing)

AnviLLM.host_register!(::ROCBackend, ptr::Ptr, nbytes::Integer) = (HIP.hipHostRegister(Ptr{Cvoid}(ptr), nbytes, HIP.hipHostRegisterDefault); nothing)
AnviLLM.host_unregister!(::ROCBackend, ptr::Ptr) = (HIP.hipHostUnregister(Ptr{Cvoid}(ptr)); nothing)

# Launches between `capture_begin!` and `capture_end!` are recorded in relaxed mode, so that
# copies other threads make meanwhile are allowed. The garbage collector stays off while a
# recording is open.
function AnviLLM.capture_begin!(::ROCBackend)
    GC.enable(false)
    HIP.hipStreamBeginCapture(AMDGPU.stream(), HIP.hipStreamCaptureModeRelaxed)
    return nothing
end

function AnviLLM.capture_end!(::ROCBackend, old)
    ref = Ref{HIP.hipGraph_t}()
    st = HIP.unchecked_hipStreamEndCapture(AMDGPU.stream(), ref)
    GC.enable(true)
    st == HIP.hipSuccess || throw(HIP.HIPError(st))
    graph = HIP.HIPGraph()
    HIP.hipGraphDestroy(graph.handle)
    graph.handle = ref[]
    !isnothing(old) && updated!(old, graph) && return old
    return HIP.instantiate(graph)
end

function AnviLLM.capture_abort!(::ROCBackend)
    ref = Ref{HIP.hipGraph_t}()
    HIP.unchecked_hipStreamEndCapture(AMDGPU.stream(), ref)
    GC.enable(true)
    return nothing
end

# ROCclr, the runtime under HIP on Linux, maps the streams of each priority onto at most GPU_MAX_HW_QUEUES hardware
# queues (4 by default) and shares the least-loaded one beyond that, but gives each stream made with a CU mask a queue
# outside that pool (`Device::acquireQueue` in rocclr/device/rocm/rocdevice.cpp); HIP itself promises neither. The
# upload task's stream is one (every CU in the mask), so no recorded step that waits for its uploads is queued ahead
# of them.
const UPLOAD_CU_MASK = fill(typemax(UInt32), 8)
function destroy_stream!(s::HIP.HIPStream)
    _, mine = @atomicreplace s.valid true => false
    mine && AMDGPU.context!(() -> HIP.hipStreamDestroy(s.stream), s.ctx)
    return nothing
end
function AnviLLM.upload_stream!(::ROCBackend)
    ref = Ref{HIP.hipStream_t}()
    HIP.hipExtStreamCreateWithCUMask(ref, UInt32(length(UPLOAD_CU_MASK)), UPLOAD_CU_MASK)
    dev = AMDGPU.device()
    s = HIP.HIPStream(ref[], :normal, dev, HIP.HIPContext(dev), true, 0)
    # A task that fails keeps its stream until the task is collected.
    finalizer(destroy_stream!, s)
    AMDGPU.stream!(s)
    return s
end
AnviLLM.release_upload_stream!(::ROCBackend, s::HIP.HIPStream) = destroy_stream!(s)

# A new task starts on the default device; this one takes the caller's.
function AnviLLM.spawn_on_device(f, ::ROCBackend)
    dev = AMDGPU.device()
    return Threads.@spawn (AMDGPU.device!(dev); f())
end

# With ROCm 7.2.3's virtual-memory heap for pools (unless DEBUG_HIP_MEM_POOL_VMHEAP=0), freed
# memory the heap keeps for reuse counts as used here and `reclaim` does not release it, so
# this undercounts what can be allocated.
AnviLLM.free_device_memory(::ROCBackend) = AMDGPU.free()
AnviLLM.reclaim_device_memory!(::ROCBackend) = (AMDGPU.reclaim(); nothing)

# Device-wide synchronization, then a 4 KiB pinned host allocation and free: with both, the
# small uploads that follow a large `hipFreeAsync` keep their data (bench/remeasure/
# rocm_free_repro.cpp; without them they read back as zeros, ROCm 7.1–7.14 on gfx1201). Why
# this prevents it is not known (DESIGN.md, "Freed memory and zeroed uploads").

function AnviLLM.settle_frees!(::ROCBackend)
    HIP.device_synchronize()
    p = Ref{Ptr{Cvoid}}()
    HIP.hipHostMalloc(p, 4096, 0)
    HIP.hipHostFree(p[])
    return nothing
end

# System-scope atomics on the mailbox, host memory the device reads and writes in place
# (src/offload.jl).
@inline mail_word(mail, i) = pointer(mail) + 4 * (i - 1)
AnviLLM.store_release_system!(mail, i, v::Int32, ::ROCBackend) = UA.store!(mail_word(mail, i), v, UA.release, UA.system)
AnviLLM.load_acquire_system(mail, i, ::ROCBackend) = UA.load(mail_word(mail, i), UA.acquire, UA.system)
AnviLLM.fence_release_system!(::ROCBackend) = UA.fence(UA.release, UA.system)
AnviLLM.fence_acquire_system!(::ROCBackend) = UA.fence(UA.acquire, UA.system)
AnviLLM.device_sync!(::ROCBackend) = (HIP.device_synchronize(); nothing)
AnviLLM.fence_seq_cst_system!(::ROCBackend) = UA.fence(UA.seq_cst, UA.system)
# The constant 100 MHz counter (`s_memrealtime` does not exist on gfx12).
AnviLLM.clock_us(::ROCBackend) = ccall("llvm.readsteadycounter", llvmcall, UInt64, ()) ÷ 100
AnviLLM.pause!(::ROCBackend) = AMDGPU.Device.device_sleep(Int32(1))
AnviLLM.device_alias(::ROCBackend, host::Vector) = unsafe_wrap(AMDGPU.ROCArray, pointer(host), (length(host),))

# --- Work counters for the persistent junction kernel (src/junction.jl) -------------------

const UA = AMDGPU.UnsafeAtomics

AnviLLM.has_grid_sync(::ROCBackend) = true

const KA = AnviLLM.KernelAbstractions
const KI = KA.KernelInterface

# `@index` computes in `Int` rather than KernelAbstractions' default `Int32` on this
# backend. With `Int32` indices LLVM no longer proves the local-memory stores of
# `mm_kernel!` in bounds: for Q6_K at K = 5376, M = 8192, 512 columns it keeps 15 more bounds
# checks, takes 244 VGPRs instead of 177 (occupancy 5 instead of 8) and runs 815 µs
# instead of 570 µs, and gemma-4-31B's prompt speed drops by 14%. Token steps take the same
# time either way.
KA.narrow_index_type(::ROCBackend) = Int

# The occupancy HIP reports for the kernel exactly as `ROCBackend` compiles it for these
# argument types (the same context, argument conversion and compiler options as
# `KA.launch_kernel`, so the compilation is shared). The range queried is one workgroup,
# in the dimensions of the kernel's static workgroup size; it selects the same launch
# configuration (an `NDLaunch`) as the kernels' real ranges.
function AnviLLM.resident_groups(kern::KA.Kernel{ROCBackend}, args::Tuple, groupsize::Integer)
    ws = KA.workgroupsize(kern)
    dims = ws <: KA.NDIteration.StaticSize ? length(KA.NDIteration.get(ws)) : 1
    ndrange, wgs, iterspace, _ = KA.launch_config(kern, ntuple(i -> isone(i) ? Int(groupsize) : 1, dims), nothing)
    launch = KA.select_launch(kern, wgs, iterspace)
    ctx = KA.mkcontext(kern, ndrange, iterspace, launch; subgroups = KA.kernel_subgroups(kern))
    _, tt = KA.prepare_arguments(ROCBackend(), kern.f, ctx, args)
    hk = KI.kernel_function(ROCBackend(), kern.f, tt; KA.compiler_options(kern)...)
    n = Ref{Cint}()
    AMDGPU.HIP.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(n, hk.kern.kernel.fun, groupsize, 0)
    mps = AMDGPU.HIP.attribute(AMDGPU.device(), AMDGPU.HIP.hipDeviceAttributeMultiprocessorCount)
    return Int(n[]), Int(mps)
end

# Polls of a completion counter before a wait gives up (each after a short sleep, on the
# order of a second in all). The work it waits for was claimed by running waves, so it only
# gives up if that work never ends. The sleeps keep the waiting waves' polls from crowding
# the counters the working waves update.
const WAIT_SPINS = 1 << 22

# Each counter has a cache line of its own (`AnviLLM.COUNTER_STRIDE` words), so that waves
# polling one do not contend with waves updating another.
@inline counter(ctr, i) = pointer(ctr) + 4 * AnviLLM.COUNTER_STRIDE * (i - 1)

# Lane 0 reads counter `i` and, if it is below `n`, takes the next index from it;
# `claim_index` gives the answer to every lane of the wave. Nothing waits for the counter's
# answer until `claim_index` reads it.
@inline function AnviLLM.take_item!(ctr, i, n, lane, ::ROCBackend)
    v = UInt32(n)
    if iszero(lane)
        p = counter(ctr, i)
        if UA.load(p, UA.monotonic, UA.device) < UInt32(n)
            v = UA.modify!(p, +, UInt32(1), UA.monotonic, UA.device)[1]
        end
    end
    return v
end
@inline AnviLLM.claim_index(t::UInt32, ::ROCBackend) = Int(reinterpret(UInt32, AMDGPU.Device.readfirstlane(reinterpret(Cint, t))))

# Publishes the wave's writes (device-scope release, executed by every lane) and counts one
# completed item on counter `i`.
@inline function AnviLLM.complete_item!(ctr, i, lane, ::ROCBackend)
    UA.fence(UA.release, UA.device)
    iszero(lane) && UA.modify!(counter(ctr, i), +, UInt32(1), UA.monotonic, UA.device)
    return nothing
end

# Lane 0 polls counter `i` until it reaches `target`; the device-scope acquire then makes
# the counted items' writes visible to the whole wave. False (and `err` set) if it gave up.
@inline function AnviLLM.await_count!(ctr, i, target, err, lane, ::ROCBackend)
    ok = Cint(1)
    if iszero(lane)
        spins = 0
        while UA.load(counter(ctr, i), UA.monotonic, UA.device) < UInt32(target)
            AMDGPU.Device.device_sleep(Int32(1))
            spins += 1
            if spins > WAIT_SPINS
                ok = Cint(0)
                UA.store!(pointer(err), UInt32(1), UA.monotonic, UA.device)
                break
            end
        end
    end
    UA.fence(UA.acquire, UA.device)
    return isone(AMDGPU.Device.readfirstlane(ok))
end

# Whether counter `i` has reached `n`, read once by lane 0, the same for every lane.
@inline function AnviLLM.count_reached(ctr, i, n, lane, ::ROCBackend)
    v = Cint(0)
    iszero(lane) && UA.load(counter(ctr, i), UA.monotonic, UA.device) >= UInt32(n) && (v = Cint(1))
    return isone(AMDGPU.Device.readfirstlane(v))
end

@inline function AnviLLM.clear_counters!(ctr, first, n, lane, ::ROCBackend)
    lane < n && UA.store!(counter(ctr, first + lane), UInt32(0), UA.monotonic, UA.device)
    return nothing
end


# --- Precompile workload -------------------------------------------------------------------

# Loads each recipe's synthetic files (src/synthetic.jl) and runs 66 token steps on them,
# when this system has a usable AMD GPU: what compiles here is what does not depend on a
# model's sizes (they are the synthetic ones), and is then cached with the extension.
# Positions 0–65 include the step that records each graph and, at 64, attention's second
# chunk. A short prompt and a sampled token then compile the server's prompt and sampling
# calls. A dory2 model also runs them through the state views of 1 and 2 loops: the model of
# one loop and the views below the file's loop count differ in type from the base.
@setup_workload begin
    files = [f for arch in AnviLLM.recipe_archs() for f in AnviLLM.synthetic_ggufs(Val(arch))]
    prompt = Int32.(1:9)
    @compile_workload begin
        if AMDGPU.functional()
            for f in files
                m = AnviLLM.load_model(f, AMDGPU.ROCArray)
                st = AnviLLM.ModelState(m, AMDGPU.ROCArray; nctx = 128)
                for p in 0:65
                    AnviLLM.forward!(st, m, Int32(1), p)
                    AnviLLM.greedy!(st)
                end
                AMDGPU.synchronize()
                AnviLLM.release!(st)
                # A state with prompt chunks, as the server's.
                st = AnviLLM.ModelState(m, AMDGPU.ROCArray; nctx = 128, chunk = 64)
                runs = Any[(m, st)]
                if f.metadata["general.architecture"] == "dory2"
                    for k in 1:min(2, AnviLLM.loop_count(m) - 1)
                        mk = AnviLLM.with_loops(m, k)
                        push!(runs, (mk, AnviLLM.loop_state(st, m, mk)))
                    end
                end
                for (mk, sk) in runs
                    AnviLLM.reset!(sk)
                    AnviLLM.prefill!(sk, mk, prompt)
                    sampler = AnviLLM.Sampler(AnviLLM.SamplingParams(), sk.logits; seed = 1)
                    AnviLLM.sample!(sk, sampler, view(prompt, 1:lastindex(prompt)))
                    AnviLLM.forward!(sk, mk, only(Array(sk.row)), length(prompt))
                end
                AMDGPU.synchronize()
                # Freed here rather than left to the process's exit: device memory still held at exit can abort the
                # ROCm runtime. Views go before the state they view, the states before the model. Each `release!`
                # ends with `settle_frees!`, so the next file's uploads do not land in memory freed here.
                foreach(((_, sk),) -> AnviLLM.release!(sk), Iterators.reverse(runs))
                AnviLLM.release!(m)
            end
        end
    end
end

end # module AnviLLMAMDGPUExt
