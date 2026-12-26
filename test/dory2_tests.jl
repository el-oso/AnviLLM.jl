@testitem "dory2_params reads the synthetic file and the real file's key set" begin
    using AnviLLM, GGUFForge

    p = AnviLLM.dory2_params(read_gguf(AnviLLM.dory2_synthetic()).metadata)
    @test p.pattern == "M*M-*-M" && p.loops_default == 4 && p.kv_mode === :per_loop
    @test p.hdn.kheads == 2 && p.hdn.heads == 4 && p.hdn.dk == 64 && p.hdn.dv == 32 && p.hdn.r == 3 && p.hdn.norm_group == 64
    @test (p.n, p.nvocab, p.ninput, p.nrec, p.nout, p.max_loops, p.ncond, p.adapter_rank) == (256, 512, 2, 3, 2, 4, 32, 32)
    @test p.input_mixing && (p.nh, p.nkv, p.hd, p.ff) == (4, 2, 64, 512)
    @test p.physical == AnviLLM.dory2_virtual(p, 4)
    @test AnviLLM.dory2_virtual(p, 2) == [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]
    @test AnviLLM.dory2_virtual(p, 1) == 0:6
    @test [AnviLLM.dory2_cache_slot(p, 2, il, :last_loop) for il in 0:9] == [0, 1, 2, 3, 4, 5, 6, 4, 8, 9]
    @test [AnviLLM.dory2_cache_slot(p, 2, il, :per_loop) for il in 0:9] == 0:9
    @test [AnviLLM.dory2_cache_slot(p, 1, il, :last_loop) for il in 0:6] == 0:6
    # k = 3: the recurrent attention (physical 4, virtual 4, 7 and 10) shares slot 4 under last_loop.
    @test [AnviLLM.dory2_cache_slot(p, 3, il, :last_loop) for il in 0:12] == [0, 1, 2, 3, 4, 5, 6, 4, 8, 9, 4, 11, 12]
    @test [AnviLLM.dory2_cache_slot(p, 3, il, :per_loop) for il in 0:12] == 0:12
    @test_throws "expected :per_loop or :last_loop" AnviLLM.dory2_cache_slot(p, 2, 0, :lastloop)

    # The dory2.* keys of NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf, read from its header; the contract adds the optional vocab_size.
    real = [
        "block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
        "attention.layer_norm_rms_epsilon", "attention.key_length", "attention.value_length", "input_layer_count", "recurrent_layer_count",
        "output_layer_count", "num_loops", "layer_pattern", "recurrent_kv_cache_mode", "loop_conditioning.hidden_size",
        "loop_conditioning.max_loops", "loop_adapter_rank", "loop_input_mixing", "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size",
        "ssm.time_step_rank", "ssm.group_count", "ssm.householder_count",
    ]
    @test sort(AnviLLM.DORY2_KEYS) == sort(["dory2." * k for k in real] ∪ ["dory2.vocab_size"])
    f = AnviLLM.dory2_synthetic_gguf()
    @test sort(filter(startswith("dory2."), collect(keys(f.metadata)))) == sort(AnviLLM.DORY2_KEYS)
    # llama.cpp defaults head_count_kv to head_count and key_length, value_length to embedding_length / head_count.
    md = copy(f.metadata)
    foreach(k -> delete!(md, "dory2.attention." * k), ("head_count_kv", "key_length", "value_length"))
    q = AnviLLM.dory2_params(md)
    @test (q.nkv, q.hd) == (4, 64)
    # Without vocab_size the vocabulary is the tokenizer's.
    md = copy(f.metadata)
    delete!(md, "dory2.vocab_size")
    md["tokenizer.ggml.tokens"] = fill("a", 77)
    @test AnviLLM.dory2_params(md).nvocab == 77
end

@testitem "a dory2 file with an unknown, missing or invalid key is refused naming it and DORY2_REVISION" begin
    using AnviLLM, GGUFForge

    base = AnviLLM.dory2_synthetic_gguf().metadata
    # `edit` changes a copy of the metadata: a pair sets a key, a key alone removes it.
    function refused(msg, edits...)
        md = copy(base)
        for e in edits
            e isa Pair ? (md[e.first] = e.second) : delete!(md, e)
        end
        err = try
            AnviLLM.dory2_params(md)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError || return nothing
        @test occursin(msg, err.msg)
        @test occursin(AnviLLM.DORY2_REVISION, err.msg)
        return nothing
    end
    @test AnviLLM.dory2_params(base) isa AnviLLM.Dory2Params
    refused("dory2.loop_foo", "dory2.loop_foo" => UInt32(1))
    refused("dory2.layer_pattern", "dory2.layer_pattern")
    refused("dory2.loop_adapter_rank", "dory2.loop_adapter_rank")
    refused("per_loop or last_loop", "dory2.recurrent_kv_cache_mode" => "every_loop")
    refused("layer_pattern", "dory2.layer_pattern" => "M*M-*-X")
    refused("has 6 characters; the layer counts give 7", "dory2.layer_pattern" => "M*M-*-")
    refused("= 7, dory2.block_count = 8", "dory2.block_count" => UInt32(8))
    refused("ssm.group_count", "dory2.ssm.time_step_rank" => UInt32(5))
    refused("must be even", "dory2.loop_conditioning.hidden_size" => UInt32(15))
    refused("exceeds dory2.embedding_length", "dory2.loop_conditioning.hidden_size" => UInt32(512))
    refused("exceeds dory2.embedding_length", "dory2.loop_adapter_rank" => UInt32(257))
    refused("dory2.num_loops must not be zero", "dory2.num_loops" => UInt32(0))
    refused("virtual layers", "dory2.num_loops" => UInt32(200))
    refused("is not a multiple of head_count_kv", "dory2.attention.head_count_kv" => UInt32(3))
    refused("must be equal", "dory2.attention.value_length" => UInt32(32))
    refused("householder_count", "dory2.ssm.householder_count" => UInt32(17))
    refused("not a boolean", "dory2.loop_input_mixing" => "true")
    refused("is not a string", "dory2.layer_pattern" => UInt32(1))
    refused("one value for all layers", "dory2.attention.head_count" => UInt32[4, 4])
    refused("not \"dory2\"", "general.architecture" => "qwen35")
    refused("overflow", "dory2.ssm.inner_size" => UInt32(0x7fff_fff0), "dory2.ssm.time_step_rank" => UInt32(4))
    # Products of 32-bit values that wrap in 64-bit signed arithmetic still overflow 32 bits.
    refused(
        "ssm.householder_count = 1, ssm.inner_size = 3221225472, ssm.group_count = 1073741824, ssm.state_size = 4294967295",
        "dory2.ssm.group_count" => UInt32(2^30), "dory2.ssm.time_step_rank" => UInt32(3 * 2^30), "dory2.ssm.inner_size" => UInt32(3 * 2^30),
        "dory2.ssm.state_size" => UInt32(2^32 - 1), "dory2.ssm.householder_count" => UInt32(1), "dory2.ssm.conv_kernel" => UInt32(2),
    )
    @test_throws "dory2.loop_foo" AnviLLM.dory2_params(merge(base, Dict("dory2.loop_foo" => UInt32(1))))
    @test_throws "per_loop or last_loop" AnviLLM.dory2_params(merge(base, Dict("dory2.recurrent_kv_cache_mode" => "every_loop")))
    @test_throws "has 6 characters" AnviLLM.dory2_synthetic_gguf(pattern = "M*M-*-")
    @test_throws "does not hold rows" AnviLLM.dory2_synthetic_gguf(ncond = 16)
end

@testitem "the synthetic dory2 file has the tensors and shapes of the pinned layout" begin
    using AnviLLM, GGUFForge

    f = AnviLLM.dory2_synthetic_gguf()
    # The dimensions in GGUF order (the first fastest); `tensor_meta` reports them reversed.
    meta(name) = (dims = f.tensor_infos[f.index[name]].dims, dtype = GGUFForge.tensor_meta(f, name).dtype)
    names = Set(info.name for info in f.tensor_infos)
    # Block 0 is an input delta net layer, block 2 a recurrent one; block 4 recurrent attention, block 3 a recurrent MLP.
    for t in ("loop_cond_up", "loop_cond_down", "loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix", "state_update")
        @test "$t.weight" in names && "$t.bias" in names
    end
    @test meta("loop_cond_up.weight").dims == [64, 32] && meta("loop_cond_down.weight").dims == [32, 32]
    @test meta("loop_entry_gamma.weight").dims == [32, 256] && meta("loop_entry_gamma.bias").dims == [256]
    @test "loop_entry_norm.weight" in names && "state_alpha.weight" in names && "output_norm.weight" in names
    @test !any(startswith("blk.0.loop"), names) && !any(startswith("blk.1.loop"), names)
    for L in 2:6, t in ("loop_gamma", "loop_beta", "loop_gate")
        @test meta("blk.$L.$t.weight").dims == [32, 256] && meta("blk.$L.$t.bias").dims == [256]
    end
    @test meta("blk.4.loop_adapter_gate.weight").dims == [32, 32] && meta("blk.4.loop_adapter_gate.bias").dims == [32]
    @test meta("blk.4.loop_adapter_down.weight").dims == [256, 32] && meta("blk.4.loop_adapter_up.weight").dims == [32, 256]
    @test meta("blk.2.ssm_conv1d.weight").dims == [4, 896] && meta("blk.2.ssm_conv1d.weight").dtype === :Float32
    @test "blk.2.ssm_a" in names && !("blk.2.ssm_a.weight" in names) && meta("blk.2.ssm_a").dims == [4]
    @test meta("blk.2.attn_q.weight").dims == [256, 128] && meta("blk.2.attn_k.weight").dims == [256, 384]
    @test meta("blk.2.attn_v.weight").dims == [256, 384] && meta("blk.2.attn_gate.weight").dims == [256, 128]
    @test meta("blk.2.ssm_alpha.weight").dims == [256, 4] && meta("blk.2.ssm_beta.weight").dims == [256, 12]
    @test meta("blk.2.ssm_out.weight").dims == [128, 256] && meta("blk.2.ssm_norm.weight").dims == [128] && meta("blk.2.ssm_dt.bias").dims == [4]
    @test meta("blk.1.attn_q.weight").dims == [256, 256] && meta("blk.1.attn_k.weight").dims == [256, 128] && meta("blk.1.attn_output.weight").dims == [256, 256]
    @test meta("blk.3.ffn_up.weight").dims == [256, 512] && meta("blk.3.ffn_down.weight").dims == [512, 256]
    @test meta("token_embd.weight").dims == [256, 512] && meta("output.weight").dims == [256, 512]
    # Every weight's rows hold whole blocks of its format, and the conditioning weights are in `cond_format`.
    for info in f.tensor_infos
        m = meta(info.name)
        fmt = AnviLLM.quant_format(m.dtype)
        fmt isa AnviLLM.F32Format || @test iszero(first(m.dims) % AnviLLM.block_elems(fmt))
        occursin(r"loop_(cond|entry_[gb]|exit|input|gamma|beta|gate|adapter_gate)", info.name) && endswith(info.name, ".weight") && @test m.dtype === :Q8_0
    end
    g = AnviLLM.dory2_synthetic_gguf(cond_format = :Q4_0)
    @test GGUFForge.tensor_meta(g, "loop_cond_up.weight").dtype === :Q4_0
    @test GGUFForge.tensor_meta(g, "blk.3.loop_gamma.weight").dtype === :Q4_0
    h = AnviLLM.dory2_synthetic_gguf(cond_format = :Q4_K, ncond = 256)
    @test GGUFForge.tensor_meta(h, "loop_cond_down.weight").dtype === :Q4_K
    @test AnviLLM.dory2_params(h.metadata).ncond == 256
end

@testitem "the synthetic dory2 seed fixes random weights, and ssm_a is negative" begin
    using AnviLLM, GGUFForge

    bytes(f, name) = collect(GGUFForge.raw_tensor_bytes(f, name))
    zeros_f = AnviLLM.dory2_synthetic_gguf()
    a = AnviLLM.dory2_synthetic_gguf(seed = 3)
    b = AnviLLM.dory2_synthetic_gguf(seed = 3)
    c = AnviLLM.dory2_synthetic_gguf(seed = 4)
    for name in ("blk.2.attn_q.weight", "blk.2.ssm_a", "loop_cond_up.weight", "blk.4.attn_output.weight")
        @test bytes(a, name) == bytes(b, name)
        @test bytes(a, name) != bytes(c, name)
        @test bytes(a, name) != bytes(zeros_f, name)
    end
    for L in (0, 2, 6)
        decay = reinterpret(Float32, bytes(a, "blk.$L.ssm_a"))
        @test all(<(0), decay)
    end
    # A written file reads back with the same parameters and the same weights.
    path = AnviLLM.dory2_synthetic(seed = 3)
    r = read_gguf(path)
    same(x, y) = all(f -> getfield(x, f) == getfield(y, f), fieldnames(AnviLLM.Dory2Params))
    @test same(AnviLLM.dory2_params(r.metadata), AnviLLM.dory2_params(a.metadata))
    @test bytes(r, "blk.2.attn_q.weight") == bytes(a, "blk.2.attn_q.weight")
    small = AnviLLM.dory2_synthetic_gguf(ninput = 1, nrec = 2, nout = 1, pattern = "M*-M", loops = 3, kv_mode = "last_loop")
    @test AnviLLM.dory2_params(small.metadata).physical == [0, 1, 2, 1, 2, 1, 2, 3]
end

@testitem "HouseholderDeltaNet refuses grouped key heads and grouped norms until the layer supports them" begin
    using AnviLLM

    fmt = AnviLLM.quant_format(:Float32)
    w = AnviLLM.QWeight(zeros(Float32, 256), fmt, 16, 16)
    v = zeros(Float32, 4)
    layer(spec) = AnviLLM.HouseholderDeltaNet(spec, w, w, w, w, w, w, v, v, v, v, w)
    @test_throws "kheads = heads and norm_group = dv only" layer(AnviLLM.HDNSpec(; heads = 4, kheads = 2, dk = 64, dv = 32, eps_norm = 1.0f-5))
    @test_throws "kheads = heads and norm_group = dv only" layer(AnviLLM.HDNSpec(; heads = 4, dk = 64, dv = 32, eps_norm = 1.0f-5, norm_group = 64))
end
