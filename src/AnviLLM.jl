module AnviLLM

using Adapt: Adapt
using KernelAbstractions
using KernelAbstractions: @kernel, @index, @localmem, @synchronize
using GGUFForge
using TOML
using Libdl, Mmap
using PrecompileTools: @setup_workload, @compile_workload

# The backend of an array as this package's kernels are compiled and launched for it: KernelAbstractions'
# backend with the compiler options its extension sets (`launch_backend`). Every kernel here takes its backend
# from this function.
get_backend(x) = launch_backend(KernelAbstractions.get_backend(x))
launch_backend(backend::KernelAbstractions.Backend) = backend

include("quant/common.jl")
include("contracts.jl")
include("quant/iq_grids.jl")
include("quant/generic.jl")
include("kvcache.jl")
include("rope.jl")
include("split_gguf.jl")
include("gguf_bridge.jl")
include("ops.jl")
include("quant/matmul.jl")
include("model.jl")
include("quant/few.jl")
include("offload.jl")
include("quant/cols.jl")
include("synthetic.jl")
include("blocks.jl")
include("hyperconn.jl")
include("hcstatic.jl")
include("householder_dn.jl")
include("qsa.jl")
include("token_indexer.jl")
include("prefill.jl")
include("qwen4_prefill.jl")
include("latent_moe.jl")
include("nano_blocks.jl")
include("dory_blocks.jl")
include("shift.jl")
include("sampling_params.jl")
include("sampler_chain.jl")
include("sampling.jl")
include("draft.jl")
include("ngram.jl")
include("rejection.jl")
include("speculate.jl")
include("junction.jl")
include("hf.jl")
include("recipes/gemma4.jl")
include("recipes/qwen35.jl")
include("recipes/qwen4exp.jl")
include("recipes/nemochonk.jl")
include("recipes/dory2.jl")
include("loop_draft.jl")
include("expert_store.jl")
include("recipes/muse_glimmer.jl")
include("dflash.jl")
include("recipes/dflash.jl")
include("tokenizer.jl")
include("dry_breakers.jl")
include("precompile.jl")

export read_split_gguf, parse_override_kv
export load_expert_weights, load_fused_weights
export clear_tuning!
export RopeScaling, rope_layer, rope_trained_ctx
export dequant_rows!, rmsnorm!, rope_neox!, attention!, attention_scratch_length, residual_norm!, attn_heads!, greedy!
export Lookup, NgramSimple, NgramMap, NgramMod, NgramCache, lookup_begin!, lookup_draft!, lookup_accept!, lookup_close!, spec_types_from_names, spec_loop_draft
export Speculator, generate!, Rejection, propose!, propose_point!, verify!, sample_probs!, DraftHead, DraftState, load_draft_head, read_draft_vocab, draft_rows!, draft_step!
export DFlashHead, DFlashState, inject!, load_dflash, draft_block!, select_drafts!, sample_drafts!, truncate_injected!
export QWeight, forward!, prefill!, captured, shift_context!, shift_refusal, reset!, Snapshot, snapshot, snapshot!, snapshot_nbytes, restore!, SequenceSave, save_sequence, load_sequence!, sequence_nbytes, SamplingParams, Sampler, sample!, resample!, apply_token_mask!
export with_loops, loop_count, max_loops, loop_kv, loop_state, LoopDraft
export load_hf, load_model, Model, ModelState, Sublayer, OutputHead, NoNorm, AttentionSpec, Attention, GLU, MoE, Parallel, DeltaNetSpec, GatedDeltaNet
export AbstractQuantFormat, Q4KFormat, Q5KFormat, Q6KFormat, Q4_0Format, Q8_0Format, F32Format, BF16Format, quant_format
export F8E4M3Format, F16Format, Q4_1Format, Q5_0Format, Q5_1Format, Q2KFormat, Q3KFormat, IQ4_NLFormat, IQ4_XSFormat, MXFP4Format, TQ1_0Format, TQ2_0Format, FQ4_G256Format
export IQ2_XXSFormat, IQ2_XSFormat, IQ2_SFormat, IQ3_XXSFormat, IQ3_SFormat, IQ1_SFormat, IQ1_MFormat
export block_bytes, block_elems, matvec_cols!, matvec_gather!, matvec_gather_routed!, matvec_gather2!
export n_experts, check_expert_ids
export offload_stats, reset_offload_stats!
export AbstractTokenizer, GGUFTokenizer, tokenize, tokenize!, detokenize, detokenize!, is_eog, release!

@strict_policy :default

# The CPU backend's POCL (pocl_standalone_jll 7.2.3) miscompiles kernels such as `attn_heads_kernel!` writing
# block caches, whose workgroup-uniform branches each hold barriers, under its "loopvec" (default) and "loops"
# work-group methods: a loop runs past its bound and accesses memory far outside the kernel's buffers. Its "cbs"
# method compiles them correctly. POCL reads the variable when it compiles a kernel, so it must be set before the
# first launch; an explicit setting is kept.
function __init__()
    get!(ENV, "POCL_WORK_GROUP_METHOD", "cbs")
    return nothing
end

end # module AnviLLM
