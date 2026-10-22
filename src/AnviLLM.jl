module AnviLLM

using KernelAbstractions
using KernelAbstractions: @kernel, @index, @localmem, @synchronize
using GGUFForge
using TOML
using Libdl, Mmap
using PrecompileTools: @setup_workload, @compile_workload

include("quant/common.jl")
include("contracts.jl")
include("quant/generic.jl")
include("gguf_bridge.jl")
include("ops.jl")
include("quant/matmul.jl")
include("model.jl")
include("quant/cols.jl")
include("synthetic.jl")
include("blocks.jl")
include("prefill.jl")
include("sampling.jl")
include("draft.jl")
include("rejection.jl")
include("speculate.jl")
include("junction.jl")
include("hf.jl")
include("recipes/gemma4.jl")
include("recipes/qwen35.jl")
include("recipes/muse_glimmer.jl")
include("tokenizer.jl")
include("precompile.jl")

export load_expert_weights, load_fused_weights
export clear_tuning!
export dequant_rows!, rmsnorm!, rope_neox!, attention!, attention_scratch_length, residual_norm!, attn_heads!, greedy!
export Speculator, generate!, Rejection, propose!, verify!, sample_probs!, DraftHead, DraftState, load_draft_head, draft_rows!, draft_step!
export QWeight, forward!, prefill!, reset!, Snapshot, snapshot, snapshot!, restore!, SamplingParams, Sampler, sample!
export load_hf, load_model, Model, ModelState, Sublayer, OutputHead, NoNorm, AttentionSpec, Attention, GLU, MoE, Parallel, DeltaNetSpec, GatedDeltaNet
export AbstractQuantFormat, Q4KFormat, Q5KFormat, Q6KFormat, Q4_0Format, Q8_0Format, F32Format, BF16Format, quant_format
export block_bytes, block_elems, matvec_cols!, matvec_gather!, matvec_gather_routed!, matvec_gather2!
export n_experts, check_expert_ids
export AbstractTokenizer, GGUFTokenizer, tokenize, tokenize!, detokenize, detokenize!, is_eog, release!

end # module AnviLLM
