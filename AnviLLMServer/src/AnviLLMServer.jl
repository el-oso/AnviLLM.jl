"""
    AnviLLMServer

An OpenAI- and Anthropic-compatible chat server around an AnviLLM model, with Jinja chat
templates, reasoning and tool-call parsing. [`serve`](@ref) starts it; the `anvillm`
command (`anvillm serve MODEL.gguf`, or `anvillm serve --models-dir DIR` for a [`Router`](@ref)
over the models in a directory) does so from the shell.
"""
module AnviLLMServer

using AMDGPU: ROCArray
using AnviLLM: Model, ModelState, GGUFTokenizer, SamplingParams, Sampler, Snapshot, forward!, prefill!, reset!, sample!, snapshot, snapshot!, restore!,
    detokenize!, is_eog, release!, load_model
import AnviLLM
using GGUFForge: read_gguf
import GGUFForge
import HTTP
import MbedTLS
import JSON
import Printf
import TOML

include("gbnf.jl")
include("grammar.jl")
include("json_schema.jl")
include("gp.jl")
include("chat_template.jl")
include("text.jl")
include("reply.jl")
include("muse_reply.jl")
include("tool_grammar.jl")
include("tool_request.jl")
include("continuation.jl")
include("constraint.jl")
include("api.jl")
include("logprobs.jl")
include("worker.jl")
include("constrained.jl")
include("checkpoints.jl")
include("engine.jl")
include("tokens.jl")
include("server.jl")
include("router.jl")

export ChatTemplate, ChatTemplateError, render, template_context
export serve, serve_models, ModelServer, Engine, Router, complete, Constraint, GrammarError

# The array type engines load models into: `ROCArray`, or `MtlArray` when the environment
# variable ANVILLM_DEVICE is "metal" and Metal is loaded (AnviLLMServerMetalExt).
const DEVICE = Ref{Any}(ROCArray)

const METAL = Base.PkgId(Base.UUID("dde4c033-4e86-420c-a63e-0dd931031962"), "Metal")

# Loads the GPU package ANVILLM_DEVICE names ("amdgpu", the default, or "metal").
function load_device_package()
    name = get(ENV, "ANVILLM_DEVICE", "amdgpu")
    name in ("amdgpu", "metal") || throw(ArgumentError(lazy"ANVILLM_DEVICE is $(repr(name)), not \"amdgpu\" or \"metal\""))
    name == "metal" && Base.require(METAL)
    return nothing
end

# The `anvillm` command (the package's Pkg app). The command runs in the world where the
# GPU package is loaded.
function (@main)(args)
    load_device_package()
    status = Base.invokelatest(run_cli, String.(args))
    iszero(status) || exit(status)
    return nothing
end

end
