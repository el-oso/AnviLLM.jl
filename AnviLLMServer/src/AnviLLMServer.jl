"""
    AnviLLMServer

An OpenAI- and Anthropic-compatible chat server around an AnviLLM model, with Jinja chat
templates, reasoning and tool-call parsing. [`serve`](@ref) starts it; the `anvillm`
command (`anvillm serve MODEL.gguf`, or `anvillm serve --models-dir DIR` for a [`Router`](@ref)
over the models in a directory) does so from the shell.
"""
module AnviLLMServer

using AMDGPU: ROCArray
import AMDGPU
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

include("chat_template.jl")
include("text.jl")
include("reply.jl")
include("muse_reply.jl")
include("api.jl")
include("worker.jl")
include("engine.jl")
include("server.jl")
include("router.jl")

export ChatTemplate, ChatTemplateError, render, template_context
export serve, serve_models, ModelServer, Engine, Router, complete

# The `anvillm` command (the package's Pkg app).
function (@main)(args)
    status = run_cli(String.(args))
    iszero(status) || exit(status)
    return nothing
end

end
