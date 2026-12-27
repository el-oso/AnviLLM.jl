"""
    AnviLLMServer

An OpenAI- and Anthropic-compatible chat server around an AnviLLM model, with Jinja chat
templates, reasoning and tool-call parsing. [`serve`](@ref) starts it; the `anvillm`
command (`anvillm serve MODEL.gguf`, or `anvillm serve --models-dir DIR` for a [`Router`](@ref)
over the models in a directory) does so from the shell.
"""
module AnviLLMServer

using AnviLLM: Model, ModelState, GGUFTokenizer, SamplingParams, Sampler, Snapshot, forward!, prefill!, reset!, sample!, snapshot, snapshot!, restore!,
    detokenize!, is_eog, release!, load_model
import AnviLLM
using GGUFForge: read_gguf
import GGUFForge
import HTTP
import MbedTLS
import JSON
import Printf
using PrecompileTools: @setup_workload, @compile_workload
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

# The array type engines load models into, or `nothing` until the extension of the device package
# that ANVILLM_DEVICE names ("amdgpu", the default, "cuda" or "metal") sets it: `ROCArray`, `CuArray`
# or `MtlArray`.
const DEVICE = Ref{Any}(nothing)

const DEVICE_PACKAGES = Dict(
    "amdgpu" => Base.PkgId(Base.UUID("21141c5a-9bdb-4563-92ae-f87d6854732e"), "AMDGPU"),
    "cuda" => Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA"),
    "metal" => Base.PkgId(Base.UUID("dde4c033-4e86-420c-a63e-0dd931031962"), "Metal"),
)

device_name() = get(ENV, "ANVILLM_DEVICE", "amdgpu")

# The array type engines load models into; fails when no device package is loaded.
function device()
    isnothing(DEVICE[]) && throw(
        ArgumentError(lazy"ANVILLM_DEVICE is $(repr(device_name())) but no device package is loaded (the server loads it at startup; call load_device_package() first)"),
    )
    return DEVICE[]
end

# Loads the device package ANVILLM_DEVICE names; its extension then sets `DEVICE`.
function load_device_package()
    name = device_name()
    pkg = get(DEVICE_PACKAGES, name, nothing)
    isnothing(pkg) && throw(ArgumentError(lazy"ANVILLM_DEVICE is $(repr(name)), not one of \"amdgpu\", \"cuda\", \"metal\""))
    try
        Base.require(pkg)
    catch err
        err isa InterruptException && rethrow()
        throw(ArgumentError(lazy"ANVILLM_DEVICE is $(repr(name)) but its package $(pkg.name) cannot be loaded: $(sprint(showerror, err))"))
    end
    # Base logs an extension that fails to load instead of throwing it.
    isnothing(DEVICE[]) && throw(
        ArgumentError(lazy"ANVILLM_DEVICE is $(repr(name)) and $(pkg.name) is loaded, but its extension AnviLLMServer$(pkg.name)Ext did not set the device (see the extension's load error above)"),
    )
    return nothing
end

include("precompile.jl")

# The `anvillm` command (the package's Pkg app). The command runs in the world where the
# GPU package is loaded.
function (@main)(args)
    load_device_package()
    status = Base.invokelatest(run_cli, String.(args))
    iszero(status) || exit(status)
    return nothing
end

end
