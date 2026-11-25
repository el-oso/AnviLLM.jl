# --- The settings of the sampler --------------------------------------------------------------

# llama.cpp's default sampler order (`common_params_sampling::samplers`): the order `sample!`
# runs on the device.
const DEFAULT_SAMPLERS = [:penalties, :dry, :top_n_sigma, :top_k, :typ_p, :top_p, :min_p, :xtc, :temperature]

"""
    SamplingParams(; temperature = 0.8, top_k = 40, top_p = 0.95, min_p = 0.05,
                   repeat_penalty = 1, frequency_penalty = 0, presence_penalty = 0,
                   penalty_last_n = 64, logit_bias = [], min_keep = 0, typical_p = 1,
                   top_n_sigma = -1, xtc_probability = 0, xtc_threshold = 0.1,
                   dynatemp_range = 0, dynatemp_exponent = 1, dry_multiplier = 0,
                   dry_base = 1.75, dry_allowed_length = 2, dry_penalty_last_n = 64,
                   dry_sequence_breakers = ["\\n", ":", "\\"", "*"], dry_breakers = [],
                   mirostat = 0, mirostat_tau = 5, mirostat_eta = 0.1,
                   samplers = DEFAULT_SAMPLERS)

Settings of [`sample!`](@ref), with llama.cpp's meanings and defaults:

- `temperature`: logits are divided by it before the draw; `<= 0` picks the largest logit.
- `top_k`: keep the `top_k` largest logits; `<= 0` keeps all.
- `top_p`: keep the fewest largest-probability tokens whose probabilities (at temperature
  1, over the tokens top-k kept) sum to at least `top_p`; `>= 1` keeps all.
- `min_p`: keep the tokens whose probability is at least `min_p` times the largest's.
- `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `penalty_last_n`: each token
  among the last `penalty_last_n` of the history has its logit divided by
  `repeat_penalty` (multiplied, when negative), then lowered by `frequency_penalty` times
  its count there plus `presence_penalty`. A negative `penalty_last_n` disables them, as `0` does.
- `logit_bias`: `token id (0-based) => bias` pairs added to the logits, in order, before the
  penalties (a token listed twice gets both); `-Inf` removes a token.
- `min_keep`: the filters (top-p, min-p, typical-p, XTC) keep at least this many tokens.
- `typical_p`: locally typical sampling; `>= 1` is off.
- `top_n_sigma`: keep the tokens whose logit is within this many standard deviations of the
  largest; `<= 0` is off.
- `xtc_probability`, `xtc_threshold`: with this probability, remove every token of at least
  `xtc_threshold` probability but the least likely of them; off for a probability `<= 0` or a
  threshold above 0.5.
- `dynatemp_range`, `dynatemp_exponent`: with a range above 0, the temperature is
  `temperature ± range` by the normalized entropy to the power of the exponent.
- `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`,
  `dry_sequence_breakers`: DRY lowers the logit of a token that would extend a repetition of at
  least `dry_allowed_length` tokens in the last `dry_penalty_last_n` by
  `dry_multiplier * dry_base ^ (length - dry_allowed_length)`; off for a multiplier of 0, a base
  below 1 or a window of 0. `dry_breakers` are the breakers' token sequences (a first token and
  the tokens after it) that `dry_sequence_breakers`, texts, stand for in the model's vocabulary
  (`dry_breakers`).
- `mirostat`, `mirostat_tau`, `mirostat_eta`: Mirostat 1 or 2 replaces the samplers.
- `samplers`: the order the samplers run in, of `:penalties`, `:dry`, `:top_n_sigma`, `:top_k`,
  `:typ_p`, `:top_p`, `:min_p`, `:xtc` and `:temperature` (`:infill` and `:adaptive_p` are not
  supported). The default order runs on the device ([`sample!`](@ref)); other settings the device
  does not run ([`needs_chain`](@ref)) run through a [`SamplerChain`](@ref) on the host.
"""
Base.@kwdef struct SamplingParams
    temperature::Float32 = 0.8f0
    top_k::Int = 40
    top_p::Float32 = 0.95f0
    min_p::Float32 = 0.05f0
    repeat_penalty::Float32 = 1.0f0
    frequency_penalty::Float32 = 0.0f0
    presence_penalty::Float32 = 0.0f0
    penalty_last_n::Int = 64
    logit_bias::Vector{Pair{Int32, Float32}} = Pair{Int32, Float32}[]
    min_keep::Int = 0
    typical_p::Float32 = 1.0f0
    top_n_sigma::Float32 = -1.0f0
    xtc_probability::Float32 = 0.0f0
    xtc_threshold::Float32 = 0.1f0
    dynatemp_range::Float32 = 0.0f0
    dynatemp_exponent::Float32 = 1.0f0
    dry_multiplier::Float32 = 0.0f0
    dry_base::Float32 = 1.75f0
    dry_allowed_length::Int = 2
    dry_penalty_last_n::Int = 64
    dry_sequence_breakers::Vector{String} = ["\n", ":", "\"", "*"]
    dry_breakers::Vector{Pair{Int32, Vector{Int32}}} = Pair{Int32, Vector{Int32}}[]
    mirostat::Int = 0
    mirostat_tau::Float32 = 5.0f0
    mirostat_eta::Float32 = 0.1f0
    samplers::Vector{Symbol} = copy(DEFAULT_SAMPLERS)
end

has_penalties(p::SamplingParams) = p.penalty_last_n > 0 &&
    (p.repeat_penalty != 1 || !iszero(p.frequency_penalty) || !iszero(p.presence_penalty))

dry_enabled(p::SamplingParams) = !iszero(p.dry_multiplier) && p.dry_base >= 1 && p.dry_penalty_last_n > 0

# `==` and `hash` compare the vector fields by value.
sampling_fields(p::SamplingParams) = ntuple(i -> getfield(p, i), Val(fieldcount(SamplingParams)))
Base.:(==)(a::SamplingParams, b::SamplingParams) = sampling_fields(a) == sampling_fields(b)
Base.hash(p::SamplingParams, h::UInt) = hash(sampling_fields(p), h)

"""
    needs_chain(p::SamplingParams) -> Bool

Whether `p` is a configuration `sample!` runs on the host, through a [`SamplerChain`](@ref), not on the
device: another sampler order, Mirostat, `min_keep`, typical-p, top-n-sigma, XTC, dynamic temperature, DRY,
or a `top_k` above the device search's limit.
"""
needs_chain(p::SamplingParams) = p.samplers != DEFAULT_SAMPLERS || !iszero(p.mirostat) || !iszero(p.min_keep) ||
    p.typical_p < 1 || p.top_n_sigma > 0 || (p.xtc_probability > 0 && p.xtc_threshold <= 0.5f0) ||
    p.dynatemp_range > 0 || dry_enabled(p) || p.top_k > SAMPLE_CAP

"""
    history_window(p::SamplingParams) -> Int

How many of the latest tokens `sample!` reads of its `history`: the longest window of the penalties and DRY.
"""
history_window(p::SamplingParams) = max(p.penalty_last_n, dry_enabled(p) ? p.dry_penalty_last_n : 0, 0)

"""
    draft_compatible(p::SamplingParams) -> Bool

Whether a draft head can decode with `p`: a sampled draw follows `sample_probs!`, which the device
path defines, and greedy decoding is the largest raw logit, which differs from `sample!`'s when
penalties or a logit bias apply.
"""
draft_compatible(p::SamplingParams) = !needs_chain(p) && !(p.temperature <= 0 && (has_penalties(p) || !isempty(p.logit_bias)))
