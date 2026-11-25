# RoPE scaling as llama.cpp applies it: the settings (`RopeScaling`, llama.cpp's `--rope-*`
# and `--yarn-*` options), their combination with the GGUF file's `{arch}.rope.*` keys
# (`llama_context` in src/llama-context.cpp), and, per layer, the frequency factors and
# attention factor that ggml's `rope_yarn` (ggml/src/ggml-cpu/ops.cpp) computes per position
# and pair of values. The kernels rotate by `position * base^(-2i/rot) / factors[i + 1]` and
# multiply the rotated values by an attention factor (`mscale`); a layer's scaling is folded
# into its `factors`, so a model without scaling runs the kernels it always did.

"""
    RopeScaling(; type, freq_base, freq_scale, orig_ctx, ext_factor, attn_factor, beta_fast, beta_slow)

RoPE scaling settings that replace the GGUF file's, with llama.cpp's options' meanings
(`--rope-scaling`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-orig-ctx`,
`--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-fast`, `--yarn-beta-slow`; `--rope-scale N`
is `freq_scale = 1/N`). `type` is `:none`, `:linear` or `:yarn`. `nothing` leaves a setting to the
file; as in llama.cpp, a `freq_base`, `freq_scale` or `orig_ctx` of 0 and an `ext_factor`,
`attn_factor`, `beta_fast` or `beta_slow` below 0 also mean that.
"""
struct RopeScaling
    type::Union{Nothing, Symbol}
    freq_base::Union{Nothing, Float32}
    freq_scale::Union{Nothing, Float32}
    orig_ctx::Union{Nothing, Int}
    ext_factor::Union{Nothing, Float32}
    attn_factor::Union{Nothing, Float32}
    beta_fast::Union{Nothing, Float32}
    beta_slow::Union{Nothing, Float32}
end

function RopeScaling(;
        type = nothing, freq_base = nothing, freq_scale = nothing, orig_ctx = nothing,
        ext_factor = nothing, attn_factor = nothing, beta_fast = nothing, beta_slow = nothing,
    )
    isnothing(type) || type in (:none, :linear, :yarn) || throw(ArgumentError(lazy"RoPE scaling type $(repr(type)) is not :none, :linear or :yarn"))
    isnothing(orig_ctx) || isinteger(orig_ctx) || throw(ArgumentError(lazy"RoPE original context $orig_ctx is not a whole number"))
    unset0(T, x) = isnothing(x) || iszero(x) ? nothing : T(x)
    unset_neg(x) = isnothing(x) || x < 0 ? nothing : Float32(x)
    return RopeScaling(
        type, unset0(Float32, freq_base), unset0(Float32, freq_scale), unset0(Int, orig_ctx),
        unset_neg(ext_factor), unset_neg(attn_factor), unset_neg(beta_fast), unset_neg(beta_slow),
    )
end

"The settings of a model that keeps its file's scaling."
const NO_ROPE_SCALING = RopeScaling()

# The `RopeScaling` a loader (or other `to_device`) carries.
rope_of(::Any) = NO_ROPE_SCALING

# The file's RoPE settings combined with `o` (`llama_context`, src/llama-context.cpp:223-306),
# before any layer's: `attn_factor` is what llama.cpp hands ggml, which under YaRN multiplies
# it by `1 + 0.1 ln(1 / freq_scale)` itself.
function rope_settings(md, o::RopeScaling)
    arch = md["general.architecture"]
    key(k, default) = get(md, arch * "." * k, default)
    trained_type = String(key("rope.scaling.type", "linear"))
    trained_type in ("none", "linear", "yarn", "longrope") ||
        throw(ArgumentError(lazy"$arch.rope.scaling.type is \"$trained_type\", not none, linear, yarn or longrope"))
    type = something(o.type, Symbol(trained_type))
    ropescale = Float32(key("rope.scaling.factor", key("rope.scale_linear", 0.0f0)))
    file_orig = Int(key("rope.scaling.original_context_length", 0))
    freq_scale_train = iszero(ropescale) ? 1.0f0 : 1.0f0 / ropescale
    n_ctx_train = Int(key("context_length", 0))
    freq_scale = type === :none ? 1.0f0 : something(o.freq_scale, freq_scale_train)
    ext_factor = something(o.ext_factor, type === :yarn ? 1.0f0 : 0.0f0)
    attn_factor = something(o.attn_factor, 1.0f0)
    if !iszero(ext_factor)
        factor = 1.0f0 / freq_scale
        mscale = factor <= 1.0f0 ? 1.0f0 : 0.1f0 * log(factor) + 1.0f0
        # llama.cpp replaces any attention factor under YaRN, and cancels the factor ggml adds.
        attn_factor = mscale * (1.0f0 / (1.0f0 + 0.1f0 * log(factor)))
    end
    attn_factor *= Float32(key("rope.scaling.attn_factor", 1.0f0))
    return (;
        type, base = something(o.freq_base, Float32(key("rope.freq_base", 10000.0f0))), freq_scale, ext_factor, attn_factor,
        n_ctx_orig = something(o.orig_ctx, iszero(file_orig) ? n_ctx_train : file_orig), # 0 means the training context, as in llama.cpp
        beta_fast = something(o.beta_fast, 32.0f0), beta_slow = something(o.beta_slow, 1.0f0),
        freq_scale_train, n_ctx_train,
    )
end

"""
    rope_trained_ctx(md, o::RopeScaling = NO_ROPE_SCALING) -> Union{Nothing, Int}

The training context length of a model with GGUF metadata `md` under scaling `o`: the file's
`{arch}.context_length`, or, for YaRN with a frequency scale other than the file's, the original
context length divided by the scale (`llama_init_from_model`, src/llama-context.cpp:4592).
`nothing` for a file without a context length. llama-server caps each slot's context at it.
"""
function rope_trained_ctx(md, o::RopeScaling = NO_ROPE_SCALING)
    s = rope_settings(md, o)
    iszero(s.n_ctx_train) && return nothing
    s.type === :yarn && s.freq_scale != s.freq_scale_train && return floor(Int, s.n_ctx_orig / s.freq_scale)
    return s.n_ctx_train
end

# ggml_rope_yarn_corr_dims (ggml/src/ggml.c), with truncation.
function yarn_corr_dims(n_dims, n_ctx_orig, base, beta_fast, beta_slow)
    corr(n_rot) = n_dims * log(n_ctx_orig / (n_rot * 2 * Float32(π))) / (2 * log(base))
    return max(0.0f0, floor(corr(beta_fast))), min(Float32(n_dims - 1), ceil(corr(beta_slow)))
end

"""
    rope_layer(md, o, base, rot, factors; swa = false) -> (base, factors, mscale)

The rotation base, frequency factors (`nothing`: none) and attention factor `mscale` of one layer
that rotates `rot` values and has base `base` and the file's `factors` (a host vector of `rot/2`
values, or `nothing`) without scaling, under settings `o` over the GGUF metadata `md`: ggml's
`rope_yarn` folded into `factors`. As in llama.cpp, a sliding-window layer (`swa`) keeps its own
base and is not scaled in frequency (it takes the global attention factor, whose YaRN term is 1 at a scale of 1); other
layers take the base of `o` (or the file) in place of `base`. Linear scaling divides each
frequency by the scale; YaRN mixes that with the unscaled frequency by a ramp over the
frequencies' correction dimensions.
"""
function rope_layer(md, o::RopeScaling, base, rot, factors; swa::Bool = false)
    s = rope_settings(md, o)
    swa || (base = s.base)
    fs = swa ? 1.0f0 : s.freq_scale
    mscale = s.attn_factor
    iszero(s.ext_factor) || (mscale *= 1.0f0 + 0.1f0 * log(1.0f0 / fs))
    if fs != 1 && rot > 0
        s.n_ctx_orig > 0 || throw(ArgumentError("RoPE scaling needs the original context length: the file has no $(md["general.architecture"]).context_length; give orig_ctx"))
        low, high = yarn_corr_dims(rot, s.n_ctx_orig, Float32(base), s.beta_fast, s.beta_slow)
        factors = map(0:(rot ÷ 2 - 1)) do i
            ramp = 1.0f0 - min(1.0f0, max(0.0f0, (i - low) / max(0.001f0, high - low)))
            mix = iszero(s.ext_factor) ? 0.0f0 : ramp * s.ext_factor
            return (isnothing(factors) ? 1.0f0 : Float32(factors[i + 1])) / (fs * (1.0f0 - mix) + mix)
        end
    end
    return Float32(base), factors, mscale
end
