# Weight bytes one decode token reads from Qwen4-35B-A3B, summed from the GGUF's own tensor
# sizes (`cld(nelem, block) * type_size`): every tensor of the layers and the output head
# in full, the routed-expert tensors (`*_exps`) at the share `expert_used_count /
# expert_count`, and none of the embedding tables, which a step reads one row of.
#
#   julia --project=bench bench/remeasure/step_weight_bytes.jl [MATVEC_NET_US]
#
# With the net matvec time of a step (µs, from kernel_times.jl) it prints the bandwidth
# that time implies. One JSON line goes to bench/results/kernel_times/.
using AnviLLM, GGUFForge, Printf

const FILE = "/home/el_oso/Documents/claude/ornith15/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
f = AnviLLM.read_split_gguf(FILE)
md = f.metadata
arch = md["general.architecture"]
nexp = Int(md["$arch.expert_count"])
nused = Int(md["$arch.expert_used_count"])
bytes(i) = cld(prod(i.dims), GGUFForge.ggml_blck_size(i.ggml_type)) * GGUFForge.ggml_type_size(i.ggml_type)
groups = Dict{String, Tuple{Float64, Float64, String}}()   # suffix => (file bytes, bytes read per step, type)
for i in f.tensor_infos
    suffix = replace(i.name, r"^blk\.\d+\." => "blk.")
    embed = startswith(i.name, "token_embd") || occursin(r"(^|\.)ple_?(embd|embed|table)|per_layer_token_embd", i.name)
    read = embed ? 0.0 : occursin("_exps", i.name) ? bytes(i) * nused / nexp : float(bytes(i))
    b, r, _ = get(groups, suffix, (0.0, 0.0, ""))
    groups[suffix] = (b + bytes(i), r + read, string(i.ggml_type))
end
total = sum(r for (_, r, _) in values(groups))
@printf("%d experts, %d used per token\n  file MB  read MB/step  tensor group (last type)\n", nexp, nused)
for k in sort(collect(keys(groups)); by = k -> -groups[k][2])
    b, r, t = groups[k]
    @printf("%9.1f  %9.1f  %s (%s)\n", b / 1.0e6, r / 1.0e6, k, t)
end
@printf("weights read per step: %.1f MB\n", total / 1.0e6)
us = isempty(ARGS) ? nothing : parse(Float64, ARGS[1])
isnothing(us) || @printf("at %.0f µs: %.1f GB/s\n", us, total / us / 1.0e3)
outdir = joinpath(@__DIR__, "..", "results", "kernel_times")
mkpath(outdir)
open(joinpath(outdir, "kernel_times_qwen4_weight_bytes.json"), "w") do io
    println(io, "{\"bytes_per_step\":$(Int(round(total))),\"expert_count\":$nexp,\"expert_used\":$nused,\"groups\":{", join(("\"$k\":$(Int(round(groups[k][2])))" for k in sort(collect(keys(groups)))), ","), "}}")
end
