# Compares two float32 logit dumps (steps x n_vocab) step by step: rms and max difference, Pearson correlation, top-2 margins.
# julia bench/nano/logit_diff.jl A.logits B.logits [N_VOCAB]
using Printf
readdump(path, nv) = reshape(Float64.(reinterpret(Float32, read(path))), nv, :)
function compare(A, B)
    for k in 1:min(size(A, 2), size(B, 2))
        a, b = A[:, k], B[:, k]
        d = a .- b
        ma, mb = sum(a) / length(a), sum(b) / length(b)
        r = sum((a .- ma) .* (b .- mb)) / sqrt(sum(abs2, a .- ma) * sum(abs2, b .- mb))
        ta, tb = partialsortperm(a, 1:5; rev = true), partialsortperm(b, 1:5; rev = true)
        @printf("step %d: rms %.4f max %.4f (token %d) pearson %.8f; margin %.4f vs %.4f; top5 sets equal %s; argmax %d vs %d\n", k - 1, sqrt(sum(abs2, d) / length(d)), maximum(abs, d), argmax(abs.(d)) - 1, r, a[ta[1]] - a[ta[2]], b[tb[1]] - b[tb[2]], Set(ta) == Set(tb), ta[1] - 1, tb[1] - 1)
    end
    return
end
if abspath(PROGRAM_FILE) == @__FILE__
    nv = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 262144
    compare(readdump(ARGS[1], nv), readdump(ARGS[2], nv))
end
