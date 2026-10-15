@testmodule GGMLRef begin
    export ggml_row, ggml_row_dot
    using AnviLLM
    include(joinpath(pkgdir(AnviLLM), "test", "ggml_ref.jl"))
end
