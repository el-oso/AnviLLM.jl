# Reproduces an open bug: after the gemma-4-26B test item has run (and freed its model) in a
# process, the next test item's first `conv_step!` launch sometimes writes nothing and
# reports no device exception; launching it again on the same buffers gives the right
# result. The conv item then fails with `y` all zeros at its first step and the first
# input missing from the convolution state.
#
# Measured on galen (R9700, ROCm 7.1, AMDGPU.jl master), fresh process per run:
#   - through TestItemRunner (this script, `Pkg.test`, the MCP test worker): fails in about
#     1 run in 5 to 2 in 3, depending on the runner;
#   - replaying the same two item bodies statement by statement in a session: 0 of 7;
#   - with HIP's API log on (`AMD_LOG_LEVEL=3`): 0 of 3; the log shows the launch issued
#     and returning `hipSuccess`;
#   - with `AMDGPU.HIP.device_synchronize()` between `hipModuleLoadData` and the first
#     launch (patching `AMDGPU.Compiler.hiplink`): 2 of 5 still fail.
#   - any other kernel launched before the first `conv_step!` hides it (0 of 4).
#   - it is not AMDGPU.jl #1115's launch path (the cause of the intermittent device trap
#     described in DESIGN.md):
#     with the 26B item on separate launches only, AMDGPU.jl master failed 2 of 6 runs and
#     v2.8.0 with only the `launch_config` boxing fix 2 of 5.
# Not the cause, by measurement: another process's VRAM teardown, the host-to-device
# uploads (the inputs read back intact before the launch), a later overwrite of the
# outputs, interactive threads, or relocations (the kernel has none). The same silent
# first launch was seen once outside any test runner: a new `mv_id!` specialization
# launched after many 256 MB weight copies had been allocated and dropped.
#
#   julia --check-bounds=yes --project=test bench/remeasure/first_launch_repro.jl
using TestItemRunner, Test
pushfirst!(LOAD_PATH, dirname(dirname(@__DIR__)))

const WANT = (
    "gemma-4-26B-A4B forward pass matches the Float64 reference (real GGUF)",
    "conv_step!, l2norm!, delta_step!, gated rmsnorm!, partial rotation and NoNorm equal plain CPU versions",
)

result = try
    TestItemRunner.run_tests(dirname(dirname(@__DIR__)); filter = ti -> ti.name in WANT)
    "passed"
catch e
    sprint(showerror, e)
end
println("RESULT ", result)
