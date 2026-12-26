using TestItemRunner
using Pkg
# ROCm's virtual-memory heap for stream-ordered pools keeps freed device memory for its own
# reuse and reports it as used (ROCm 7.2.3: hipMemGetInfo counts it, a pool trim does not
# release it), so `load_model`'s free-memory check refuses a model after an earlier one was
# released; it also mishandles an allocation that fails at full VRAM. The service units turn
# it off the same way. HIP reads this once, before the first HIP call.
get!(ENV, "DEBUG_HIP_MEM_POOL_VMHEAP", "0")
# Choose the test backend before any item's `skip` is evaluated, from the hardware present:
# an AMD GPU driver (/dev/kfd) selects amdgpu, an NVIDIA driver (/dev/nvidiactl) selects cuda,
# Apple silicon selects metal, anything else cpu.
# ANVILLM_TEST_BACKEND, or a --AMDGPU, --CUDA, --Metal or --cpu test argument, overrides the choice.
# The backend package is added to the test env, which Pkg sandboxes into a temp dir at test
# time, so the tracked test/Project.toml carries no GPU package. A GPU backend that does not
# work on hardware that has it is an error, not a fall back to cpu. The result is written to
# ENV because each item's `skip` reads ENV directly and TestItemRunner evaluates a skip before
# the Dev testmodule loads, so skip and Dev must agree.
const BACKEND = get(ENV, "ANVILLM_TEST_BACKEND") do
    "--AMDGPU" in ARGS ? "amdgpu" : "--CUDA" in ARGS ? "cuda" : "--Metal" in ARGS ? "metal" : "--cpu" in ARGS ? "cpu" :
        ispath("/dev/kfd") ? "amdgpu" : ispath("/dev/nvidiactl") ? "cuda" : Sys.isapple() && Sys.ARCH === :aarch64 ? "metal" : "cpu"
end
const BACKEND_PKG = get(Dict("amdgpu" => "AMDGPU", "cuda" => "CUDA", "metal" => "Metal"), BACKEND, nothing)
if BACKEND != "cpu"
    isnothing(BACKEND_PKG) && error("unknown ANVILLM_TEST_BACKEND $(repr(BACKEND)): use amdgpu, cuda, metal or cpu")
    isnothing(Base.find_package(BACKEND_PKG)) && Pkg.add(BACKEND_PKG)
    @eval using $(Symbol(BACKEND_PKG))
    Base.invokelatest(getfield(Main, Symbol(BACKEND_PKG)).functional) ||
        error("$BACKEND_PKG is installed but not functional on this machine; fix the driver, or run with ANVILLM_TEST_BACKEND=cpu")
end
ENV["ANVILLM_TEST_BACKEND"] = BACKEND
# Tuned attention grids go to a file of this run's own, not the depot's.
ENV["ANVILLM_TUNING_FILE"] = joinpath(mktempdir(), "tuning.toml")
# ANVILLM_TEST_ONLY, when set, is a regular expression: only the test items whose names
# match it run. ANVILLM_TEST_FILE likewise selects by the item's file name.
const ONLY = get(ENV, "ANVILLM_TEST_ONLY", "")
const FILE = get(ENV, "ANVILLM_TEST_FILE", "")
# AnviLLMServer is a separate package with its own test environment; git worktrees under
# .claude/ hold other checkouts of this package, whose test items are not this one's (the
# path is taken relative to this directory, so that a checkout that is itself such a
# worktree keeps its own items).
# ANVILLM_TEST_REAL=1 also runs the items tagged :real_model, which load model files from
# ANVILLM_TEST_MODELS.
# ANVILLM_TEST_VERBOSE=1 prints each test item's own summary line with its wall time.
@run_package_tests verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" filter = ti -> (get(ENV, "ANVILLM_TEST_REAL", "") == "1" || :real_model ∉ ti.tags) && !occursin("/AnviLLMServer/", ti.filename) && !occursin("/.claude/", relpath(ti.filename, @__DIR__)) && occursin(Regex(ONLY), ti.name) && occursin(Regex(FILE), basename(ti.filename))
