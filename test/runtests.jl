using TestItemRunner
using Pkg
# ROCm's virtual-memory heap for stream-ordered pools keeps freed device memory for its own
# reuse and reports it as used (ROCm 7.2.3: hipMemGetInfo counts it, a pool trim does not
# release it), so `load_model`'s free-memory check refuses a model after an earlier one was
# released; it also mishandles an allocation that fails at full VRAM. The service units turn
# it off the same way. HIP reads this once, before the first HIP call.
get!(ENV, "DEBUG_HIP_MEM_POOL_VMHEAP", "0")
# Choose the test backend before any item's `skip` is evaluated. An explicit
# ANVILLM_TEST_BACKEND wins; a test arg (--AMDGPU or --Metal) installs that backend into the
# test env, which Pkg sandboxes into a temp dir at test time, so the tracked test/Project.toml
# carries no GPU package; otherwise an installed, functional backend is detected and cpu is
# the floor. The result is written to ENV because each item's `skip` reads ENV directly and
# TestItemRunner evaluates a skip before the Dev testmodule loads, so skip and Dev must agree.
if !haskey(ENV, "ANVILLM_TEST_BACKEND")
    _pkg = "--AMDGPU" in ARGS ? "AMDGPU" : "--Metal" in ARGS ? "Metal" : nothing
    if _pkg !== nothing
        Pkg.add(_pkg)   # writes into Pkg's mktempdir sandbox, never the tracked test/Project.toml
        ENV["ANVILLM_TEST_BACKEND"] = lowercase(_pkg)
    else
        _amd = try
            using AMDGPU
            AMDGPU.functional()
        catch
            false
        end
        _metal = false
        if !_amd
            _metal = try
                using Metal
                Metal.functional()
            catch
                false
            end
        end
        ENV["ANVILLM_TEST_BACKEND"] = _amd ? "amdgpu" : (_metal ? "metal" : "cpu")
    end
end
# Tuned attention grids go to a file of this run's own, not the depot's.
ENV["ANVILLM_TUNING_FILE"] = joinpath(mktempdir(), "tuning.toml")
# ANVILLM_TEST_ONLY, when set, is a regular expression: only the test items whose names
# match it run.
const ONLY = get(ENV, "ANVILLM_TEST_ONLY", "")
# AnviLLMServer is a separate package with its own test environment; git worktrees under
# .claude/ hold other checkouts of this package, whose test items are not this one's (the
# path is taken relative to this directory, so that a checkout that is itself such a
# worktree keeps its own items).
@run_package_tests filter = ti -> !occursin("/AnviLLMServer/", ti.filename) && !occursin("/.claude/", relpath(ti.filename, @__DIR__)) && occursin(Regex(ONLY), ti.name)
