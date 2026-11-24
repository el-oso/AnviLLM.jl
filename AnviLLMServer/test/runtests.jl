using TestItemRunner
# ROCm's virtual-memory heap for stream-ordered pools keeps freed device memory for its own
# reuse and reports it as used (ROCm 7.2.3: hipMemGetInfo counts it, a pool trim does not
# release it), so `load_model`'s free-memory check refuses a model after an earlier one was
# released; it also mishandles an allocation that fails at full VRAM. The service units turn
# it off the same way. HIP reads this once, before the first HIP call.
get!(ENV, "DEBUG_HIP_MEM_POOL_VMHEAP", "0")
# ANVILLM_TEST_ONLY, when set, is a regular expression: only the test items whose names
# match it run.
const ONLY = get(ENV, "ANVILLM_TEST_ONLY", "")
@run_package_tests filter = ti -> occursin(Regex(ONLY), ti.name)
