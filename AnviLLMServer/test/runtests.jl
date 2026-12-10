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
# ANVILLM_TEST_REAL=1 also runs the items tagged :real_model, which load model files from
# ANVILLM_TEST_MODELS.
# ANVILLM_TEST_VERBOSE=1 prints each test item's own summary line with its wall time.
@run_package_tests verbose = get(ENV, "ANVILLM_TEST_VERBOSE", "") == "1" filter = ti -> (get(ENV, "ANVILLM_TEST_REAL", "") == "1" || :real_model ∉ ti.tags) && occursin(Regex(ONLY), ti.name)
