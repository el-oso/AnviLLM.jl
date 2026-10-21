using TestItemRunner
# Tuned attention grids go to a file of this run's own, not the depot's.
ENV["ANVILLM_TUNING_FILE"] = joinpath(mktempdir(), "tuning.toml")
# ANVILLM_TEST_ONLY, when set, is a regular expression: only the test items whose names
# match it run.
const ONLY = get(ENV, "ANVILLM_TEST_ONLY", "")
# AnviLLMServer is a separate package with its own test environment; git worktrees under
# .claude/ hold other checkouts of this package, whose test items are not this one's.
@run_package_tests filter = ti -> !occursin("/AnviLLMServer/", ti.filename) && !occursin("/.claude/", ti.filename) && occursin(Regex(ONLY), ti.name)
