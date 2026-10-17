using TestItemRunner
# Tuned attention grids go to a file of this run's own, not the depot's.
ENV["ANVILLM_TUNING_FILE"] = joinpath(mktempdir(), "tuning.toml")
# AnviLLMServer is a separate package with its own test environment.
@run_package_tests filter = ti -> !occursin("/AnviLLMServer/", ti.filename)
