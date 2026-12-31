# Pkg.test() runs the group `core`. For single files, or for another group, use
#
#     Pkg.test(test_args=["records", "prediction"])
#     ENV["GROUP"] = "all"; Pkg.test()
#
# `rounding` checks results at the limits of the number types, `estimators` the iterative fits and the standard errors.
using Test, LinearAlgebra, Random, NonlinearIdentification

const GROUPS = Dict(
    "core" => [
        "quality", "readme", "shared_names", "summaries", "display", "remedies", "results", "first_call",
        "records", "acquisition", "measurement_controls", "tables", "plots", "persistence", "model_storage",
        "core", "equation_evaluation", "prediction", "forecasting", "forecast_boundaries", "forecast_contracts",
        "validation", "uncertainty", "paired_interval", "grouped_contrast", "refined_diagnostics", "design_report",
        "direct", "direct_workflow", "workflow_safety", "provenance_roundtrip", "fragment_groups", "withhold_predictions",
        "cadence", "run_calibration", "calibration_safety", "unequal_windows", "volterra", "blocks",
        "online", "online_boundaries", "online_idle", "stream_windows", "stream_safety", "strict_contracts",
    ],
    "estimators" => [
        "innovations", "optimization", "map_validation", "bounded_steps", "weak_damping", "active_bound_inputs",
        "jacobian_retries", "solver_stationarity", "parameter_units", "local_identifiability", "false_convergence",
        "instruments", "current_iv", "iv_safety", "iv_precision", "iv_overidentified",
        "linear_inference", "inference_history", "inference_conversion", "inference_dependence", "statistical_audit", "noise_lags",
    ],
    "rounding" => [
        "record_precision", "unit_free_rank", "rank_ambiguity", "rank_refinement", "constant_channels", "scaling",
        "blocked_refinement", "blocked_drift", "blocked_frols", "frols_resolution", "selection_stops", "selection_latency",
        "record_weights", "weight_projection", "weighted_report", "score_replay", "score_contrasts", "dense_ridge32",
        "wide_shift", "solver_range", "precision_context", "weak_predictions", "probe_geometry", "numerical_audit",
        "product_range", "inverse_products", "iterated_lags", "adversarial", "edge_cases", "bool_time",
    ],
)
const FILES = reduce(vcat, values(GROUPS))

# A new file must not be forgotten here. These are parts of other tests or run apart, see .github/workflows/CI.yml.
found = [first(splitext(f)) for f in readdir(@__DIR__) if endswith(f, ".jl")]
missed = setdiff(found, FILES, ["runtests", "coverage", "threaded_online", "juliacontrol", "import_audit", "forecast_recipe"])
isempty(missed) || error("add to a group in test/runtests.jl: " * join(missed, ", "))

group = get(ENV, "GROUP", "core")
files = !isempty(ARGS) ? ARGS : group == "all" ? FILES : get(() -> error("GROUP is all, " * join(keys(GROUPS), ", ")), GROUPS, group)
unknown = setdiff(files, FILES)
isempty(unknown) || error("no such test: " * join(unknown, ", "))

BLAS.set_num_threads(1)
@testset "NonlinearIdentification" verbose = true begin
    @testset "$file" verbose = true for file in files
        include(file * ".jl")
    end
end
