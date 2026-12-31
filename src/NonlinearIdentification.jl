"""
Fit interpretable discrete-time input–output equations to experimental records,
then compare one-step prediction, multi-step forecasts and free simulation.

A typical session builds an [`Experiment`](@ref) per recording, declares
candidate terms with [`NARX`](@ref), estimates a [`Model`](@ref) using
[`fit`](@ref), and scores [`predict`](@ref) and [`simulate`](@ref) on a
separate record with [`metrics`](@ref).
"""
module NonlinearIdentification

using LinearAlgebra
using Random
using TOML

# The names that Julia's statistics packages share, so that `using StatsBase` or `using Distributions` beside this package brings no conflict.
import StatsAPI: fit, predict, coef, coefnames, stderror, vcov

export Experiment, History, prefix, split_gaps, from_table, align_input, downsample
export Y, U, E, constant, basis, PolynomialBasis, NARX, dictionary_size
export Model, fit, coef, coefnames, stderror, vcov, equation, selectionpath, LeastSquares, FROLS, designmatrix
export Prediction, predict, simulate, ensemble, innovations, innovation_check, ELS
export ParametricMap, fitmap, map_residuals, map_loss, model_loss, refine
export InputPlan, input_requirements, forecast, scorecard, EstimationError
export DirectModel, fitdirect, compare_direct, design_report
export ChannelScaling, fit_scaling, apply_scaling, undo_scaling
export fitiv
export OnlineQR, OnlineSubset, reset_history!
export hac_uncertainty, selection_stability
export metrics, diagnostics, tune, paired_interval, ols_uncertainty
export assess_direct, cadence_report, calibrate_runs, assess_run, assess_unit, run_interval
export save_model, load_model
export Volterra, SmoothDecay, VolterraModel, kernel, Blocks, BlockModel, curve

# Part of the interface, but not exported, because other packages export the name.
VERSION >= v"1.11" && eval(Expr(:public, :Term))

include("reports.jl")
include("records.jl")
include("terms.jl")
include("record_precision.jl")
include("rank_refinement.jl")
include("record_weights.jl")
include("fitting.jl")
include("blocked_refinement.jl")
include("forecasting.jl")
include("prediction.jl")
include("innovations.jl")
include("optimization.jl")
include("validation.jl")
include("scaling.jl")
include("instruments.jl")
include("direct.jl")
include("input_models.jl")
include("smooth_kernels.jl")
include("volterra.jl")
include("curve_memory.jl")
include("blocks.jl")
include("online.jl")
include("linear_inference.jl")
include("uncertainty.jl")
include("design_report.jl")
include("scorecard.jl")
include("direct_workflow.jl")
include("cadence.jl")
include("run_calibration.jl")
include("persistence.jl")
include("display.jl")
include("summaries.jl")
include("input_model_output.jl")
include("hints.jl")
include("precompile.jl")

end
