using Test, LinearAlgebra, Random, NonlinearIdentification

BLAS.set_num_threads(1)
@testset "NonlinearIdentification" verbose=true begin
    suites = ("records","measurement_controls","acquisition","core","prediction","equation_evaluation", "unit_free_rank", "rank_ambiguity", "record_precision", "constant_channels","innovations","interaction_audit","optimization","validation","selection_stops","withhold_predictions",
                  "persistence","model_storage","refined_diagnostics","forecast_contracts","adversarial","numerical_audit","solver_range","rank_refinement","blocked_refinement",
                  "blocked_drift","refit_allowance","wide_shift","score_replay","score_contrasts","dense_ridge32","record_weights","weight_projection","weighted_report",
                  "precision_context","weak_predictions","five_minutes","trials","forecasting","forecast_boundaries","fixed_output_latency","bool_time","selection_latency","edge_cases","strict_contracts","tutorials",
                  "blocked_frols","frols_resolution","bounded_steps","weak_damping","active_bound_inputs","map_validation","jacobian_retries","solver_stationarity","parameter_units","local_identifiability","false_convergence","training_objectives",
                  "inverse_products","product_range","iterated_lags",
                  "direct","design_report","probe_geometry","scaling","instruments","current_iv","iv_safety","iv_precision","iv_overidentified","inference_history","inference_conversion","inference_dependence",
                  "online","online_boundaries","online_idle","stream_windows","stream_safety","linear_inference","grouped_contrast","statistical_audit","paired_interval","fragment_groups","unequal_windows","uncertainty","run_bands","unit_bands","delayed_online","delayed_feedback","feedback_assignment_test","closed_loop_workflow","heater_pi","feedback_projection_test","feedback_latency_test","feedback_saturation_test",
                  "dwell_control","feedback_budget","feedback_pilot","cadence","run_calibration","calibration_safety","physical_study","device_timing","claim_levels","partial_visits","direct_workflow","workflow_safety","field_audit","field_diagnostics","issued_forecasts","visit_roster","joint_visit_bands","selection_coverage_audit","choosing_forecasts","online_benchmark","online_profile",
                  "weighted_pilot","sensor_boundary","shared_outage","provenance_roundtrip","first_call","remedies","results","display","shared_names","ci_list")
    # Without names all of them run.
    unknown = setdiff(ARGS,suites)
    isempty(unknown) || error("no such test: " * join(unknown,", "))
    for suite in (isempty(ARGS) ? suites : ARGS)
        include(suite * ".jl")
    end
    @testset "Public dispatch" begin
        @test isempty(Test.detect_ambiguities(NonlinearIdentification; recursive=true))
        @test all(s -> isdefined(NonlinearIdentification,s), names(NonlinearIdentification))
    end
end
