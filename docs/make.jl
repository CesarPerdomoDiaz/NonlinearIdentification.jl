using NonlinearIdentification, Documenter

# The default build checks every transcript. The explicit HTML-only option
# is for restricted environments where Julia cannot capture subprocess IO.
# Deployment needs the explicit "--deploy" argument.
# A source archive has no revision to link to. Keep all manual and
# doctest checks there and omit only the remote source/edit links.
checkout = ispath(joinpath(@__DIR__, "..", ".git"))
links = checkout ?
    (; repo=Remotes.GitHub("CesarPerdomoDiaz", "NonlinearIdentification.jl")) :
    (; remotes=nothing)
makedocs(;
    sitename="NonlinearIdentification.jl",
    modules=[NonlinearIdentification],
    links...,
    checkdocs=:exports, doctest=!("--html-only" in ARGS),
    # Plain file names keep the built manual browsable without a web server.
    format=Documenter.HTML(prettyurls=false, search_size_threshold_warn=1024*2^10,
                           repolink="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl",
                           edit_link=checkout ? "main" : nothing),
    pages=["Home" => "index.md",
           "Start here" => ["Five minutes" => "five_minutes.md",
                            "Identification basics" => "introduction.md"],
           "Tutorials" => ["Several actuator runs" => "trials.md",
                           "Find a delay" => "delays.md",
                           "Which forecasts were possible?" => "choosing_forecasts.md",
                           "Forecast honestly" => "forecasting.md",
                           "Forecast without future inputs" => "direct.md",
                           "Kite flight" => "flight.md"],
           "Guide" => ["Import experiments" => "records.md",
                       "Pressure and flow from a pump log" => "field_workflow.md",
                       "Inspect a logged forecast" => "field_diagnostics.md",
                       "Audit and replay" => "field_audit.md",
                       "Equations and selection" => "equations.md",
                       "Prediction and simulation" => "prediction.md",
                       "Physical equations" => "optimization.md",
                       "Innovations" => "innovations.md",
                       "Validation" => "validation.md",
                       "Fixed-design inference" => "linear_inference.md",
                       "Check issued inputs and names" => "channel_order.md",
                       "Model files" => "persistence.md",
                       "Export and replay in a second process" => "model_handoff.md"],
           "Experimental methods" => [
                       "Scaling and uncertainty" => "experimental.md",
                       "Independent units" => "grouped.md",
                       "Incomplete visits" => "calibration_safety.md",
                       "Check a visit schedule" => "visit_roster.md",
                       "Joint forecast bands" => "joint_visit_bands.md",
                       "Streaming and delays" => "streaming.md",
                       "Estimation under feedback" => "feedback.md",
                       "A closed-loop log" => "closed_loop_workflow.md",
                       "Check the instruments" => "instrument_diagnostics.md",
                       "Feedback experiments" => "feedback_studies.md"],
           "API reference" => [
                       "Index, terms and estimation" => "api.md",
                       "Experimental workflows" => "api_workflows.md",
                       "Models and forecasts" => "api_models.md"]])

"--deploy" in ARGS &&
    deploydocs(; repo="github.com/CesarPerdomoDiaz/NonlinearIdentification.jl.git", devbranch="main")
