module ActuatorTrials
using NonlinearIdentification, TOML
include("logs.jl")

function study(dir)
    ispath(dir) && error("Use a new output directory")
    mkpath(dir)
    write_logs(dir)

    train = Experiment[]
    excluded = Dict{String,Int}()
    for id in ("train-a", "train-b", "train-c")
        audit = inspect_log(dir, id)
        isempty(audit.dropped) || error("Invalid samples in $id")
        if !isempty(audit.breaks)
            all(b -> b.reason == :clock_drift, audit.breaks) || error("Gap in $id")
            excluded[id] = first(audit.breaks).index
            println("Excluded $id for cumulative clock drift from sample ", excluded[id])
            continue  # Exclude the whole faulty run, including its early samples.
        end
        push!(train, only(audit.records))
    end

    spec = NARX([Y(1), U(1), U(1)^2])
    model = fit(spec, train, LeastSquares())
    println(equation(model))
    audit = inspect_log(dir, "test")
    isempty(audit.breaks) && isempty(audit.dropped) || error("Invalid test clock or samples")
    d = only(audit.records)
    one_step = predict(model, d)
    five_step = predict(model, d; horizon=5)
    free = simulate(model, d.u; history=prefix(d, model.warmup))
    start = five_step.initialization + 1
    scores = map((one_step, five_step, free)) do p
        only(metrics(p, d; start))
    end
    for (name, p, score) in zip(("one step", "five steps", "free run"),
                                (one_step, five_step, free), scores)
        println(name, " RMSE = ", score.rmse, " mm over ", score.n, " targets (", p.status, ")")
    end

    # Supply the reload process only the schedule and one initial measurement.
    forecast = mkdir(joinpath(dir, "forecast"))
    save_model(joinpath(forecast, "model.toml"), model)
    packet = Dict("command_V"=>vec(d.u), "position0_mm"=>d.y[1,1], "Ts"=>d.Ts)
    open(io -> TOML.print(io, packet), joinpath(forecast, "forecast.toml"), "w")
    script = joinpath(@__DIR__, "reload.jl")
    project = dirname(Base.active_project())
    run(`$(Base.julia_cmd()) --startup-file=no --project=$project $script $forecast`)
    replay = parse.(Float64, readlines(joinpath(forecast, "positions_mm.txt")))
    isapprox(replay, vec(free.values[:,2:end]); atol=1e-12, rtol=0) ||
        error("Fresh-process simulation changed")
    println("Fresh process reproduced all ", length(replay), " simulated positions.")
    return (; train, excluded, spec, model, d, scores, free, replay)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass a new output directory")
    ActuatorTrials.study(abspath(only(ARGS)))
end
