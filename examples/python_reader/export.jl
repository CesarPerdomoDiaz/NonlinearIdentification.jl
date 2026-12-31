# From the package root, choose a new directory and use two Julia processes.
# julia --startup-file=no --project=. examples/python_reader/export.jl export handoff
# julia --startup-file=no --project=. examples/python_reader/export.jl check handoff
module ModelHandoff

using NonlinearIdentification

# Two delayed responses on a synthetic test stand, sampled every 250 ms.
# Row k depends on row k-2. The first two measured rows initialize the run.
function stand(phase; n = 16)
    drive = [1.0 + mod(k + phase, 5) for k in 0:(n - 1)]
    feed = [4.0 + mod(3k + phase, 7) for k in 0:(n - 1)]
    y = zeros(2, n)
    y[:, 1:2] = [8.0 6.0; 2.0 3.0]
    for k in 3:n
        y[1, k] = 0.5y[1, k - 2] + 2drive[k - 2]
        y[2, k] = 0.25y[2, k - 2] + 0.5feed[k - 2]
    end
    return Experiment(
        y, [drive'; feed'], 0.25; id = "stand-$phase",
        ynames = (:pressure, :flow), yunits = ("kPa", "L/min"),
        unames = (:drive, :feed), uunits = ("V", "L/min"), availability = :measured
    )
end

function produce(dir)
    training = stand(2)
    # External coefficients arrive by output name. Within each vector the
    # order is exactly [lagged output, lagged input]. Use a Float64 layout.
    gains = (flow = [0.25, 0.5], pressure = [0.5, 2.0])
    spec = NARX([[Y(2, 1), U(2, 1)], [Y(2, 2), U(2, 2)]])
    physical = Model(spec, training, [gains[Symbol(y)] for y in training.ynames])
    # Fit the same decision lead directly. Direct dictionaries use U(1)
    # for the origin. Include an intercept when centering these channels.
    terms = NARX([[constant(), Y(1, j), U(1, j)] for j in 1:2])
    direct = fitdirect(terms, training; horizon = 2, preprocess = :standardize)
    mkdir(dir)  # refuse to overwrite an existing export
    save_model(joinpath(dir, "recursive.toml"), physical)
    return save_model(joinpath(dir, "direct.toml"), direct)
end

function check(dir)
    # No fitting in this process. The expected horizon, history, units,
    # channel order and two reference readings come from the application.
    model = load_model(joinpath(dir, "recursive.toml"))
    direct = load_model(joinpath(dir, "direct.toml"))
    model isa Model{Float64} && model.warmup == 2 || error("expected two rows of recursive history")
    direct isa DirectModel{Float64} && !isnothing(direct.scaling) || error("expected scaled direct model")
    log = stand(0; n = 8)
    # A matrix by itself has no units or column clock. Take the entire input
    # sequence and the named history from the same checked experiment.
    run = simulate(model, log.u; history = prefix(log, 2))
    run.status == :ok && run.values[:, 3] == [6.0, 2.5] || error("reference output mismatch")
    run.values[:, 3:8] == log.y[:, 3:8] || error("simulation mismatch")
    # For the live decision, only rows 1:6 have been delivered.
    point = forecast(direct, stand(0; n = 6); horizon = 2)
    point.status == :ok && point.target == 8 || error("unavailable target")
    isapprox(point.values, log.y[:, 8]; atol = 1.0e-10, rtol = 0) || error("direct forecast mismatch")
    return (; run, point)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("give export or check and a directory")
    action, dir = ARGS
    if action == "export"
        produce(dir)
        println("Wrote recursive.toml and direct.toml in ", dir)
    elseif action == "check"
        r = check(dir)
        println("Conditional simulation used the recorded inputs from row 1 through row 6.")
        println("Direct forecast from row 6 to row 8 (0.50 s ahead)")
        for (name, value, unit) in zip(r.run.ynames, r.point.values, r.run.yunits)
            println(name, " = ", round(value; digits = 5), " ", unit)
        end
    else
        error("choose export or check")
    end
end

end
