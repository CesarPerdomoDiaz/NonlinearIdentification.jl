# From the project root: julia --project=. examples/saturation.jl
using NonlinearIdentification

function saturation_demo()
    saturate(p, past, drive) = p[1]*past + p[2]*tanh(p[3]*drive)
    truth = (0.39, 1.4, 1.13)
    # Each recording starts in a different state. Keep the measurement error
    # out of the state recurrence and the true state out of the estimator.
    records = map(1:3) do run
        u = [1.8*sin(k/9 + run) + 0.6*cos(k/4) + 0.1*sin(2.1*k) for k in 1:230]
        x = zeros(length(u))
        x[1:2] .= 0.2*run
        for k in 3:length(x)
            x[k] = saturate(truth, x[k-1], u[k-2])
        end
        y = x + [0.06*cos(2.8*k + run) for k in eachindex(x)]
        Experiment(y, u, 0.05; id="trial$run")
    end
    training, test = records[1:2], records[3]
    spec = ParametricMap(:saturate, saturate, [Y(1), U(2)])
    box = (lower=[0.0, 0.5, 0.4], upper=[0.8, 2.0, 2.0])
    prediction = fitmap(spec, training, [0.2, 1.0, 0.8]; box..., starts=3, seed=571820)
    # Use the first fit to initialize free-run training. The test trace stays
    # outside both optimizations. Simulations see only two measured outputs.
    simulation = fitmap(spec, training, prediction.parameters; box..., objective=:simulation)
    println("Generating parameters ", truth)
    scores = map((prediction, simulation)) do result
        m = result.model
        println(result.objective, " | parameters ", result.parameters, " | stop ", result.reason)
        println("  Training MSE ", result.loss, " | converged ", result.converged)
        one = sqrt(model_loss(m, test))
        println("  Test one-step RMSE ", one)
        path = simulate(m, test.u; history=prefix(test, m.warmup))
        free = only(metrics(path, test)).rmse
        println("  Test free-run RMSE ", free, " | ", path.status)
        (; one, free)
    end
    (; prediction, simulation, scores)
end

saturation_demo()
