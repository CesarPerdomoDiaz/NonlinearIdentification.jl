# What did the forecast know? Run from the package root with
#   julia --project=. examples/forecast_information.jl
# One fitted equation is scored on the same origins with two kinds of input
# information. The data are synthetic and dimensionless.
module ForecastInformation
using NonlinearIdentification, Random, Printf

function trial(seed, n, id)
    rng = Xoshiro(seed)
    u = randn(rng, n)
    y = zeros(n)
    for k in 3:n
        y[k] = 0.55y[k-1] + 0.6u[k-1] + 0.25u[k-2]^2 + 0.1randn(rng)
    end
    Experiment(y, u, 0.1; id, availability=:measured)
end

# Issue a plan at each origin that holds the last measured input constant.
# This is an assumption made by the user. The package never makes it for you.
function hold_last_input(d, origins, leads)
    issues = [(origin=o, issued_at=d.timestamps[o], values=fill(d.u[1,o], leads))
              for o in origins]
    InputPlan(issues, d.Ts; id=d.id, unames=d.unames, uunits=d.uunits)
end

function study(; horizons=1:10)
    train, test = trial(73, 320, "train"), trial(833, 260, "test")
    model = fit(NARX([Y(1), U(1), U(2)^2]), train, LeastSquares())
    println(equation(model))
    far = maximum(horizons)
    need = only(input_requirements(model; horizon=far))
    println("A $far-step forecast reads ", need.name, " up to ", need.max_lead,
            " samples after the origin.")

    plan = hold_last_input(test, model.warmup:length(test)-1, need.max_lead)
    rows = scorecard(model, test; horizons, align=:origins, plans=plan)
    println("\nRMSE over the same ", first(rows).n, " origins")
    println("steps   recorded inputs   last input held")
    for h in horizons
        replay, held = filter(r -> r.horizon == h, rows)
        @printf("%5d   %15.4f   %15.4f\n", h, replay.rmse, held.rmse)
    end
    return (; model, test, plan, rows)
end
end

abspath(PROGRAM_FILE) == @__FILE__() && ForecastInformation.study()
