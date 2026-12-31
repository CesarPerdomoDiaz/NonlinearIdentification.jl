# Run the usual calls once while Julia installs the package. PrecompileTools stores the methods that they
# compile, which saves every new session half a minute at the price of two to three minutes at the installation.
# Cover Float64 records only. The signals are synthetic, and nothing here may
# print, write a file, draw a random number or change a setting.
using PrecompileTools: @compile_workload

function _tutorial_path()
    u = sin.((1:60) ./ 5)
    y = zeros(60)
    for k in 2:60
        y[k] = 0.7y[k - 1] + 0.4u[k - 1] + 0.1u[k - 1]^2 + 0.01cos(1.7k)
    end
    train = Experiment(y[1:40], u[1:40], 0.1; id = "train")
    test = Experiment(
        y[41:60], u[41:60], 0.1; id = "test", ynames = ["y1"], yunits = [""],
        unames = ["u1"], uunits = [""], availability = :measured
    )
    terms = NARX([constant(), Y(1), U(1), U(1)^2])
    lags = NARX(ylags = 1:2, ulags = 1:3, basis = PolynomialBasis(2))
    design_report(terms, train)
    fit(NARX([Y(1), basis(:wave, sin, U(1))]), train)
    # The solver compiles once for plain lags and once for products and functions.
    linear = NARX([constant(), Y(1), U(1)])
    fit(linear, train)
    fit(linear, train, FROLS(max_terms = 2))
    hold = Model(NARX([Y(1)]), train, [1.0])
    full = fit(terms, train)
    m = fit(lags, train, FROLS(max_terms = 2))
    selectionpath(m)
    input_requirements(m; horizon = 2)
    metrics(predict(m, test), test)
    predict(m, test; horizon = 2)
    p = simulate(m, test.u; history = prefix(test, m.warmup))
    metrics(p, test)
    plan = InputPlan(test.u, test.Ts; id = test.id, issued_at = -Inf)
    predict(m, test; horizon = 2, plan)
    scorecard(m, test)
    scorecard((; hold, full), test; horizons = [1, 2], plans = plan)
    choices = [(terms, LeastSquares()), (lags, FROLS(max_terms = 2))]
    tune(choices, [train, test]; refit = true)
    tune(choices, train; split = :chronological, cutoffs = [20, 30])
    equation(m)
    # A noisy sensor. The errors look random, but they are the same at every installation.
    noisy = Experiment(y .+ [0.05sin(k^2) for k in 1:60], u, 0.1; id = "noisy")
    noise = fit(NARX([constant(), Y(1), U(1), U(1)^2, E(1)]), noisy, ELS())
    chosen = fit(NARX(ylags = 1:1, ulags = 1:1, elags = 1:1), noisy, ELS(selector = FROLS(max_terms = 2)))
    refined = refine(full, train)
    state = OnlineQR(terms, train)
    push!(state, train)
    push!(state, 0.1, 0.2)
    fit(state)
    errors = ols_uncertainty(terms, train)
    memory = Volterra(ulags = 1:6)
    series = fit(memory, train)
    metrics(simulate(series, test), test)
    kernel(series, 1)
    kernel(series, 2)
    # A curve needs a longer recording.
    v = [sin(k^2) for k in 1:160]
    bent = fit(Blocks(ulags = 1:6, curve = :before), Experiment([0.0; tanh.(v[1:159])] .+ [0.01cos(3k^2) for k in 1:160], v, 0.1))
    simulate(bent, v')
    for x in (train, terms, lags, m, p, plan, noise, chosen, refined, state, errors, memory, series, bent, curve(bent))
        sprint(show, MIME"text/plain"(), x; context = :limit => true)
    end
    return nothing
end

# A defect in the path costs start-up time. It must never stop the package
# from loading. The test suite runs the same path and reports the error.
function _run_quietly(path)
    return try
        path()
    catch err
        err isa InterruptException && rethrow()
        @debug "Precompilation of the tutorial path stopped" exception = err
        nothing
    end
end

# Called this way, Julia compiles the path only when it stores the result, and not when somebody loads the package without a cache.
@compile_workload Base.invokelatest(_run_quietly, _tutorial_path)
