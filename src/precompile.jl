# Julia stores compiled methods while it writes the package image. Running the
# tutorials once at that moment saves every new session half a minute, at the price
# of one to two minutes when the package is installed or changed.
# Cover Float64 records only. The signals are synthetic, and nothing here may
# print, write a file, draw a random number or change a setting.
function _tutorial_path()
    u = sin.((1:60) ./ 5)
    y = zeros(60)
    for k in 2:60
        y[k] = 0.7y[k-1] + 0.4u[k-1] + 0.1u[k-1]^2 + 0.01cos(1.7k)
    end
    train = Experiment(y[1:40], u[1:40], 0.1; id="train")
    test = Experiment(y[41:60], u[41:60], 0.1; id="test", ynames=["y1"], yunits=[""],
                      unames=["u1"], uunits=[""], availability=:measured)
    terms = NARX([constant(), Y(1), U(1), U(1)^2])
    lags = NARX(ylags=1:2, ulags=1:3, basis=PolynomialBasis(2))
    design_report(terms, train)
    fit(NARX([Y(1), basis(:wave, sin, U(1))]), train)
    # The solver compiles once for plain lags and once for products and functions.
    linear = NARX([constant(), Y(1), U(1)])
    fit(linear, train)
    fit(linear, train, FROLS(max_terms=2))
    hold = fitted(NARX([Y(1)]), train, [1.0])
    full = fit(terms, train)
    m = fit(lags, train, FROLS(max_terms=2))
    selectionpath(m)
    input_requirements(m; horizon=2)
    metrics(predict(m, test), test)
    predict(m, test; horizon=2)
    p = simulate(m, test.u; history=prefix(test, m.warmup))
    metrics(p, test)
    plan = InputPlan(test.u, test.Ts; id=test.id, issued_at=-Inf)
    predict(m, test; horizon=2, plan)
    scorecard(m, test)
    scorecard((; hold, full), test; horizons=[1, 2], plans=plan)
    choices = [(terms, LeastSquares()), (lags, FROLS(max_terms=2))]
    tune(choices, [train, test]; refit=true)
    tune(choices, train; split=:chronological, cutoffs=[20, 30])
    equation(m)
    for x in (train, NARX([Y(1), U(1)]), m, p, plan)
        sprint(show, MIME"text/plain"(), x; context=:limit => true)
    end
    nothing
end

# A defect in the path costs start-up time. It must never stop the package
# from loading. The test suite runs the same path and reports the error.
function _run_quietly(path)
    try
        path()
    catch err
        err isa InterruptException && rethrow()
        @debug "Precompilation of the tutorial path stopped" exception=err
        nothing
    end
end

# Keep this call in its own function. As part of the statement below, it made
# Julia compile that statement and with it the whole path, which cost about
# 20 s whenever the source was loaded without a cache.
_writing_image() = ccall(:jl_generating_output, Cint, ()) == 1

# Store also the methods of Base that the path reaches by a call resolved at run time. Without the mark, which PrecompileTools
# sets too, the first `FROLS` fit of a session compiles for half a second. It is no public part of Julia, so do without it if it is missing.
_marking(on) = on ? ccall(:jl_tag_newly_inferred_enable, Cvoid, ()) : ccall(:jl_tag_newly_inferred_disable, Cvoid, ())
if _writing_image()
    _run_quietly(() -> _marking(true))
    _run_quietly(_tutorial_path)
    _run_quietly(() -> _marking(false))
end
