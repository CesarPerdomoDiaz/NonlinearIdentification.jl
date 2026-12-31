using NonlinearIdentification, Test

@testset "Displays fit on a few lines" begin
    long(x) = sprint(show, MIME"text/plain"(), x; context=:limit => true)
    fits(s) = length(split(s, '\n')) <= 5 && length(s) <= 400
    n = 1500
    t = 0:n-1
    y = [20 .+ sin.(t ./ 50)'; 1.0 .+ cos.(t ./ 50)']
    u = [sin.(t ./ 7)'; cos.(t ./ 9)']
    d = Experiment(y, u, 1.5; id="rig 7", ynames=["temp", "pressure"], unames=["valve", "heater"],
                   yunits=["degC", "bar"], uunits=["%", ""], availability=[:scheduled, :measured])
    h = prefix(d, 4)
    spec = NARX([[Y(1,1), U(1,1)], [Y(1,2), U(0,2), U(2,2)^2]]; contemporaneous=[2])
    dictionary = NARX(ylags=1:2, ulags=[1:3, 2:4], basis=PolynomialBasis(3))
    online = OnlineQR(spec, d; forgetting=0.99)
    push!(online, d)
    z = fit_scaling(d)
    # The facts that identify each object.
    for (x, facts) in [
            d => ["Experiment", "rig 7", "1500 samples", "1.5 s", "temp [degC]", "pressure [bar]",
                  "valve [%]", "scheduled", "heater", "measured"],
            h => ["History", "rig 7", "4 samples", "1.5 s", "temp [degC]", "valve [%]"],
            spec => ["NARX", "2 equations", "warmup 2", "y1[k-1], u1[k-1]", "u2[k]", "lag zero", "2"],
            dictionary => ["NARX", "degree 3", "1, 2", "[1, 2, 3], [2, 3, 4]", "warmup 4"],
            online => ["OnlineQR", "1498 rows", "0.99", "1500 samples", "temp [degC]", "valve [%]"],
            z => ["ChannelScaling", "temp [degC]", "center 20.", "scale", "heater"]]
        text = long(x)
        @test fits(text)
        @test all(f -> occursin(f, text), facts)
        @test !endswith(text, '\n') && !occursin(r"[ \t]\n", text)
    end
    # Long records, many channels and long names stay within the same limits.
    name(i) = "a very long channel name with number $i that nobody abbreviated in the logger export"
    for (ny, nu) in [(1, 0), (1, 1), (1, 40), (30, 30)], T in (Float32, Float64, BigFloat), names in (name, string)
        w = Experiment(rand(T, ny, 90) .+ (1:ny), rand(T, nu, 90), 1/3; id=name(0),
                       ynames=names.(1:ny), unames=names.(101:100+nu), yunits=fill("some long unit/s^2", ny))
        s = NARX([[Y(1,i), (U(4,j) for j in 1:nu)...] for i in 1:ny]; contemporaneous=1:nu)
        poly = NARX(ylags=fill(1:9, ny), ulags=fill(1:9, max(nu,1)), basis=PolynomialBasis(2; allowed=a -> true),
                    contemporaneous=1:nu)
        @test all(x -> fits(long(x)), Any[w, prefix(w, 5), s, poly, fit_scaling(w)])
        T === Float64 && @test fits(long(OnlineQR(NARX([Y(1,i) for i in 1:1]), w)))
    end
    wrapped = NARX([basis(:a_function_with_a_rather_long_name, x -> x, U(1)*Y(k)^4) for k in 1:30])
    @test fits(long(wrapped))
    @test fits(long(Experiment([1.0], nothing, 1; id="x\ny")))

    # A standardized model names its channels in physical terms, so it says how to read them.
    note = "In standardized channels, z = (x - center) / scale"
    raw, scaled = (fitdirect(NARX([constant(), Y(1), U(1)]), w; horizon=2, preprocess=p)
                   for w in [Experiment(300 .+ sin.(t ./ 5), cos.(t ./ 3), 1.0; ynames=["T"], yunits=["K"])], p in (:none, :standardize))
    for form in (sprint(show, scaled), "$scaled")
        @test count(note, form) == 1 && occursin("T [K] center 300.0 scale", form) && occursin("equation(m)", form)
    end
    @test count(lowercasefirst(note), long(scaled)) == 1 && occursin("T [K] center 300.0 scale", long(scaled))
    @test !occursin("standardized", long(raw)) && !occursin("center", long(raw))

    # Rounded numbers for reading. The model keeps all digits.
    short = Model(NARX([Y(1), U(1), constant()]), Experiment(zeros(3), zeros(3), 1.0), [0.123456, -98765.4321, 2.0])
    @test equation(short; sigdigits=3) == "y1[k] = 0.123 * y1[k-1] - 98800.0 * u1[k-1] + 2.0"
    @test equation(short) == "y1[k] = 0.123456 * y1[k-1] - 98765.4321 * u1[k-1] + 2.0"
    @test occursin("center [300.0]", equation(scaled; sigdigits=3)) && length(equation(scaled; sigdigits=3)) < length(equation(scaled))
    @test equation(raw; sigdigits=2) == equation(raw.model; sigdigits=2) != equation(raw)
    @test occursin(lowercasefirst(note), long(scaled.model)) && !occursin("standardized", long(raw.model))

    # Inside collections and in string interpolation Julia uses the
    # two-argument form. It still prints the constructor call.
    @test startswith(sprint(show, d), "Experiment{Float64}(") && startswith(sprint(show, h), "History{Float64}(")
    @test startswith(sprint(show, spec), "NARX(") && startswith(sprint(show, z), "ChannelScaling(")
    @test Meta.parse(sprint(show, d)) isa Expr
end

@testset "Compact views of long results" begin
    ds = [Experiment(cumsum(sin.((1:80) .* i)), cos.((1:80) .* i), 0.1; id="run $i") for i in 1:3]
    s = NARX([Y(1), U(1)])
    cv = tune([(NARX([Y(1)]), LeastSquares()), (s, LeastSquares())], ds; objective=:prediction)
    rows = scorecard(["short" => fit(NARX([Y(1)]), ds), "full" => fit(s, ds)], ds)
    # The idioms from the docstrings of tune and scorecard.
    shown = [(i, round(h.loss; sigdigits=3), h.estimator_warnings) for (i, h) in enumerate(cv.history)]
    text = sprint(show, MIME"text/plain"(), shown; context=:limit => true)
    @test length(split(text, '\n')) == 3 && maximum(length, split(text, '\n')) <= 80
    shown = [(r.model, r.trial, r.evaluation, r.horizon, round(r.rmse; sigdigits=3), r.status) for r in rows]
    text = sprint(show, MIME"text/plain"(), shown; context=:limit => true)
    @test length(split(text, '\n')) == length(rows) + 1 && maximum(length, split(text, '\n')[2:end]) <= 100
    docstring(name) = join((only(d.text) for d in values(Docs.meta(NonlinearIdentification)[
        Docs.Binding(NonlinearIdentification, name)].docs)), '\n')
    for (name, line) in ((:tune, "[(i, round(h.loss; sigdigits=3), h.estimator_warnings) for (i, h) in enumerate(cv.history)]"),
                         (:scorecard, "[(r.model, r.trial, r.evaluation, r.horizon, round(r.rmse; sigdigits=3), r.status) for r in rows]"))
        @test occursin(line, docstring(name))
    end
end
