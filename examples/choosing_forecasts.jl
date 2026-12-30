# Run from the package root with julia --project=. examples/choosing_forecasts.jl
module ChoosingForecasts

using NonlinearIdentification

# A 1 Ω load and a power meter delayed by one sample. The drive starts
# before the logger, so even y[1] comes from an earlier voltage.
function cycle(phase; n=30)
    voltage(k) = 1.0 + mod(k - 1 - phase, 5)
    Experiment(voltage.(0:n-1).^2, voltage.(1:n), 0.25; id="cycle$(phase+1)",
               ynames="power", yunits="W", unames="voltage", uunits="V",
               availability=:measured)
end

function inputs(d, source)
    # The next command is 3 V. An alternative estimate holds the current
    # measurement. Neither scenario gets to read the next measured voltage.
    issues = [(origin=o, issued_at=d.timestamps[o],
               values=[source === :scheduled ? 3.0 : d.u[1,o]]) for o in 1:length(d)-2]
    InputPlan(issues, d.Ts; id=d.id, unames=d.unames, uunits=d.uunits, source)
end

function backtest(d, recursive, direct, command, estimate)
    (; replay=predict(recursive, d; horizon=2),
       scheduled=predict(recursive, d; horizon=2, plan=command),
       estimated=predict(recursive, d; horizon=2, plan=estimate),
       direct=predict(direct, d))
end

function study()
    dev = cycle.(0:1)
    candidates = (square=NARX([U(1)^2]), line=NARX([constant(), U(1)]))
    raw = compare_direct(candidates, dev; horizon=1, preprocess=:none)
    scaled = compare_direct(candidates, dev; horizon=1, preprocess=:standardize)

    # Now fix two distinct two-step procedures for the information check.
    recursive = fit(candidates.square, dev)
    direct = fitdirect(NARX([constant(), U(1), U(1)^2]), dev;
                       horizon=2, preprocess=:standardize)
    d = cycle(2; n=8)
    command, estimate = inputs(d, :scheduled), inputs(d, :forecast)
    p = backtest(d, recursive, direct, command, estimate)
    o = 6
    changed = deepcopy(d)
    changed.u[1,o+1:end] .= 2.0
    changed.y[1,o+1:end] .= 4.0
    q = backtest(changed, recursive, direct, command, estimate)
    (; dev, candidates, raw, scaled, recursive, direct, d, command, estimate, o, p, q)
end

function main(io=stdout)
    s = study()
    for c in (s.raw, s.scaled)
        println(io, "One-step choice ($(c.preprocess)) = $(c.chosen)")
        for r in c.summary
            println(io, "  $(r.name)  $(round(r.loss; digits=4)) W mean validation RMSE")
        end
    end
    o, k = s.o, s.o + 2
    println(io, "Origin $o ($(s.d.timestamps[o]) s) → target $k ($(s.d.timestamps[k]) s)")
    println(io, "Power (W) before and after changing the future log with plans fixed")
    for (name, p) in pairs(s.p)
        q = s.q[name]
        value(a) = a.valid[k] ? round(a.values[1,k]; digits=4) : missing
        println(io, "  $name  $(value(p)) → $(value(q))  mode=$(p.mode)  ",
                "evidence=$(p.evidence)  voltage=$(only(p.availability))  lead=$(only(p.input_leads))")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

end
