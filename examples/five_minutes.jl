# Two synthetic bench runs with different command frequencies.
module FiveMinutes
using NonlinearIdentification

function bench(id, ω, phase)
    t = 0:239
    u = @. 0.8sin(ω*t + phase) + 0.45cos(0.31t)
    y = zeros(length(t))
    for k in 2:length(t)
        y[k] = 0.78y[k-1] + 0.4u[k-1] + 0.25u[k-1]^2 + 0.02sin(1.7k)
    end
    Experiment(y,u,0.1; id, ynames=["pressure"], yunits=["kPa"],
               unames=["drive"], uunits=["V"], availability=:scheduled)
end

function study()
    train = bench("fit", 0.12, 0.0)
    test = bench("check", 0.17, 0.7)
    affine = NARX([constant(), Y(1), U(1)])
    curved = NARX([constant(), Y(1), U(1), U(1)^2])
    report = design_report(curved, train)
    models = (hold=fitted(NARX([Y(1)]),train,[1.0]),
              affine=fit(affine,train),
              quadratic=fit(curved,train))
    plan = InputPlan(test.u,test.Ts; id=test.id,issued_at=-Inf,
                     unames=test.unames,uunits=test.uunits)
    rows = scorecard(models,test; horizons=[1,5], plans=plan)
    (;train,test,models,report,plan,rows)
end

function show_results()
    r = study()
    println(equation(r.models.quadratic))
    println("model         h=1       h=5       free    (RMSE in kPa)")
    for name in keys(r.models)
        # Show issued forecasts and free simulation. Replay rows remain
        # in the scorecard so the matching information can be checked.
        selected = [s for s in r.rows if s.model == string(name) &&
                    (s.mode == :forecast || s.evaluation == :simulation)]
        all(s -> s.status == :ok && s.nfinite == s.n, selected) ||
            error("incomplete prediction")
        println(rpad(name,12),join(lpad(round(x.rmse;digits=5),9) for x in selected))
    end
end
end

abspath(PROGRAM_FILE) == @__FILE__() && FiveMinutes.show_results()
