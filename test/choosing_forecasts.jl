module ChoosingForecastChecks

using NonlinearIdentification, Test
include(joinpath(@__DIR__, "..", "examples", "choosing_forecasts.jl"))
const C = ChoosingForecasts

@testset "Choosing forecasts" begin
    s = C.study()
    d, o, h = s.d, s.o, 2
    k = o + h
    @testset "An exact quadratic and the model coordinates" begin
        @test all(t -> t.y[1,2:end] == t.u[1,1:end-1].^2, s.dev)
        @test s.raw.chosen === :square && s.scaled.chosen === :line
        @test s.raw.summary[1].loss < 1e-12
        @test s.scaled.summary[1].loss > 8
        @test s.raw.summary[2].loss ≈ s.scaled.summary[2].loss
        # Independently solve the shifted regression using physical units.
        u = vcat((t.u[1,1:end-2] for t in s.dev)...)
        y = vcat((t.y[1,3:end] for t in s.dev)...)
        b = hcat(ones(length(u)), u, u.^2) \ y
        @test s.p.direct.values[1,k] ≈ sum(b .* [1,4,16])
        full = (poly=NARX([constant(), U(1), U(1)^2]),)
        for preprocessing in (:none, :standardize)
            c = compare_direct(full, s.dev; horizon=1, preprocess=preprocessing)
            @test only(c.summary).loss < 1e-12
            @test predict(c.model,d).values[1,2:end] ≈ d.y[1,2:end]
        end
        # The two interfaces have different defaults. Matching the keyword
        # gives the same development comparison whatever the test targets.
        low = compare_direct(s.candidates, s.dev; horizon=1)
        high = assess_direct(s.candidates, [s.dev; d]; horizon=1, holdout=d.id)
        @test isnothing(fitdirect(full.poly, s.dev; horizon=1).scaling)
        @test low.preprocess === :none && low.summary == s.raw.summary
        @test high.comparison.preprocess === :standardize
        @test high.comparison.summary == s.scaled.summary
        @test high.status === :scored && only(high.scores).unit == "W"
        altered = deepcopy(d)
        altered.y .+= 1000
        altered.u .-= 100
        for c in (s.raw, s.scaled)
            a = assess_direct(s.candidates, [s.dev; altered]; horizon=1, holdout=d.id,
                              preprocess=c.preprocess)
            @test a.comparison.summary == c.summary
            @test equation(a.comparison.model) == equation(c.model)
            @test only(a.scores).rmse > 100
        end
        transform = fit_scaling(s.dev)
        z = standardize(transform,d)
        @test z.timestamps == d.timestamps && z.availability == [:measured]
        @test z.u ≈ (d.u .- 3) ./ sqrt(2)
        @test unstandardize(transform,z).y ≈ d.y
        @test_throws ArgumentError predict(s.direct,z)
    end

    @testset "One origin, four information sets" begin
        @test (d.timestamps[o],d.timestamps[k]) == (1.25,1.75)
        @test (d.u[1,o],d.u[1,o+1],d.y[1,k]) == (4,5,25)
        @test only(input_requirements(s.recursive; horizon=h)).leads == [1]
        @test only(input_requirements(s.direct)).lags == [2]
        @test isempty(only(input_requirements(s.direct)).leads)
        @test s.p.replay.values[1,k] ≈ 25
        @test s.q.replay.values[1,k] ≈ 4
        @test s.p.scheduled.values[1,k] ≈ 9
        @test s.p.estimated.values[1,k] ≈ 16
        for name in (:scheduled, :estimated, :direct)
            @test s.p[name].values[1,k] == s.q[name].values[1,k]
        end
        for (name,mode,evidence,source,lead) in ((:replay,:replay,:record,:measured,1),
                (:scheduled,:forecast,:plan,:scheduled,1), (:estimated,:forecast,:plan,:forecast,1),
                (:direct,:forecast,:record,:measured,0))
            p = s.p[name]
            @test (p.mode,p.evidence,p.availability,p.input_leads) == (mode,evidence,[source],[lead])
            @test (:measured_inputs in p.warnings) == (name === :replay)
            @test p.yunits == ["W"] && p.ynames == ["power"]
            @test findall(p.valid) == collect(3:8) && p.timestamps == d.timestamps
        end
        # End the supplied observation history immediately at the decision.
        seen = C.cycle(2; n=o)
        path = forecast(s.recursive, seen, s.command; horizon=h)
        @test findall(path.valid) == [7,8] && path.values[1,7:8] ≈ [16,9]
        @test_throws ArgumentError forecast(s.recursive, seen; horizon=h)
        point = forecast(s.direct, seen)
        @test (point.origin,point.target,point.status) == (o,k,:ok)
        @test only(point.values) ≈ s.p.direct.values[1,k]
        @test_throws ArgumentError forecast(s.direct, seen; horizon=1)
        # Compare only aligned rows, and keep the different access assumptions.
        rows = scorecard((direct=s.direct, rolling=s.recursive), d; horizons=h, plans=s.command)
        @test length(rows) == 3
        @test all(r -> (r.first_target,r.last_target,r.unit) == (3,8,"W"),rows)
        @test Set((r.evaluation,r.mode,r.evidence,only(r.input_leads)) for r in rows) ==
              Set([(:direct,:forecast,:record,0), (:prediction,:replay,:record,1),
                   (:prediction,:forecast,:plan,1)])
    end

    @testset "Issue time and channel contract" begin
        function issued(at; tol=0., unit="V", value=2.)
            InputPlan([(origin=o, issued_at=at, values=[value])],d.Ts; id=d.id,
                      source=:scheduled, unames="voltage", uunits=unit, clock_tolerance=tol)
        end
        rolling(plan) = predict(s.recursive,d; horizon=h, first_origin=o, plan)
        t = d.timestamps[o]
        @test rolling(issued(t)).values[1,k] ≈ 4
        @test_throws ArgumentError rolling(issued(t; unit="mV"))
        @test_throws ArgumentError rolling(issued(t; value=missing))
        @test_throws ArgumentError rolling(issued(nextfloat(t)))
        late = rolling(issued(nextfloat(t); tol=eps(t)))
        @test late.lateness == late.clock_tolerance == eps(t) && :late_inputs in late.warnings
        @test findall(late.valid) == [k]
        failed = predict(s.recursive,d; horizon=h, first_origin=o, plan=s.command, limit=10)
        @test (failed.first_invalid,failed.failed_step,failed.status) == (k,o+1,:diverged)
        @test !failed.valid[k] && isinf(only(metrics(failed,d)).rmse)
    end
    io = IOBuffer()
    C.main(io)
    output = String(take!(io))
    @test occursin("1.25 s",output) && occursin("1.75 s",output) && occursin("Power (W)",output)
end

end
