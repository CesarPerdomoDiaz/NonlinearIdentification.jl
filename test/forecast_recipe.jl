using Test, RecipesBase, NonlinearIdentification

@testset "Prediction recipe clocks, visibility and input information" begin
    draw(p, d) = RecipesBase.apply_recipe(Dict{Symbol, Any}(), p, d)
    label(p, d) = draw(p, d)[2].plotattributes[:label]
    d = Experiment(
        collect(1.0:6.0), collect(1.0:6.0), 1.0; id = "run", ynames = ["travel"], yunits = ["mm"],
        unames = ["drive"], uunits = ["V"], timestamps = [10.0, 11.0, 12.0625, 13.0625, 14.0, 15.0], atol = 0.0625
    )
    m = Model(NARX([U(1)]), d, [1.0])
    s = simulate(m, d.u; history = prefix(d, 1))
    seen, sim = draw(s, d)
    @test seen.args[1] == d.timestamps && seen.args[1][3] == 12.0625
    @test sim.args[1] == s.timestamps && sim.args[1][3] == 12.0
    @test sim.plotattributes[:xguide] == "Time (s)"
    @test sim.plotattributes[:yguide] == "travel (mm)"
    @test sim.plotattributes[:label] == "free run" && !haskey(sim.plotattributes, :title)
    seen.args[1][3] = 100.0
    @test d.timestamps[3] == 12.0625
    late = deepcopy(s)
    late.timestamps[3] += 0.5
    @test_throws ArgumentError draw(late, d)

    p = predict(m, d; horizon = 3, limit = 1.5)
    @test p.first_invalid == 4 && p.failed_step == 3
    lines = draw(p, d)
    @test length(lines) == 3 && all(isnan, lines[2].args[2])
    mark = lines[3]
    @test mark.plotattributes[:seriestype] == :scatter
    @test mark.plotattributes[:markershape] == :xcross
    @test occursin("target 4", mark.plotattributes[:label])
    @test occursin("step 3", mark.plotattributes[:label])
    @test mark.args == ([d.timestamps[4]], [d.y[1, 4]])
    @test lines[2].plotattributes[:label] == "3 steps ahead, recorded inputs"
    p.values[1, 5:end] .= 77.0
    p.valid[5:end] .= true
    @test all(isnan, draw(p, d)[2].args[2])

    q = predict(m, d)
    q.values[1, 1] = 11.0
    q.valid[1] = true
    q.valid[3] = false
    q.values[1, 5] = Inf
    plotted = draw(q, d)[2]
    @test isequal(plotted.args[2], [NaN, 1.0, NaN, 3.0, NaN, 5.0])
    @test plotted.plotattributes[:markershape] == :circle
    @test q.values[1, 1] == 11.0 && q.values[1, 3] == 2.0 && q.values[1, 5] == Inf
    @test plotted.plotattributes[:label] == "1 step ahead"
    direct = fitdirect(NARX([U(1)]), d; horizon = 2)
    point = predict(direct, d; first_origin = 4)
    one = draw(point, d)[2]
    @test one.plotattributes[:markershape] == :circle
    @test findall(isfinite, one.args[2]) == [6]
    @test one.plotattributes[:label] == "2 steps ahead"
    custom = RecipesBase.apply_recipe(Dict{Symbol, Any}(:title => "Demo", :xguide => "Seconds"), point, d)
    @test all(s -> s.plotattributes[:title] == "Demo" && s.plotattributes[:xguide] == "Seconds", custom)
    for source in (:scheduled, :forecast)
        plan = InputPlan(
            d.u, d.Ts; id = d.id, issued_at = 10.01, clock_tolerance = 0.02,
            source, unames = d.unames, uunits = d.uunits
        )
        forecasted = predict(m, d; horizon = 2, plan)
        @test label(forecasted, d) == "2 steps ahead, planned inputs (late within tolerance)"
    end

    # An intermediate failure invalidates the target for both outputs.
    multi = Experiment(
        [1.0 2.0 3.0 4.0; 4.0 3.0 2.0 1.0], ones(4), 0.25; id = "two",
        ynames = (:travel, :speed), yunits = ("mm", "mm/s")
    )
    two = Model(NARX([[Y(1, 1)], [Y(1, 2)]]), multi, [[1.0], [2.0]])
    bad = predict(two, multi; horizon = 2, limit = 5.0)
    panels = draw(bad, multi)
    @test [x.plotattributes[:subplot] for x in panels] == [1, 1, 1, 2, 2, 2]
    @test [x.plotattributes[:yguide] for x in panels] == repeat(["travel (mm)", "speed (mm/s)"]; inner = 3)
    @test panels[3].args == ([0.5], [3.0])
    @test panels[6].args == ([0.5], [2.0])

    # A live forecast has a nominal future clock. The measured comparison
    # can have sub-sample jitter on those same rows.
    seen = Experiment(
        d.y[:, 1:2], d.u[:, 1:2], d.Ts; id = d.id, timestamps = d.timestamps[1:2],
        ynames = d.ynames, yunits = d.yunits, unames = d.unames, uunits = d.uunits
    )
    plan = InputPlan(
        [(origin = 2, issued_at = 11.0, values = [7.0, 8.0, 9.0])], d.Ts;
        id = d.id, source = :scheduled, unames = d.unames, uunits = d.uunits
    )
    path = forecast(m, seen, plan; horizon = 4)
    measured, predicted = draw(path, d)
    @test measured.args[1] == d.timestamps
    @test predicted.args[1] == collect(10.0:15.0)
    @test isequal(predicted.args[2], [NaN, NaN, 2.0, 7.0, 8.0, 9.0])
    @test predicted.plotattributes[:label] == "forecast, planned inputs"
    failure = forecast(m, seen, plan; horizon = 4, limit = 6.0)
    measured, predicted, marker = draw(failure, d)
    @test predicted.plotattributes[:markershape] == :circle
    @test isequal(predicted.args[2], [NaN, NaN, 2.0, NaN, NaN, NaN])
    @test marker.args == ([13.0625], [4.0])
    @test occursin("measured value", marker.plotattributes[:label])
    @test !occursin("failed at step", marker.plotattributes[:label])

    # Describe only the channels read beyond each origin.
    v = Experiment(zeros(5), ones(2, 5), 0.25; id = "rig", unames = ["command", "load"])
    mixed = InputPlan(
        v.u, v.Ts; id = v.id, issued_at = -Inf, unames = v.unames,
        source = [:scheduled, :forecast]
    )
    readone = Model(NARX([U(1, 1), U(2, 2)]), v, [1.0, 1.0])
    readboth = Model(NARX([U(1, 1), U(1, 2)]), v, [1.0, 1.0])
    @test label(predict(readone, v; horizon = 2, plan = mixed), v) == label(predict(readboth, v; horizon = 2, plan = mixed), v) == "2 steps ahead, planned inputs"
    @test label(predict(readone, v; horizon = 2), v) == "2 steps ahead, recorded inputs"
end
