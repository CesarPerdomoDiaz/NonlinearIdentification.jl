# Run with julia --project=. test/bool_time.jl or include from a Test driver.
using Test
using NonlinearIdentification

@testset "Forecast time indices and delivery clocks" begin
    u = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    d = Experiment([0.0;u[1:(end - 1)]], u, 4; id = "binary-clock")
    rec = Model(NARX([U(1)]), d, [1.0])
    now = Model(NARX([U(0)]; contemporaneous = [1]), d, [1.0])
    direct = fitdirect(NARX([U(1)]), d; horizon = 1)
    two = fitdirect(NARX([U(1)]), d; horizon = 2)
    fixed = InputPlan(u, 4; id = d.id, issued_at = -Inf)
    extra = InputPlan([u;64.0], 4; id = d.id, issued_at = -Inf)
    base = Experiment([2.0], nothing, 4)
    autonomous = Model(NARX([constant()]), base, [2.0])

    @testset "Reject both flags before conversion or equality" begin
        for b in (true, false)
            @test_throws ArgumentError input_requirements(rec; horizon = b)
            @test_throws ArgumentError forecast(rec, d; horizon = b)
            @test_throws ArgumentError forecast(now, d, extra; horizon = b)
            @test_throws ArgumentError predict(rec, d; horizon = b)
            @test_throws ArgumentError predict(now, d; horizon = b, plan = fixed)
            # Even without a plan, first_origin == warmup would accept true/false.
            @test_throws ArgumentError predict(b ? rec : now, d; first_origin = b)
            @test_throws ArgumentError predict(now, d; first_origin = b, plan = fixed)
            @test_throws ArgumentError predict(direct, d; first_origin = b)
            @test_throws ArgumentError forecast(two, d; origin = b)
            @test_throws ArgumentError input_requirements(direct; horizon = b)
            @test_throws ArgumentError predict(direct, d; horizon = b)
            @test_throws ArgumentError forecast(direct, d; horizon = b)
            @test_throws ArgumentError forecast(direct, d.y, d.u; horizon = b)
            @test_throws ArgumentError forecast(direct, d; output_age = b)
            # Give geometrically compatible histories for the spurious 0/1 age.
            @test_throws ArgumentError forecast(direct, d.y[:, 1:(end - Int(b))], d.u; output_age = b)
            @test_throws ArgumentError scorecard(rec, d; horizons = b)
            @test_throws ArgumentError scorecard(rec, d; horizons = (2, b))
            @test_throws ArgumentError scorecard(rec, d; horizons = Any[b, 2])
            @test_throws ArgumentError scorecard(direct, d; horizons = [b])
            @test_throws ArgumentError simulate(autonomous, b)
            @test_throws ArgumentError prefix(d, b)
        end
        # A bad horizon must never reach a user-provided function.
        trap = Model(NARX([basis(:trap, x -> error("evaluated"), U(1))]), d, [1.0])
        @test_throws ArgumentError predict(trap, d; horizon = true)
        @test_throws ArgumentError scorecard(trap, d; horizons = Any[2, true])
    end

    @testset "Check clock arguments separately from values" begin
        for b in (true, false)
            issue = (origin = 1, issued_at = 0, values = [true])
            @test_throws ArgumentError InputPlan([(; issue..., origin = b)], 4; id = d.id)
            @test_throws ArgumentError InputPlan([(; issue..., issued_at = b)], 4; id = d.id)
            @test_throws ArgumentError InputPlan(u, 4; id = d.id, issued_at = b)
            @test_throws ArgumentError InputPlan(u, b; id = d.id, issued_at = -Inf)
            @test_throws ArgumentError InputPlan([issue], b; id = d.id)
            # A one-second tolerance would be in range on this four-second clock.
            @test_throws ArgumentError InputPlan(u, 4; id = d.id, issued_at = 1, clock_tolerance = b)
            @test_throws ArgumentError InputPlan([issue], 4; id = d.id, clock_tolerance = b)
            @test_throws ArgumentError align_input([b], [0], [1.0]; received_at = [0], max_age = 1)
            @test_throws ArgumentError align_input([1], [b], [1.0]; received_at = [1], max_age = 1)
            @test_throws ArgumentError align_input([1], [0], [1.0]; received_at = [b], max_age = 1)
            @test_throws ArgumentError align_input([1], [0], [1.0]; received_at = [0], max_age = b)
        end
        @test_throws ArgumentError align_input([0, 2], [0, 1], [5.0, 7.0]; received_at = Any[0, true], max_age = 2)
        @test_throws ArgumentError align_input([0, 2], Any[false, 1], [5.0, 7.0]; received_at = [0, 1], max_age = 2)
    end

    @testset "Integer indices, released data and Boolean signals remain valid" begin
        @test only(input_requirements(rec; horizon = big(2))).max_lead == 1
        @test forecast(rec, d; horizon = UInt8(1)).values[1, end] == 32
        @test forecast(now, d, extra; horizon = 1).values[1, end] == 64
        @test predict(rec, d; first_origin = Int32(1)).values[1, 2] == 1
        @test predict(now, d; first_origin = UInt8(0)).values[1, 1] == 1
        @test predict(now, d; first_origin = big(0), plan = fixed).values == d.u
        @test forecast(two, d; origin = UInt8(1)).target == 3
        @test forecast(two, d).target == 8
        @test predict(direct, d; first_origin = Int16(2)).initialization == 2
        @test forecast(direct, d; origin = big(1), output_age = 1).values[1] ≈ 1
        @test forecast(direct, Float64[], u[1:1]; output_age = UInt8(1)).values[1] ≈ 1
        @test forecast(direct, d; output_age = 0).values[1] ≈ 32
        @test length(prefix(d, 0)) == 0 && length(prefix(d, Int32(1))) == 1
        @test only(simulate(autonomous, UInt8(1)).values) == 2
        hs = Iterators.Stateful((Int16(2), UInt8(1)))
        rows = scorecard(rec, d; horizons = hs, simulation = false)
        @test [r.horizon for r in rows] == [2, 1]
        @test all(r -> r.n == r.nfinite == 4, rows)
        @test length(scorecard(rec, d; horizons = 1, simulation = true)) == 2
        @test_throws ArgumentError scorecard(rec, d; horizons = (1, 1))
        @test_throws ArgumentError scorecard(rec, d; horizons = Int[])
        @test_throws ArgumentError scorecard(rec, d; horizons = (1, 2.0))
        @test_throws ArgumentError forecast(two, d; origin = 0)
        @test_throws ArgumentError predict(rec, d; horizon = 0)
        @test_throws ArgumentError predict(rec, d; first_origin = 2)
        @test_throws ArgumentError forecast(direct, d; output_age = -1)

        signals = Bool[true, false, true, false, false, true]
        schedule = InputPlan(signals, 4; id = d.id, issued_at = -4, clock_tolerance = 0)
        @test vec(predict(now, d; plan = schedule).values) == Float64.(signals)
        explicit = InputPlan([(origin = UInt8(0), issued_at = -4, values = [false])], 4; id = d.id)
        first_sample = Experiment([0.0], [1.0], 4; id = d.id)
        @test only(predict(now, first_sample; plan = explicit).values) == 0
        allowed = InputPlan(u, 4; id = d.id, issued_at = 1, clock_tolerance = 1)
        p = predict(rec, d; horizon = 2, plan = allowed)
        @test p.lateness == 1 && :late_inputs in p.warnings
        strict = InputPlan(u, 4; id = d.id, issued_at = 1, clock_tolerance = 0)
        @test_throws ArgumentError predict(rec, d; horizon = 2, plan = strict)
        delivered = align_input([0, 1, 2], [0, 1], [false, true]; received_at = [0, 2], max_age = 1)
        @test delivered.values == [0.0, 0.0, 1.0] && delivered.source == [1, 1, 2]
        @test align_input([1], [0], [true]; received_at = [0], max_age = 0).status == [:stale]
    end
end
