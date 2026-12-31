using Test, NonlinearIdentification

@testset "Only the issue at the origin sets plan precision" begin
    d = Experiment(zeros(Float32, 5), ones(Float32, 5), 1.0; id = "known")
    m = Model(NARX([U(1)^2]), d, Float32[1])
    issue(o, x) = (; origin = o, issued_at = Float64(o - 1), values = x)
    make(xs...) = InputPlan(NamedTuple[xs...], 1.0; id = d.id)
    a = issue(5, Float32[1.0f20])
    for later in ([missing], Float64[1])
        q = forecast(m, d, make(a, issue(6, later)); horizon = 2)
        @test (q.status, q.first_invalid, q.failed_step) == (:diverged, 7, 7)
        @test eltype(q.values) === Float32 && isnan(q.values[1, 7])
        r = predict(m, d; horizon = 2, plan = make(issue(1, a.values), issue(2, later)))
        @test (r.status, r.first_invalid, r.failed_step) == (:diverged, 3, 3)
        @test eltype(r.values) === Float32
    end
    wide = forecast(m, d, make(issue(5, Float64[1.0e20]), issue(6, Float32[1])); horizon = 2)
    @test wide.status === :ok && wide.values[1, end] == 1.0e20^2
    @test_throws ArgumentError forecast(m, d, make(issue(5, [missing]), issue(6, Float32[1])); horizon = 2)
    @test_throws ArgumentError forecast(m, d, make(issue(6, Float64[1])); horizon = 2)
    @test_throws ArgumentError forecast(m, d, make((; origin = 5, issued_at = 5.0, values = Float32[1])); horizon = 2)

    # A wider block outside the requested segment cannot affect its only origin.
    plan = make(issue(2, Float32[4097]), issue(5, Float64[0]))
    piece = NonlinearIdentification._plan_segment(plan, d, 2:4, "piece")
    sub = Experiment(zeros(Float32, 3), ones(Float32, 3), 1.0; id = "piece")
    s = predict(m, sub; plan = piece, horizon = 2)
    @test eltype(s.values) === Float32 && s.values[1, 3] == 16785408

    # Compare each rolling target with a separate forecast on the available
    # prefix. Both precision paths must recover their own measured innovations.
    x = Float32[4097, 2, 4097, 4, 4097, 6, 7, 8]
    y = Float32[0, 1, 3, 7, 1, 0, 9, 2]
    data = Experiment(y, x, 1.0; id = d.id)
    e = Model(NARX([U(1)^2, Y(1), E(1)]), data, Float32[1, 0.25, -0.5])
    issues = NamedTuple[]
    for o in 1:6
        block = isodd(o) ? Float32[4097] : Float64[4097]
        push!(issues, (; origin = o, issued_at = o - 1 + (o == 1 ? 0.125 : 0.0), values = block))
    end
    mixed = InputPlan(issues, 1.0; id = d.id, clock_tolerance = 0.125)
    for start in (1, 2)
        rolling = predict(e, data; plan = mixed, horizon = 2, first_origin = start)
        @test rolling.status === :ok && eltype(rolling.values) === Float64
        @test rolling.lateness == (start == 1 ? 0.125 : 0.0)
        for o in start:6
            prefix_d = Experiment(y[1:o], x[1:o], 1.0; id = d.id)
            own = InputPlan([issues[o]], 1.0; id = d.id, clock_tolerance = 0.125)
            at_o = forecast(e, prefix_d, own; horizon = 2)
            @test at_o.status === :ok && at_o.values[1, end] == rolling.values[1, o + 2]
            @test eltype(at_o.values) === eltype(issues[o].values)
        end
    end
end

@testset "Direct forecasts with aligned inputs and undelivered outputs" begin
    d = Experiment(zeros(Float32, 5), ones(Float32, 5), 1.0)
    m = DirectModel(Model(NARX([U(1)^2]), d, Float32[1]), 1)
    align = align_input(1:3, [2], Float32[4097]; received_at = [2], max_age = 0)
    @test align.status == [:unavailable, :ok, :stale]
    for y in (Float32[], Float64[], Float64[999])
        age = 2 - length(y)
        q = forecast(m, y, align.values[1:2]; output_age = age)
        @test q.status === :ok && q.values == Float32[16785408]
        @test eltype(q.values) === Float32
    end
    q64 = forecast(m, Float32[], Float64[4097]; output_age = 1)
    @test q64.values == [16785409.0] && eltype(q64.values) === Float64
    @test forecast(m, Float64[], Float32[1.0f20]; output_age = 1).status === :diverged
    for u in (align.values, [missing], Union{Missing, Float32}[missing, 1, missing])
        p = forecast(m, Float32[], u; output_age = length(u))
        @test (p.status, p.reason) == (:unavailable, :unknown_input)
        @test all(isnan, p.values)
    end
    @test_throws ArgumentError forecast(m, [0.0], [NaN])
    @test_throws ArgumentError forecast(m, [0.0], Union{Missing, Float32}[Inf])
    @test_throws DimensionMismatch forecast(m, [0.0], align.values)

    # Neither a missing active column nor an unrepresentable finite value
    # may be hidden by a callback returning a finite constant.
    calls = Ref(0)
    gate(x) = (calls[] += 1; isfinite(x) ? 1.0 : -1.0)
    two = Experiment(zeros(Float32, 2, 5), ones(Float32, 2, 5), 1.0)
    eq = NARX([[basis(:gate, gate, U(2))], [U(3, 2)]])
    both = DirectModel(Model(eq, two, [Float32[1], Float32[1]]), 2)
    u = Union{Missing, Float32}[5 6 7; 8 missing 9]
    no = forecast(both, zeros(2, 0), u; output_age = 3)
    @test (no.status, no.reason, no.target) == (:unavailable, :unknown_input, 5)
    @test all(isnan, no.values) && calls[] == 0
    for value in (big"1e500", big"1e-500")
        @test_throws ArgumentError forecast(both, zeros(2, 0), [1 1 value; 1 1 1]; output_age = 3)
    end
    @test calls[] == 0
    u[2, 2] = 4
    u[2, 1] = missing
    ok = forecast(both, zeros(2, 0), u; output_age = 3)
    @test ok.status === :ok && ok.values == [1, 4] && calls[] == 1
    waiting = DirectModel(Model(NARX([Y(1)]), d, Float32[1]), 1)
    @test forecast(waiting, Float32[], [missing]; output_age = 1).reason === :output_not_delivered
end
