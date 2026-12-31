module MeasurementControls
    using NonlinearIdentification, Test

    @testset "Clock arguments are distinct from binary signals" begin
        y = Bool[true, false, true]
        for f in (Experiment, split_gaps)
            @test_throws ArgumentError f(y, y, true)
            @test_throws ArgumentError f(y, y, 4; atol = true)
            @test_throws ArgumentError f(y, y, 1; timestamps = Any[0, true, 2])
        end
        @test_throws ArgumentError split_gaps(y, y, 1; min_samples = true)
        @test vec(Experiment(y, y, 1).y) == [1, 0, 1]
        @test vec(only(split_gaps(y, y, 1).records).u) == [1, 0, 1]
    end

    @testset "Record warnings without dropping retained resamples" begin
        function drive(id, x)
            u = Float32[1 0 0 0; 1 x 0 0]
            Experiment(Float32[0, 10, 1, 0], u, 1.0; id)
        end
        function gain(id, g, sign)
            u = Float32[1 0 0 0; (1.0f0 + sign * 3eps(Float32)) 0 0 0]
            Experiment(Float32[0, g, 0, 0], u, 1.0; id)
        end
        choice = (pair = (NARX([U(1, 1), U(1, 2)]), FROLS(forced = [1], max_terms = 2)),)
        for (records, stage) in (
                ([drive("near", 3eps(Float32)), drive("excited", 1)], :fold),
                ([gain("left", 10, 1), gain("right", 20, -1)], :refit),
            )
            s = selection_stability(choice, records; horizon = 1, draws = 20, seed = 26)
            @test 0 < s.accepted < 20
            @test only(s.summary).frequency == s.accepted / 20
            for r in s.replicates
                @test r.status === (length(unique(r.sample)) == 2 ? :ok : :insufficient_groups)
                # The two regressors differ by three units in the last place, so
                # the fit also says that rounding could reverse its rank.
                stopped = [:numerical_failure, :rank_ambiguous]
                @test r.selected_warnings == (stage === :fold && r.status === :ok ? stopped : Symbol[])
                @test r.refit_warnings == (stage === :refit && r.status === :ok ? stopped : Symbol[])
            end
        end
    end
end

@testset "Reject streaming clock flags before consuming a measurement" begin
    spec = NARX([U(1)])
    template = Experiment([0.0, 2.0], [1.0, 1.0], 4.0)
    for flag in (false, true)
        @test_throws ArgumentError OnlineQR(spec, template; atol = flag)
        a = OnlineQR(spec, template; atol = 1)
        @test_throws ArgumentError push!(a, 9.0, 12.0; timestamp = flag)
        @test a.seen == a.nrows == 0
        push!(a, 0.0, 1.0; timestamp = 0)
        @test_throws ArgumentError push!(a, 9.0, 12.0; timestamp = flag)
        @test a.seen == 1 && a.nrows == 0
        push!(a, 2.0, 1.0; timestamp = 4.75)
        @test a.nrows == 1 && only(only(fit(a).equations).coefficients) ≈ 2
    end
    b = OnlineQR(spec, Experiment([0.0, 2.0], [1.0, 1.0], 1.0))
    push!(b, 0.0, 1.0; timestamp = 0)
    @test_throws ArgumentError push!(b, 2.0, 1.0; timestamp = true)
    push!(b, 2.0, 1.0; timestamp = 1)
    @test b.nrows == 1
end

module DecisionControls
    using Test, NonlinearIdentification

    @testset "Numeric thresholds are not flags" begin
        ds = map(1:2) do j
            u = (-1)^j .* [repeat([-0.5, 0.5], 5);0.0]
            Experiment([2.0; 2 .+ u[1:(end - 1)]], u, 0.25; id = "r$j")
        end
        choices = (offset = NARX([constant()]), affine = NARX([constant(), U(1)]))
        select(; kw...) = compare_direct(choices, ds; horizon = 1, kw...)
        @test select().chosen == :affine
        @test select(margin = 1).chosen == :offset
        @test isnothing(select(limit = 1).chosen)
        m = fit(choices.affine, ds)
        direct = select().model
        d = first(ds)
        for flag in (false, true)
            @test_throws ArgumentError select(margin = flag)
            @test_throws ArgumentError select(max_loss = flag)
            @test_throws ArgumentError select(limit = flag)
            @test_throws ArgumentError predict(m, d; limit = flag)
            @test_throws ArgumentError simulate(m, d.u; history = prefix(d, 1), limit = flag)
            @test_throws ArgumentError scorecard(m, d; limit = flag)
            @test_throws ArgumentError forecast(direct, d; limit = flag)
            @test_throws ArgumentError cadence_report(direct, d; limit = flag)
        end
    end
end
