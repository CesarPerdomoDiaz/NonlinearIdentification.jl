module SelectionLatencyTests
    using NonlinearIdentification, Test

    @testset "Check the information available at every candidate origin" begin
        function trial(id, phase)
            k = 1:32
            u = sin.(0.21k .+ phase)
            y = cos.(0.13k .- phase)
            Experiment(y, u, 0.2; id)
        end
        ds = [trial("a", 0.0), trial("b", 1.0), trial("c", 2.0)]
        old = NARX([constant(), Y(2), U(1)])
        stale = NARX([Y(1)])
        for h in (1, 3)
            ok = fitdirect(old, ds; horizon = h, output_age = 1)
            @test equation(ok) == equation(fitdirect(old, ds; horizon = h))
            @test_throws ArgumentError fitdirect(old, ds; horizon = h, output_age = 2)
            @test_throws ArgumentError fitdirect(old, ds; horizon = h, output_age = true)
            @test_throws ArgumentError compare_direct((old = old, stale = stale), ds; horizon = h, output_age = 1)
            @test_throws ArgumentError assess_direct((stale = stale,), ds; holdout = "c", horizon = h, output_age = 1)
            @test_throws ArgumentError fitdirect(
                NARX([Y(2) * basis(:nested, sin, Y(1))]), ds;
                horizon = h, output_age = 1
            )
            @test_throws ArgumentError fitdirect(
                NARX([Y(2), Y(1)]), ds, FROLS(forbidden = [2]);
                horizon = h, output_age = 1
            )
            for preprocessing in (:none, :standardize)
                choice = compare_direct((old = old,), ds; horizon = h, output_age = 1, preprocess = preprocessing)
                @test choice.output_age == 1
                m = choice.model
                d = first(ds)
                rolling = predict(m, d)
                for o in m.warmup:(length(d) - h)
                    p = forecast(m, d.y[:, 1:(o - 1)], d.u[:, 1:o]; output_age = 1)
                    @test p.status === :ok && p.target == o + h
                    @test only(p.values) ≈ rolling.values[1, o + h] atol = 1.0e-12
                end
            end
        end
    end
end

@testset "The last training label must arrive before chronological scoring" begin
    # The two trials have identical delivered histories at origins 8:10.
    # An unguarded fit on y[7] can change the winning candidate.
    candidates = (offset = NARX([constant()]), pulse = NARX([constant(), U(1)]))
    for h in (1, 2), prep in (:none, :standardize)
        function series(last_training)
            u = zeros(16)
            u[7 - h] = u[8] = 1.0
            y = zeros(16)
            y[4] = y[8 + h] = 1.0
            y[7] = last_training
            y[(9 + h):(10 + h)] .= 1 / (6 - h)
            Experiment(y, u, 0.1)
        end
        opts = (; horizon = h, output_age = 4, split = :chronological, cutoffs = 7, preprocess = prep)
        for last_training in (0.0, 1.0)
            d = series(last_training)
            for w in (nothing, 1, 3)
                @test_throws ArgumentError compare_direct(candidates, d; opts..., warmup = w)
            end
            result = compare_direct(candidates, d; opts..., warmup = 4)
            fold = only(result.history.pulse.folds)
            @test result.warmup == result.output_age == 4
            @test only(fold.scores).n == 16 - (7 + 4 + h) + 1
            mixed = merge(candidates, (long = NARX([U(4)]),))
            common = compare_direct(mixed, d; opts...)
            @test common.warmup == 4
            @test only(only(common.history.pulse.folds).scores).n == only(fold.scores).n
            @test_throws ArgumentError compare_direct(mixed, d; opts..., output_age = 5)
        end
    end
end
