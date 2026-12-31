@testset "One-pass lag declarations preserve equations and target rows" begin
    d = Experiment([0.0, 2.0, -3.0, 5.0, 4.0], [2.0, -3.0, 5.0, 4.0, 0.0], 0.125)
    pair = Experiment(d.y, vcat(d.u, 2d.u), d.Ts)
    once = Iterators.Stateful
    for (record, lags, iterator) in (
            (d, 1:2, once(1:2)),
            (pair, [[1], [2]], once([[1], [2]])),
            (pair, [[1], [2]], once([once([1]), once([2])])),
        )
        fixed = designmatrix(NARX(ylags = Int[], ulags = lags), record)
        spec = NARX(ylags = Int[], ulags = iterator)
        actual = designmatrix(spec, record)
        @test actual == fixed
        @test actual.warmup == 2
        @test getproperty.(actual.rows, :k) == [3, 4, 5]
        @test designmatrix(spec, record) == actual
    end
    for spec in (
            NARX([U(0)]; contemporaneous = once([1])),
            NARX(ylags = [], ulags = once([0]), contemporaneous = once([1])),
        )
        @test designmatrix(spec, d).X[:, end] == vec(d.u)
    end
    # An order elsewhere, a single lag here: refuse to guess.
    @test_throws "write Int[] for no lags" NARX(ylags = 0)
    for n in (1, 2, 5)
        @test_throws "write 1:$n for all lags up to $n, or [$n] for lag $n alone" NARX(ylags = n)
        @test_throws "no lag list" NARX(ulags = n)
    end
    @test NARX(ylags = [2], ulags = 1:2).ylags == [[2]]
    @test_throws ArgumentError NARX([U(0)]; contemporaneous = once([1, 1]))
    # Twice the same lag would split its gain into two halves.
    @test_throws ArgumentError("duplicate channel lag") NARX(ylags = [1, 1, 2])
    @test_throws ArgumentError("duplicate channel lag") NARX(ulags = [[1, 2], [0, 3, 3]])
    for bad in (
            "12", [1, [2]], (a = [1], b = [2]), Dict(:a => [1]), Set([1, 2]),
            [1 2], [['1']], Iterators.countfrom(1),
        )
        @test_throws ArgumentError NARX(ulags = bad)
    end
end

@testset "Selector positions are integer indices" begin
    # Julia can convert '1' into 49. Both positions exist in this dictionary.
    for bad in ("1", ['1'], [1.0], [true], Set([1]))
        @test_throws ArgumentError FROLS(forced = bad)
        @test_throws ArgumentError FROLS(forbidden = bad)
    end
    selector = FROLS(forced = Iterators.Stateful([2, 1]), forbidden = (3, 4))
    @test selector.forced == [2, 1]
    @test selector.forbidden == [3, 4]
    @test_throws ArgumentError FROLS(max_terms = true)
    @test_throws ArgumentError FROLS(min_err = false)
    @test_throws ArgumentError U(true)
    @test_throws ArgumentError Y(1, true)
    @test_throws ArgumentError NARX(ylags = [true])
    @test_throws ArgumentError NARX(ulags = [0], contemporaneous = [true])
    @test_throws ArgumentError NARX(warmup = false)
end

@testset "Lag lists and permissions must match the channels of the record" begin
    d = Experiment(randn(2, 30), randn(2, 30), 1.0)
    @test_throws DimensionMismatch fit(NARX(ylags = 1:1, ulags = [[1], [2], [3]]), d)
    @test_throws DimensionMismatch fit(NARX(ylags = [[1], [2], [1]], ulags = 1:1), d)
    # Without a term that uses it, too. The permission is a mistake in the channel number.
    @test_throws ArgumentError fit(NARX([U(1)]; contemporaneous = [3]), d)
    @test_throws ArgumentError fit(NARX([Y(1, 3)]), d)
    # Two equations for three outputs would leave one output without a model.
    three = Experiment(randn(3, 30), randn(2, 30), 1.0)
    @test_throws DimensionMismatch fit(NARX([[Y(1, 1)], [Y(1, 2)]]), three)
    @test length(fit(NARX([[Y(1, 1)], [Y(1, 2)], [Y(1, 3)]]), three).equations) == 3
    @test_throws "noise terms such as E(1) need records with one output" fit(NARX([Y(1), E(1)]), d)
end
