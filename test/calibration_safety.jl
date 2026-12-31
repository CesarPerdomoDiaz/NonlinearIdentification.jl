using NonlinearIdentification, Test

@testset "Calibration safety" begin
    @testset "Opposite extreme coordinates" begin
        top = floatmax(Float64)
        err = NonlinearIdentification._run_error
        @test err(top, -top, top) == err(-top, top, top) == 2.0
        @test err(top, -top, 2.0) == top
        @test err(top, -top, 1.0) == Inf
        @test err(top, Inf, top) == Inf
        @test err(top, -top, nextfloat(0.0)) == Inf
    end
    fixed = (mean = NARX([constant()]),)
    visit(id, y = 0.0; n = 5) = Experiment(fill(y, n), 1.0; id)
    dev = visit.(1:4)
    training_units = [:A, :B, :A, :B]

    @testset "Stability resamples complete, distinct groups" begin
        # A scalar ID must not be reinterpreted as four independent characters.
        @test_throws ArgumentError compare_direct(fixed, dev; horizon = 1, groups = "ABCD")
        @test_throws ArgumentError selection_stability(fixed, dev; horizon = 1, groups = "ABCD", draws = 2)
        @test_throws ArgumentError selection_stability(fixed, dev; horizon = 1, probe = visit(" 1 "), draws = 2)
        @test_throws ArgumentError selection_stability(fixed, [dev[1:3];visit(" 1 ")]; horizon = 1, draws = 2)
        # One-shot iterators are valid. Repeated visits stay in the same fold.
        labels = Iterators.Stateful(training_units)
        r = selection_stability(fixed, dev; horizon = 1, groups = labels, draws = 4, seed = 12)
        @test r.group_order == [:A, :B]
        @test [f.validation_ids for f in r.original.history.mean.folds] == [["1", "3"], ["2", "4"]]
        @test all(
            x -> length(x.sample) == 2 && (
                allequal(x.sample) ==
                    (x.status === :insufficient_groups)
            ), r.replicates
        )
    end

    @testset "A prefix, a visit and a unit answer different questions" begin
        cal = [visit("A1", 1.0), visit("B1", 2.0), visit("A2", 3.0), visit("B2", 1.0)]
        band = calibrate_runs(
            fixed, dev, cal; horizon = 2, level = 2 // 3, training_units,
            calibration_units = [:C, :D, :C, :D], visits = 2
        )
        @test band.samples == 5 && band.rank == 2 && band.scores == [3.0, 2.0]
        first_visit = visit("E1", 3.0)
        second_visit = visit("E2", 0.0)
        prefix_only = visit("E2", 0.0; n = 3)
        p = run_interval(band, prefix_only; unit = :E)
        @test p.target == 5 && p.status === :ok
        @test_throws ArgumentError assess_run(band, prefix_only; unit = :E)
        @test_throws ArgumentError assess_unit(band, [first_visit, prefix_only]; unit = :E)
        @test_throws ArgumentError assess_unit(band, [first_visit]; unit = :E)
        @test assess_run(band, first_visit; unit = :E).covered
        @test assess_unit(band, [first_visit, second_visit]; unit = :E).covered
        second_visit.y[1, end] = nextfloat(3.0)
        @test run_interval(band, second_visit; unit = :E, origin = 3) == p
        joint = assess_unit(band, [first_visit, second_visit]; unit = :E)
        @test !joint.covered && !joint.failed && joint.score == nextfloat(3.0)
        @test_throws ArgumentError calibrate_runs(
            fixed, dev, cal[1:3]; horizon = 2,
            level = 1 // 2, training_units, calibration_units = [:C, :D, :C], visits = 2
        )
    end

    @testset "Closed physical bounds agree with the ranked score" begin
        for (error, scale) in ((1.0, 49.0), (1.0e-300, 1.0e100), (0.0, 1.0e100), (0.5, 0.125))
            cal = [visit("C1", error), visit("C2")]
            band = calibrate_runs(
                fixed, dev, cal; horizon = 1, level = 1 // 2, training_units,
                calibration_units = [:C, :C], visits = 2, scales = [scale]
            )
            @test iszero(band.radius) == iszero(error)
            first_visit = visit("D1")
            p = run_interval(band, first_visit; unit = :D, origin = 1)
            lo, hi = only(p.lower), only(p.upper)
            # Round-tripping 1/49 through Float64 multiplication loses one ulp.
            @test lo <= -error <= error <= hi
            for y in (prevfloat(lo), lo, -error, 0.0, error, hi, nextfloat(hi))
                d = visit("D2")
                d.y[1, end] = y
                one = assess_run(band, d; unit = :D)
                both = assess_unit(band, [first_visit, d]; unit = :D)
                @test one.covered == both.covered == (lo <= y <= hi)
                @test both.covered == (both.score <= band.radius)
            end
        end
    end

    @testset "Cancellation at a nonzero forecast" begin
        for sign in (-1.0, 1.0)
            training = [visit(i, sign) for i in 1:4]
            band = calibrate_runs(fixed, training, [visit("C")]; horizon = 1, level = 1 // 2)
            fresh = visit("D", -sign * nextfloat(0.0))
            p = run_interval(band, fresh; origin = 1)
            lo, hi = only(p.lower), only(p.upper)
            @test abs(only(p.values)) == band.radius
            @test assess_run(band, fresh).covered
            @test lo <= fresh.y[1, 2] <= hi
            for y in (prevfloat(lo), lo, hi, nextfloat(hi))
                @test assess_run(band, visit("D", y)).covered == (lo <= y <= hi)
            end
        end
    end

    @testset "Bartlett covariance on unequal direct histories" begin
        # With horizon two and only an intercept, the eligible blocks are
        # [1] and [2,-2,-1]. The mean is zero, so the influence is y/4.
        trials = [
            Experiment([9.0, 9.0, 1.0], 1.0; id = "short"),
            Experiment([-9.0, -9.0, 2.0, -2.0, -1.0], 1.0; id = "long"),
        ]
        for (lags, expected) in ((0, 10 // 16), (1, 8 // 16), (2, 6 // 16))
            r = hac_uncertainty(fixed.mean, trials; horizon = 2, lags)
            @test r.nrows == 4 && r.dof == 3 && r.warmup == 2
            @test only(r.covariance) ≈ expected rtol = 32eps()
        end
    end

    @testset "Bartlett products retain representable variances" begin
        # The two opposite influences cancel in every window except the
        # first and last. Each unweighted square would overflow.
        a = 2.4e155
        d = Experiment([a;-a;zeros(14)], 1.0)
        high = hac_uncertainty(fixed.mean, d; lags = 15)
        @test only(high.covariance) ≈ Float64((BigFloat(a) / 16)^2 / 8) rtol = 64eps()

        # Each square rounds to zero before summation, but their sum fits.
        a = 2.0e-160
        d = Experiment(repeat([a, -a], 512), 1.0)
        low = hac_uncertainty(fixed.mean, d; lags = 0)
        @test only(low.covariance) == Float64(BigFloat(a)^2 / 1024)
        @test only(low.stderr) ≈ a / 32 rtol = 64eps()

        # A nonzero variance below the Float64 range must not appear exact.
        tiny = Experiment([1.0e-200, -1.0e-200, 1.0e-200, -1.0e-200], 1.0)
        @test_throws EstimationError hac_uncertainty(fixed.mean, tiny; lags = 0)
        # Multiplication by the influence weight can itself round to zero.
        z = nextfloat(0.0)
        smallest = Experiment([z, -z, z, -z], 1.0)
        err = try
            hac_uncertainty(fixed.mean, smallest; lags = 0)
        catch ex
            ex
        end
        @test err isa EstimationError && err.reason === :underflow
        @test iszero(only(hac_uncertainty(fixed.mean, visit("zero"); lags = 0).stderr))
    end
end
