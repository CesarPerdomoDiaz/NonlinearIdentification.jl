module GroupedContrastTests

using Test, LinearAlgebra, NonlinearIdentification

function record(id, y, input)
    u = repeat(reshape(input, :, 1), 1, length(y) + 1)
    return Experiment([0.0; y], u, 0.125; id)
end

# The intercept estimates the center of the reference pair. The two
# indicator coefficients are differences from it, in the chosen units.
# The large run is irrelevant to the last difference and its robust SE.
function contrast(delta; units = 1.0, amplitude = 128.0, reverse_rows = false)
    h = 2.0^-51
    observations = [amplitude .* [1.0, -3.0, -4.0, 6.0], [1 - h, 1 + h], [1 + delta - h, 1 + delta + h]]
    reverse_rows && foreach(reverse!, observations)
    runs = [
        record("loud", observations[1], [1.0, 0.0]),
        record("base", observations[2], [0.0, 0.0]),
        record("shift", observations[3], [0.0, units]),
    ]
    # Transform three independent sample means to regression coordinates.
    B = [0.0 1.0 0.0; 1.0 -1.0 0.0; 0.0 -1 / units 1 / units]
    beta = [1.0, -1.0, delta / units]
    sigma2 = (62amplitude^2 + 4h^2) / 5
    classical = sigma2 * B * Diagonal([0.25, 0.5, 0.5]) * B'
    function bartlett(L)
        # Within-run autocorrelation sums of [1,-3,-4,6] at lags 1:3.
        w = 62.0
        for (lag, dotprod) in enumerate((-15, -22, 6))
            lag <= L && (w += 2 * (1 - lag / (L + 1)) * dotprod)
        end
        v = h^2 / (2 * (L + 1))
        return B * Diagonal([w * amplitude^2 / 16, v, v]) * B'
    end
    return (; runs, beta, classical, bartlett)
end

function check_contrast(f, rows, cols)
    ds = f.runs[rows]
    s = NARX([constant(), U(1), U(1, 2)][cols])
    m = designmatrix(s, ds)
    a = ols_uncertainty(m.X, m.y)
    @test a.coefficients == f.beta[cols]
    @test all(isapprox.(a.covariance, f.classical[cols, cols]; rtol = 2.0e-14, atol = 0.0))
    for L in (0, 1, 3)
        q = hac_uncertainty(s, ds; lags = L)
        C = f.bartlett(L)[cols, cols]
        @test q.coefficients == a.coefficients
        @test q.nrows == 8 && q.dof == 5 && q.lags == L
        @test all(isapprox.(q.stderr, sqrt.(diag(C)); rtol = 2.0e-14, atol = 0.0))
        # A matrix norm would hide errors in both small diagonal entries.
        @test all(isapprox.(q.covariance, C; rtol = 2.0e-14, atol = 0.0))
    end
    return
end

function unsupported(f)
    return try
        f()
        false
    catch err
        err isa EstimationError || rethrow()
        err.reason === :unsupported
    end
end

@testset "Grouped contrast precision" begin
    orders = [[1, 2, 3], [2, 3, 1], [3, 1, 2], [1, 3, 2], [2, 1, 3], [3, 2, 1]]
    @testset "Trial and regressor permutations" begin
        shift = 2.0^-48
        fixture = contrast(shift)
        for rows in orders, cols in orders
            check_contrast(fixture, rows, cols)
        end
        for delta in (-shift, 0.0, 0.5), rows in orders
            # A large coefficient can also lose more than its standard error.
            check_contrast(
                contrast(delta; units = 4.0, amplitude = 2.0^21, reverse_rows = true),
                rows, reverse(rows)
            )
        end
    end

    @testset "Information lost by emitting a Float64" begin
        # Two observations give a half-ulp rounding error equal to exactly
        # one classical SE. HC0 is smaller and cannot support this report.
        pair = [1.0, nextfloat(1.0)]
        a = ols_uncertainty(ones(2, 1), pair)
        @test only(a.coefficients) in pair && only(a.stderr) == eps() / 2
        @test_logs (:warn, r"Float64 rounding exceeds") hac_uncertainty(NARX([U(1)]), record("pair", pair, [1.0]); lags = 0)
        for scale in (2.0^-30, 2.0^20)
            # True mean half way between two Float64 values. Nearest rounding
            # loses more than the positive standard error. Centering resolves it.
            lost = repeat([1.0, nextfloat(1.0)], 8)
            centered = lost .- 1
            kept = repeat([1 - 2eps(), 1 + 2eps()], 8)
            for y in (lost, centered, kept)
                d = record("cell", y, [scale])
                s = NARX([U(1)])
                X = fill(scale, length(y), 1)
                ols = () -> ols_uncertainty(X, y)
                robust = () -> hac_uncertainty(s, d; lags = 0)
                if y === lost
                    a = @test_logs (:warn, r"Float64 rounding exceeds") ols()
                    q = @test_logs (:warn, r"Float64 rounding exceeds") robust()
                    @test a.coefficients == q.coefficients
                    @test only(q.stderr) ≈ eps() / 8 / scale
                else
                    a, q = ols(), robust()
                    center = y === kept ? 1.0 : eps() / 2
                    @test a.coefficients == q.coefficients
                    # The recentered fit follows ordinary floating arithmetic.
                    # Keep its numerical error negligible relative to the SE.
                    @test abs(only(q.coefficients) - center / scale) <= 8eps() * only(q.stderr)
                    @test only(q.stderr) ≈ (y === kept ? 2eps() : eps() / 2) / (4scale)
                    @test only(a.stderr) ≈ (y === kept ? 2eps() : eps() / 2) / (sqrt(15) * scale)
                end
            end
        end
    end

    @testset "Rank, retry and bounded verification" begin
        # Three-step fitting drops three rows of each run, preserving
        # exactly the design of the corresponding one-step contrast.
        f = contrast(-2.0^-48; units = 0.25, reverse_rows = true)
        spec = NARX([constant(), U(1), U(1, 2)])
        m = designmatrix(spec, f.runs)
        padded = [
            Experiment([0.0;0.0;vec(run.y)], hcat(run.u, zeros(2, 2)), run.Ts; id = run.id)
                for run in f.runs
        ]
        direct = hac_uncertainty(spec, padded; horizon = 3, lags = 1)
        @test direct.warmup == 3 && direct.nrows == 8
        @test direct.coefficients == ols_uncertainty(m.X, m.y).coefficients == f.beta
        @test all(isapprox.(direct.covariance, f.bartlett(1); rtol = 2.0e-14, atol = 0.0))

        x = repeat([1.0, -1.0], 32)
        z = repeat([1.0, 1.0, -1.0, -1.0], 16)
        noise = repeat([ones(4);-ones(4)], 8)
        X = hcat(x, x + 2.0^-23 * z)
        y = 2x - 2.0^-23 * z + 0.125noise
        d = Experiment([0.0;y], hcat(transpose(X), zeros(2)), 0.125)
        s = NARX([U(1), U(1, 2)])
        @test_throws ArgumentError ols_uncertainty(X, y; rtol = 1.0e-4)
        @test_throws ArgumentError hac_uncertainty(s, d; lags = 0, rtol = 1.0e-4)
        a = ols_uncertainty(X, y)
        q = hac_uncertainty(s, d; lags = 1)
        @test q.coefficients == a.coefficients
        @test all(isfinite, q.stderr) && all(>(0), q.stderr)

        y = repeat([1.0, nextfloat(1.0)], 2049)
        @test unsupported(() -> ols_uncertainty(ones(length(y), 1), y))
        @test unsupported(() -> hac_uncertainty(NARX([U(1)]), record("long", y, [1.0]); lags = 1))

        # A single supported row has structurally zero HC0 spread, even
        # on a long record where a general exact solve would be disallowed.
        x = zeros(length(y))
        x[7] = 3.0
        d = Experiment([0.0;y], [x;0.0], 0.125)
        q = hac_uncertainty(NARX([U(1)]), d; lags = 0)
        @test q.stderr == [0.0]
        @test only(q.coefficients) ≈ 1 / 3
    end
end

end
