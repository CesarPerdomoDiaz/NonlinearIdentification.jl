using Test
using LinearAlgebra
using NonlinearIdentification

include("blocks.jl")
using .BlockExamples

@assert Threads.nthreads() == BLAS.get_num_threads() == 1
println("Synthetic identities on Julia ", VERSION, " with one Julia and one BLAS thread")

# Recover parameters from a scalar response stencil, independently of fitting,
# factorization and the package's lagged-design construction.
function stencil(d, order)
    function F(x, z)
        k = first(i for i in 3:length(d) if d.u[1,i-1] == x && d.u[1,i-2] == z)
        d.y[1,k]
    end
    b1 = (F(1,0) - F(-1,0))/2
    b2 = (F(0,1) - F(0,-1))/2
    a = (F(1,0) + F(-1,0)) / (2 * (order === :hammerstein ? b1 : b1^2))
    mixed = F(1,1) - F(1,0) - F(0,1) + F(0,0)
    (; b1, b2, a, mixed)
end

# A common prefix makes the first simulated response depend only on x and z.
function response(m, d, x, z)
    s = simulate(m, [z, x, 0.0]; history=prefix(d, 2))
    s.status === :ok && s.valid == [false, false, true] || error("incomplete rollout")
    s.values[1,3]
end

@testset "Two ordered blocks" begin
    for order in (:hammerstein, :wiener)
        @testset "$order, algebra and baselines" begin
            d = fixture(order)
            r = fitblock(order, d)
            oracle = stencil(d, order)
            @test (oracle.b1, oracle.b2, oracle.a) == (-0.75, 0.5, 0.25)
            @test oracle.mixed == (order === :hammerstein ? 0.0 : -3/16)
            @test r.report.full_rank && r.report.rank == 5
            @test r.report.nrows == length(d) - 2
            @test r.defect < 1e-12
            @test r.solution.parameters ≈ [oracle.b1, oracle.b2, oracle.a] atol=1e-11
            @test r.solution.converged && r.solution.objective === :simulation
            @test [r.taps..., r.a] == r.solution.parameters
            wrong = order === :hammerstein ? :wiener : :hammerstein
            c = only(r.relaxed.equations).coefficients
            @test BlockExamples.factor_start(wrong, c).defect > 1e-3

            base = baselines(d)
            @test map(m -> only(m.equations).rank, Tuple(base)) == (3, 5, 15)
            for m in (r.model, r.relaxed, base.narx, base.arx, base.fir)
                @test m.warmup == 2
                s = simulate(m, d.u; history=prefix(d, 2))
                @test s.status === :ok && s.valid == (eachindex(d.y) .>= 3)
                second = response(m, d, 1, 0) - 2 * response(m, d, 0, 0) + response(m, d, -1, 0)
                if m === base.fir || m === base.arx
                    @test abs(second) < 1e-12
                else
                    @test s.values[1,3:end] ≈ d.y[1,3:end] atol=1e-10
                    @test second ≈ 2 * oracle.a * (order === :hammerstein ? oracle.b1 : oracle.b1^2)
                end
            end

            # Two static laws agree on every input in the fixture, then separate.
            radius = order === :hammerstein ? 1.0 : 1.25
            alternate(v) = v + v^2/4 + max(abs(v) - radius, 0.0)^2
            other(x,z) = order === :hammerstein ?
                -3 * alternate(x)/4 + alternate(z)/2 : alternate(-3x/4 + z/2)
            @test all(other(d.u[1,k-1], d.u[1,k-2]) == d.y[1,k] for k in 3:length(d))
            @test abs(response(r.model, d, 4, 0) - other(4,0)) > 1
            @test response(base.narx, d, 4, 0) ≈ response(r.model, d, 4, 0) atol=1e-10
            # Full column rank gives a tiny projection residual even far outside [-1,1].
            probe = Experiment(zeros(3), [0., 4., 0.], 1.0; id="outside")
            poly = NARX(only(r.relaxed.equations).terms)
            row = only(design_report(poly, d; probe, probe_leverage=true).probes)
            @test row.relative_residual < 1e-12 && row.leverage > 1
        end

        @testset "$order, deterministic perturbation and refusal" begin
            d = fixture(order; disturbed=true)
            r = fitblock(order, d)
            @test r.defect > 1e-8
            @test r.solution.converged
            @test 0 < r.solution.loss <= first(r.solution.trace).loss
            @test r.solution.loss ≈ model_loss(r.model, d; objective=:simulation)
            # Every normalized block belongs to the unrestricted polynomial family.
            @test model_loss(r.relaxed, d; objective=:simulation) <= r.solution.loss + 1e-14
            for m in baselines(d)
                s = simulate(m, d.u; history=prefix(d, 2))
                @test s.status === :ok && all(s.valid[3:end])
                mse = sum(abs2, s.values[1,3:end] - d.y[1,3:end]) / (length(d)-2)
                @test mse ≈ model_loss(m, d; objective=:simulation)
            end
            @test_throws ErrorException fitblock(order, d; maxiter=0)
            @test_throws ArgumentError fitblock(order, Experiment(d.y, sign.(d.u .+ 0.25), 1.0))
            @test_throws ArgumentError fitblock(order, Experiment(zero(d.y), d.u, 1.0))
            @test_throws ArgumentError fitblock(order, Experiment(d.y, [d.u; d.u], 1.0))
        end
    end

    @testset "Normalization, ambiguity and degenerate cases" begin
        H, W = BlockExamples.hammerstein, BlockExamples.wiener
        for (x,z) in ((0.5, -0.5), (-1.0, 0.25), (2.0, 3.0))
            v = -3x/4 + z/2
            # A negative internal scale is also an observational symmetry.
            f(s) = s + s^2/4
            @test H((-0.75,0.5,0.25), x,z) == (3/8)*(-2 * f(x)) - (1/4)*(-2 * f(z))
            @test W((-0.75,0.5,0.25), x,z) == f((-2v)/(-2))
            @test H((-0.75,0.5,0.0), x,z) == W((-0.75,0.5,0.0), x,z)
            @test H((0.0,0.5,0.25), x,z) == W((0.0,0.5,0.5), x,z)
        end
        tied = [1.0, 0.0, 0.0, 0.0, 1.0]
        @test_throws ArgumentError BlockExamples.factor_start(:hammerstein, tied)
        # Q has rank one but points along z, whereas the linear term points along x.
        @test BlockExamples.factor_start(:wiener, tied).defect ≈ 1/sqrt(2)
        @test_throws ArgumentError fitblock(:unknown, fixture(:wiener))
        @test_throws ArgumentError BlockExamples.factor_start(:hammerstein, [0.,1.,2.,0.,0.])

        # Pure square and mirrored inputs make zero a stationary point. A local
        # convergence flag cannot validate the unit-slope parameterization.
        u = vec(fixture(:hammerstein).u)
        y = [0.0; u[1:end-1].^2]
        plus = Experiment(y, u, 1.0; id="plus")
        minus = Experiment(y, -u, 1.0; id="minus")
        for order in (:hammerstein, :wiener)
            @test_throws ArgumentError fitblock(order, plus)
            spec = BlockExamples.blockmap(order)
            stationary = fitmap(spec, [plus, minus], zeros(3); objective=:simulation)
            @test stationary.converged && stationary.reason === :gradient
            @test stationary.loss > 0
            better = [1/8, 0, order === :hammerstein ? 8.0 : 64.0]
            @test map_loss(spec, [plus, minus], better; objective=:simulation) ≈ stationary.loss/64
        end
    end
end
