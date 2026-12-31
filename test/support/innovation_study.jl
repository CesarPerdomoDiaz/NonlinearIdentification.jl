# From the package root:
# julia --project=. test/support/innovation_study.jl [fresh-output-directory]
module InnovationStudy
    using NonlinearIdentification, Random, LinearAlgebra
    using NonlinearIdentification: Term

    const TRUTH = [0.45, 0.35, 0.2, 0.32, 0.12]
    const SEEDS = (571820, 237, 6747, 103, 29987, 1000003, 17041, 7919)
    spec() = NARX(Term[Y(1), U(1), U(1)^2, E(1), U(1) * E(1)])

    # The fourth column is read separately, solely for the known-parameter audit.
    function fixture()
        path = joinpath(@__DIR__, "..", "fixtures", "innovation.csv")
        rows = split.(readlines(path)[2:end], ',')
        col(i) = [parse(Float64, row[i]) for row in rows]
        d = Experiment(col(3), col(2), 1.0; id = "fixture")
        audit = col(4)
        return d, audit
    end

    function synthetic(seed; n = 1600)
        rng = MersenneTwister(seed)
        u = 2 .* rand(rng, n) .- 1
        y = zeros(n)
        e = 0.025 .* randn(rng, n)
        e[1] = 0.0
        for k in 2:n
            x, a = u[k - 1], e[k - 1]
            y[k] = 0.45 * y[k - 1] + 0.35 * x + 0.2 * x^2 + 0.32 * a + 0.12 * x * a + e[k]
        end
        return Experiment(y, u, 1.0; id = string(seed))
    end

    function split_data(d, range, role)
        return Experiment(d.y[:, range], d.u[:, range], d.Ts; id = string(d.id, "_", role))
    end

    function audit_fixture()
        d, audit = fixture()
        known = Model(spec(), d, TRUTH)
        err = maximum(abs, vec(innovations(known, d)) - audit)
        @assert err < 1.0e-11
        return err
    end

    function probe_failure()
        d = Experiment(zeros(128), zeros(128), 1.0; id = "inverse_test")
        bad = Model(NARX(Term[U(1), E(1)]), d, [0.1, 1.2])
        probe = innovation_check(bad, d)
        @assert probe.status === :persistent
        return probe
    end

    function run_case(d)
        training = split_data(d, 1:1200, "training")
        holdout = split_data(d, 1201:1600, "holdout")
        fitinfo = fit(spec(), training, ELS())
        pred = predict(fitinfo.model, holdout)
        test = only(metrics(pred, holdout))
        e = vec(innovations(fitinfo.model, training))[2:end]
        # Uncentered autocorrelation with a common denominator.
        acf1 = dot(e[1:(end - 1)], e[2:end]) / dot(e, e)
        return (; fitinfo, holdout_rmse = test.rmse, acf1)
    end

    function summarize(results)
        # Exclude the fixed reference and retain a failure count in the report.
        draws = [
            r.fitinfo.model.equations[1].coefficients for r in results[2:end]
                if r.fitinfo.converged
        ]
        isempty(draws) && return (; count = 0, bias = fill(NaN, 5), sd = fill(NaN, 5))
        μ = reduce(+, draws) / length(draws)
        sd = length(draws) > 1 ?
            sqrt.(reduce(+, [(b - μ) .^ 2 for b in draws]) / (length(draws) - 1)) :
            fill(NaN, length(μ))
        return (; count = length(draws), bias = μ - TRUTH, sd)
    end

    row(io, fields...) = println(io, join(fields, ','))

    function write_csv(dir, results, summary, err, probe, failure)
        ispath(dir) && error("Use a new directory to preserve previous runs")
        mkpath(dir)
        names = ("fixture", SEEDS...)
        open(joinpath(dir, "fits.csv"), "w") do io
            row(
                io, "run", "converged", "reason", "warnings", "iterations", "initial_mse",
                "final_mse", "holdout_rmse", "train_innovation_acf1", "condition",
                "y1", "u1", "u1_sq", "e1", "u1_e1"
            )
            for (name, r) in zip(names, results)
                f = r.fitinfo
                eq = only(f.model.equations)
                b = length(eq.coefficients) == 5 ? eq.coefficients : fill(NaN, 5)
                row(
                    io, name, f.converged, f.reason, join(f.warnings, "|"), length(f.trace),
                    f.initial.loss, isempty(f.trace) ? Inf : last(f.trace).loss,
                    r.holdout_rmse, r.acf1, eq.condition, b...
                )
            end
        end
        open(joinpath(dir, "iterations.csv"), "w") do io
            row(
                io, "run", "iteration", "loss", "db", "de", "rank", "condition",
                "tolerance", "maxiter", "reason", "first_invalid", "y1", "u1",
                "u1_sq", "e1", "u1_e1"
            )
            for (name, info) in zip(
                    (names..., "deliberate_divergence"),
                    ([r.fitinfo for r in results]..., failure)
                )
                for t in info.trace
                    row(
                        io, name, t.iteration, t.loss, t.parameter_change, t.innovation_change,
                        t.rank, t.condition, t.tolerance, t.maxiter, t.reason,
                        something(t.first_invalid, ""), t.coefficients...
                    )
                end
            end
        end
        open(joinpath(dir, "recovery.csv"), "w") do io
            row(io, "parameter", "truth", "bias", "sample_sd", "converged", "attempted")
            for (j, label) in enumerate(("y1", "u1", "u1_sq", "e1", "u1_e1"))
                row(io, label, TRUTH[j], summary.bias[j], summary.sd[j], summary.count, length(SEEDS))
            end
        end
        return open(joinpath(dir, "checks.csv"), "w") do io
            row(
                io, "julia", "threads", "blas_threads", "audit_max_abs",
                "noninvertible_status", "tail_gain", "failure_case", "first_invalid"
            )
            row(
                io, VERSION, Threads.nthreads(), BLAS.get_num_threads(), err, probe.status,
                probe.tail_gain, failure.reason, last(failure.trace).first_invalid
            )
        end
    end

    function main(args)
        length(args) <= 1 || error("Expected at most one output directory")
        err = audit_fixture()
        probe = probe_failure()
        d, _ = fixture()
        tiny = split_data(d, 1:12, "deliberate_divergence")
        failure = fit(spec(), tiny, ELS(max_innovation = 1.0))
        @assert failure.reason === :diverged
        results = [run_case(d); [run_case(synthetic(seed)) for seed in SEEDS]]
        summary = summarize(results)
        println("Known-parameter maximum error = ", err)
        println("Noninvertible MA(1) probe = ", probe)
        println("Deliberately short record = ", failure.reason)
        println("Fixture estimates = ", only(results[1].fitinfo.model.equations).coefficients)
        println("Seeded estimates, ", length(SEEDS), " attempted = ", summary)
        isempty(args) || write_csv(only(args), results, summary, err, probe, failure)
        return all(r -> r.fitinfo.converged, results) || error("At least one ELS fit failed")
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    InnovationStudy.main(ARGS)
end
