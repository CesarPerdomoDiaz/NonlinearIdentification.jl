# Controlled structural bias study. The independently randomized reference
# drives the controller. Only the measured output is available to the estimator.
module FeedbackStudy
    using NonlinearIdentification, LinearAlgebra, Random
    const TRUTH = [0.65, 0.7, 0.08]
    const SPEC = NARX([Y(1), U(1), U(1)^2]; warmup = 4)
    const IV = [U(1, 2), U(2, 2), U(3, 2), U(4, 2), U(1, 2)^2, constant()]

    function trial(i; n = 1500, noise = 0.4, gain = 0.55, amplitude = 1.0, contamination = 0.0)
        rng = MersenneTwister(i)
        r = amplitude .* randn(rng, n)
        e = noise .* randn(rng, n)
        y, u = zeros(n), zeros(n)
        x = 0.0
        for k in 1:n
            y[k] = x + e[k]
            u[k] = r[k] - gain * y[k]
            x = TRUTH[1] * x + TRUTH[2] * u[k] + TRUTH[3] * u[k]^2
        end
        # Corrupt only the logged reference. The physical experiment is unchanged.
        logged = r .+ contamination .* e
        return Experiment(y, permutedims(hcat(u, logged)), 0.1; id = i, unames = ["command", "reference"])
    end

    function study(; runs = 80, amplitude = 1.0, contamination = 0.0)
        ols, iv, strength = Float64[], Float64[], Float64[]
        for i in 1:runs
            d = trial(i; amplitude, contamination)
            m = fit(SPEC, d)
            v = fitiv(SPEC, d; instruments = IV)
            push!(ols, norm(only(m.equations).coefficients - TRUTH))
            push!(iv, norm(only(v.model.equations).coefficients - TRUTH))
            push!(strength, v.strength)
        end
        middle(x) = (sort(x)[cld(length(x), 2)] + sort(x)[fld(length(x), 2) + 1]) / 2
        return (;
            amplitude, contamination, runs, median_ols = middle(ols), median_iv = middle(iv),
            median_strength = middle(strength), iv_wins = count(iv .< ols),
        )
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackStudy.BLAS.set_num_threads(1)
    for amplitude in (1.0, 0.1, 0.01)
        println(FeedbackStudy.study(; amplitude))
    end
    for contamination in (0.5, 1.0, 2.0)
        println(FeedbackStudy.study(; contamination))
    end
end
