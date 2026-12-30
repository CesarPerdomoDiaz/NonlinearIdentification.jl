# How often does a correct model leave the residual band of `diagnostics`?
# Synthetic. y[k] = 0.7y[k-1] + 0.5u[k-1] + e[k], with independent normal u and e. `noise_terms` does the same for the poles 0.9 and 0.6
# with white sensor noise, whose right model has two noise lags.
using NonlinearIdentification, Random, Printf

const SPEC = NARX([Y(1), U(1)])

function record(rng, n; id)
    u, y = randn(rng, n), zeros(n)
    for k in 2:n
        y[k] = 0.7y[k-1] + 0.5u[k-1] + randn(rng)
    end
    Experiment(y, u, 1.0; id)
end

outside(r, b) = abs(r) > b
function crossings(m, d)
    r = only(diagnostics(predict(m, d), d; maxlag=10))
    any_lag = any(outside(x[k], r.band[k]) for x in (r.acf, r.input[1,:], r.squared_acf, r.squared_input[1,:],
                  r.squared_residual[1,:], r.squared_pair[1,:], r.input_residual[1,:]) for k in 2:11)
    (outside(r.acf[2], r.band[2]), outside(r.input[1,2], r.band[2]), any_lag)
end

function main(draws=4000)
    total = Dict(k => zeros(Int, 3) for k in 1:4)
    names = ["coefficients known", "scored on the training record",
             "fresh record, 1000 training samples", "fresh record, 250 training samples"]
    for i in 1:draws
        rng = Xoshiro(20271500 + i)
        test, long, short = record(rng, 1001; id="test"), record(rng, 1001; id="long"), record(rng, 251; id="short")
        models = (fitted(SPEC, test, [0.7, 0.5]), fit(SPEC, test), fit(SPEC, long), fit(SPEC, short))
        for (k, m) in enumerate(models)
            total[k] .+= crossings(m, test)
        end
    end
    println("Percent outside the band, ", draws, " draws: acf lag 1, input lag 1, anywhere in 7 fields at lags 1 to 10")
    for k in 1:4
        p = total[k] ./ draws
        @printf("%-38s %5.1f %5.1f %5.1f   largest standard error %.1f\n", names[k], 100p..., 100maximum(sqrt.(p .* (1 .- p) ./ draws)))
    end
end

const POLES = NARX([Y(1), Y(2), U(1), E(1), E(2)])
function sensor(rng, n)
    u, x = randn(rng, n), zeros(n)
    for k in 3:n
        x[k] = 1.5x[k-1] - 0.54x[k-2] + u[k-1]
    end
    Experiment(x .+ 0.5 .* randn(rng, n), u, 1.0)
end

# Lags one to five of `acf`.
crossed(m, d; kw...) = (r = only(diagnostics(predict(m, d), d; maxlag=5, kw...)); [outside(r.acf[k], r.band[k]) for k in 2:6])

function noise_terms(draws=1000)
    total, converged = zeros(Int, 5, 5), 0
    for i in 1:draws
        d, fresh = sensor(Xoshiro(20281500 + i), 2000), sensor(Xoshiro(20291500 + i), 2000)
        known, r = fitted(POLES, d, [1.5, -0.54, 1.0, -1.5, 0.54]), fit(POLES, d, ELS())
        total[:,1] .+= crossed(known, d)
        total[:,2] .+= crossed(known, d; start=103)
        r.converged || continue
        converged += 1
        total[:,3] .+= crossed(r.model, d)
        total[:,4] .+= crossed(r.model, d; start=103)
        total[:,5] .+= crossed(r.model, fresh; start=103)
    end
    println("\nTwo noise lags, percent of `acf` outside the band at lags 1 to 5, ", draws, " draws, ", converged, " fits converged")
    for (k, (name, n)) in enumerate((("coefficients known", draws), ("the same, scored from sample 103 on", draws), ("ELS, scored on its training record", converged),
                                       ("ELS, training record from sample 103 on", converged), ("ELS, fresh record from sample 103 on", converged)))
        @printf("%-38s %5.1f %5.1f %5.1f %5.1f %5.1f\n", name, (100 .* total[:,k] ./ n)...)
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && (main(); noise_terms())
