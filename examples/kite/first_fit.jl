# From the project root, run julia --project=. examples/kite/first_fit.jl
# Data by M. Schelbergen et al., TU Delft and Kitepower B.V. (2019), CC BY 4.0.
# See ATTRIBUTION.md for the source, transformations and historical setup.
using NonlinearIdentification
using LinearAlgebra: BLAS
using Printf
include("run.jl")  # Load the study helpers. No CLI evaluation takes place here.

function first_fit()
    # Each record is a continuous reel-out segment. The loader wraps the
    # heading increment before differentiating it, independently per cycle.
    cycles = KiteStudy.trial.(KiteStudy.development())
    train, dev = cycles[1:40], cycles[41:55]

    # s is measured steering as a fraction. v is current apparent speed.
    # A speed-scaled finite impulse response (FIR) is our reference model.
    v = U(0, 2)
    reference = NARX(Term[v; [v * U(d, 1) for d in 1:10]];
                     contemporaneous=[2], warmup=10)
    baseline = fit(reference, train, LeastSquares())

    # Add signed quadratic steering and steering alone at each lag.
    # Keep v and v*s[k-1] and let FROLS choose six more terms on training data.
    spec, labels = KiteStudy.dictionary(:selected_nfir)
    nonlinear = fit(spec, train, FROLS(max_terms=8, forced=[1, 2]))
    println("Heading rate in rad/s, with vss(s, v) = v*s*abs(s)")
    println(equation(nonlinear))
    println("Selected terms in order = ", join(labels[only(nonlinear.equations).selected], ", "))

    # Feed the measured inputs throughout each replay. The first second
    # initializes the lags. Never carry the previous cycle into the next.
    function cycle_error(model, d)
        replay = simulate(model, d.u; history=prefix(d, 10), limit=1e6)
        score = only(metrics(replay, d)).rmse
        isfinite(score) || error("Divergent replay in $(d.id)")
        return score
    end
    ref = [cycle_error(baseline, d) for d in dev]
    nfir = [cycle_error(nonlinear, d) for d in dev]
    @printf("Cycle 41 RMSE = %.6f rad/s\n", first(nfir))
    @printf("Cycles 41–55, mean cycle RMSE (rad/s)\n  FIR   %.6f\n  NFIR  %.6f\n",
            sum(ref) / length(ref), sum(nfir) / length(nfir))
    println("Conditional replay with measured speed and realized steering on one flight.")
    for r in input_requirements(nonlinear; horizon=5)
        println("  A five-step prediction reads ", r.name, " up to ", r.max_lead, " samples after the origin.")
    end
    return (; baseline, nonlinear, ref, nfir)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    BLAS.set_num_threads(1)
    result = first_fit()
    @assert isapprox(first(result.nfir), 0.148123; atol=1e-6)
    @assert isapprox(sum(result.nfir) / 15, 0.15093597; atol=1e-7)
    @assert isapprox(sum(result.ref) / 15, 0.16292204; atol=1e-7)
end
