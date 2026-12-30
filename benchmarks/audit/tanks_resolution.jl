module TanksResolution
using NonlinearIdentification, LinearAlgebra, TOML
include(joinpath(dirname(Base.active_project()), "benchmarks", "loaders.jl"))

# Construct the published FIR design independently of the dictionary builder.
function split(cache, part)
    d = only(loadsplit(cache,"tanks",part)).d
    @assert d.Ts == 4 && length(d) == 1024
    X = [j == 0 ? 1.0 : d.u[1,t-j] for t=51:1024, j=0:12]
    X, d.y[1,51:1024]
end

function audit(cache, run)
    BLAS.set_num_threads(1)
    X,y = split(cache,"train")
    A,b = split(cache,"test")
    # Stored binary floats have dyadic denominators. Clear them globally,
    # then solve and certify the normal equations without rounding.
    R = Rational{BigInt}
    M = R.([X y])
    den = maximum(denominator,M)
    Z = BigInt.(M .* den)
    G = Z'*Z
    H,r = G[1:13,1:13],G[1:13,14]
    exact = R.(H) \ R.(r)
    @assert H*exact == r
    @assert size(X) == size(A) == (974,13)
    # A separate high precision rectangular QR guards against algebra errors.
    setprecision(BigFloat,256) do
        oracle = BigFloat.(exact)
        q = qr(BigFloat.(X)) \ BigFloat.(y)
        @assert norm(q-oracle) <= big"1e-50"*norm(oracle)
        folder = joinpath(run,"tanks","single")
        fit = only(TOML.parsefile(joinpath(folder,"fir12.toml"))["equations"])["coefficients"]
        saved = reinterpret(Float64,read(joinpath(folder,"fir12__test.f64")))
        @assert length(saved) == length(b)
        rms(z) = Float64(norm(z)/sqrt(BigFloat(length(z))))
        truth = BigFloat.(A)*oracle
        ground = BigFloat.(b)
        projected = BigFloat.(A)*BigFloat.(fit)
        println((condition=cond(X), coefficient_relative=Float64(norm(fit-oracle)/norm(oracle)),
                 exact_rmse=rms(truth-ground), rounded_rmse=rms(BigFloat.(A)*BigFloat.(Float64.(oracle))-ground),
                 fitted_rmse=rms(projected-ground), issued_rmse=rms(saved-ground),
                 fit_drift=rms(projected-truth), evaluation_drift=rms(saved-projected)))
    end
end
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) == 3 && first(ARGS) == "--audit" || error("usage: --audit CACHE RUN")
    audit(ARGS[2],ARGS[3])
end
end
