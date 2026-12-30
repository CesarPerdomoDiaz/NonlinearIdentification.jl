# Lags of a slow temperature in kelvin in a Float32 record, when the response follows its rate of
# change. How often the fit loses that rate with the direction that the rank decision drops,
# and which change of the record helps. Synthetic records.
# julia --project=. --threads=4 perf/slow_rate.jl
using LinearAlgebra, NonlinearIdentification, Printf, Random

const LOOPS = 10
# A smooth change with `step` kelvin root mean square per sample, beside current loops in ampere.
function record(step, seed; n=150)
    rng = Xoshiro(seed)
    rate, v, w = zeros(n+200), 0.0, 0.0
    for i in eachindex(rate)
        w = 0.9w+randn(rng)
        v = 0.9v+w
        rate[i] = v
    end
    rate = rate[201:end] ./ (norm(rate[201:end])/sqrt(n))
    warm = 300 .+ step .* cumsum(rate)
    current = 0.012 .+ 0.003 .* randn(rng,n,LOOPS)
    y = 0.05 .* randn(rng,n)
    y[2:n] .+= 2 .* rate[1:n-1] .+ (current[1:n-1,:] .- 0.012)*randn(rng,LOOPS) ./ (0.003sqrt(LOOPS))
    y, [warm current]
end
# Residual over the deviation of the response, and whether rank was lost.
function residual(y, X, lags, ridge; standard=false)
    spec = NARX([constant();[U(l,1) for l in 1:lags];[U(1,j) for j in 2:LOOPS+1]])
    d = Experiment(y,permutedims(X),1.0)
    standard && (d = standardize(fit_scaling(d),d))
    m = fit(spec,d,LeastSquares(;ridge))
    D = designmatrix(spec,d)
    z = Float64.(D.y)
    e = only(m.equations)
    norm(Float64.(D.X)*Float64.(e.coefficients)-z)/norm(z .- sum(z)/length(z)), e.rank < length(e.terms)
end
function compare(step, lags, seed)
    y, X = record(step,seed)
    single, stored = Float32.(y), Float32.(X)
    exact = residual(y,X,lags,0.0)[1]
    ridges = [0.0;exp10.(-14:2:0)]
    raw = [residual(single,stored,lags,r) for r in ridges]
    lost = any(last,raw)
    # The best residual over all ridges, so another choice of the ridge cannot help.
    best(Z; standard=false) = minimum(first(residual(single,Z,lags,r;standard)) for r in ridges)
    bad(r) = r > exact+0.05
    stored_best = minimum(first,raw)
    lost, bad(stored_best), bad(best(stored ./ [300f0 fill(0.012f0,1,LOOPS)])), bad(best(stored .- [300f0 zeros(Float32,1,LOOPS)])), bad(best(stored;standard=true)), stored_best, exact
end

BLAS.set_num_threads(1)
println("kelvin per sample, lags: records of 500 that lost rank, residual more than 0.05 of the deviation above that of the Float64 record: as stored, divided by 300 K, minus 300 K, standardized. Then the largest residual as stored and of the Float64 record")
for step in (0.001,0.003,0.01,0.03), lags in (2,3,6)
    out = Vector{NTuple{7,Float64}}(undef,500)
    Threads.@threads :dynamic for s in eachindex(out); out[s] = compare(step,lags,s); end
    @printf("%.3f K, %d lags: %3.0f, %3.0f, %3.0f, %3.0f, %3.0f, %.2f, %.2f\n",step,lags,(sum(x -> x[i],out) for i in 1:5)...,maximum(x -> x[6],out),maximum(last,out))
end
