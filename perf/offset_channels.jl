# Small responses on a large constant level: what standardizing loses and what
# subtracting the level before storing the record recovers. Synthetic records.
# julia --project=. perf/offset_channels.jl
using NonlinearIdentification, Printf, Random, Statistics

const LAW = NARX([constant(),U(1),U(2)])
const CASES = (("oscillator, Hz, Float64",Float64,1e7,1e-6), ("pressure, Pa, Float32",Float32,101325.0,0.012))

# y = level + size*(0.8u[k-1] - 0.5u[k-2])/0.94, so size is the RMS response. The sensor adds 1 % noise.
function record(T, level, size, seed; n=240, shift=0.0)
    rng = Xoshiro(seed)
    u = randn(rng,n)
    clean = [k < 3 ? 0.0 : size*(0.8u[k-1]-0.5u[k-2])/hypot(0.8,0.5) for k in 1:n]
    y = (level .- shift) .+ clean .+ 0.01size .* randn(rng,n)
    (; trial=Experiment(T.(y),T.(u),1.0;id="r$seed"), clean)
end

# RMS difference from the noise-free response of a new record.
function test_error(T, level, size, run; preprocess, shift)
    train = [record(T,level,size,100run+k;shift).trial for k in 1:4]
    fresh = record(T,level,size,100run+50;shift)
    model = fitdirect(LAW,train;horizon=1,preprocess)
    p = predict(model,fresh.trial)
    wrong = (Float64.(p.values[1,p.valid]) .- (level-shift)) .- fresh.clean[p.valid]
    sqrt(mean(abs2,wrong)), only(model.model.equations).warnings
end

function main(; runs=20)
    println("median test error of $runs runs")
    @printf("%-26s %14s %18s %24s\n","output","standardized","not standardized","level subtracted first")
    for (name,T,level,size) in CASES
        ways = ((:standardize,0.0),(:none,0.0),(:standardize,level))
        results = [[test_error(T,level,size,run;preprocess,shift) for run in 1:runs] for (preprocess,shift) in ways]
        @printf("%-26s %14.1e %18.1e %24.1e\n",name,(median(first.(r)) for r in results)...)
        flagged = [count(x -> :variation_ignored in x[2],r) for r in results]
        println("  runs that warn :variation_ignored  ",join(flagged,"  "))
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
