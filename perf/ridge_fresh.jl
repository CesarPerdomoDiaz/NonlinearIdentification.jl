# Ridge fits that lost rank, scored on records whose sensor errors and rounding are drawn anew.
#   julia --project=REVISION --threads=4 perf/ridge_fresh.jl --measure FILE
#   julia --project=REVISION --threads=4 perf/ridge_fresh.jl --mirror FILE
# A number after FILE is the first of the 3,000 seeds, 1 without it.
#   julia --project=REVISION perf/ridge_fresh.jl --contributions
#   julia --project=. perf/ridge_fresh.jl --compare NEW_FILE OLD_FILE
# The true signals and the response stay. The score of a fit is the root of the mean penalized
# loss over 20 such records. With --mirror each design is fitted twice, to its response and to
# the response whose part along the lost directions has the other sign, and the score is the
# root of the mean over both. Synthetic data only, one integer seed for each design.
using LinearAlgebra, NonlinearIdentification, Printf, Random

const DESIGNS, REDRAWS = 3000, 20
relative(rng, size, n) = 1 .+ size .* randn(rng,n)

# Each family returns the type, a function that draws the recorded columns, the response,
# the ridge, whether a free constant is present and the number of idle inputs.
function gauges(rng)
    sensors, agree, n = rand(rng,2:4), rand(rng,(3e-7,6e-7,1e-6,1.5e-6,3e-6)), 60
    pressure = 1e5 .* relative(rng,0.3,n)
    strain = 1e-6 .* relative(rng,0.3,n)
    draw(r) = reduce(hcat,[v .* relative(r,agree,n) for v in [fill(pressure,sensors);fill(strain,2)]])
    Float32, draw, pressure ./ 1e5 .+ strain ./ 1e-6 .+ 0.05 .* randn(rng,n), 1e-6, false, 0
end
function groups(rng)
    T, n = rand(rng,(Float32,Float32,Float64)), rand(rng,(12,60,200))
    agree = eps(T)*exp10(log10(60.0)*rand(rng))
    signals, y = Vector{Float64}[], 0.05 .* randn(rng,n)
    for g in 1:rand(rng,2:4)
        a = rand(rng,(1.0,1.0,0.0)) .+ rand(rng,(0.3,0.05)) .* randn(rng,n)
        unit = exp10((T === Float32 ? 10 : 20)*(rand(rng)-0.5))
        y .+= rand(rng,(1.0,-1.0,0.3)) .* a
        append!(signals,[rand(rng,(1.0,1.0,2.0^-10))*unit .* a for _ in 1:(g == 1 ? rand(rng,2:3) : rand(rng,1:2))])
    end
    signals = shuffle(rng,signals)
    draw(r) = reduce(hcat,[v .* relative(r,agree,n) for v in signals])
    T, draw, y, exp10(rand(rng,-14:2:2)), rand(rng,(false,false,true)), rand(rng,(0,0,2,8))
end
function pressures(rng; exact=false)
    n, ratio = 100, exp10(rand(rng,(-2.0,-3.0,-3.5,-4.0)))
    agree, ridge = exp10(-7.5+1.7rand(rng)), exp10(rand(rng,-10:2:-2))
    one = 1e5 .* relative(rng,rand(rng,(0.1,0.01)),n)
    difference = 1e5*ratio .* relative(rng,0.5,n)
    two, bar = one .- difference, rand(rng,(1.0,1e-5))
    sides(r) = [one .* (exact ? 1.0 : relative(r,agree,n)) bar .* one .* relative(r,agree,n)],
               [two .* (exact ? 1.0 : relative(r,agree,n)) bar .* two .* relative(r,agree,n)]
    draw(r) = reduce(hcat,sides(r))
    Float32, draw, difference ./ (1e5*ratio) .+ rand(rng,(0.05,0.01,0.003)) .* randn(rng,n), ridge, false, 0
end
function steady(rng)
    T, n = rand(rng,(Float32,Float32,Float32,Float64)), rand(rng,(40,100,300))
    signals, y = Vector{Float64}[], rand(rng,(0.0,5.0)) .+ 0.05 .* randn(rng,n)
    for _ in 1:rand(rng,1:4)
        h = randn(rng,n)
        push!(signals,rand(rng,(293.15,50.0,101325.0,48.1,1.0,2.4e4)) .* (1 .+ eps(T)*exp10(4rand(rng)) .* h))
        y .+= rand(rng,(1.0,-1.0,0.5)) .* h
    end
    for _ in 1:rand(rng,0:2)
        h = randn(rng,n)
        push!(signals,rand(rng,(1.0,1e-3,1e3)) .* h)
        y .+= h
    end
    draw(r) = reduce(hcat,[v .* relative(r,eps(T)/2,n) for v in signals])
    T, draw, y, exp10(rand(rng,-14:2:-2)), true, rand(rng,(0,0,2,6))
end
function totals(rng)
    channels = rand(rng,(8,15,30,60,90,120))
    n = 2channels+60
    X = rand(rng,(1.0,1.0,0.0)) .+ rand(rng,(0.3,0.05)) .* randn(rng,n,channels)
    weights = exp10.(-rand(rng,0:4) .* rand(rng,channels))
    signals = [X X*weights]
    y = signals[:,end] ./ norm(weights)
    y .+= 0.05*norm(y .- sum(y)/n)/sqrt(n) .* randn(rng,n)
    draw(r) = signals .* (1 .+ eps(Float32)/2 .* randn(r,size(signals)...))
    Float32, draw, y, exp10(rand(rng,-6:2:4)), false, rand(rng,(0,0,20))
end
const FAMILIES = ["sensors and gauges" => gauges, "random groups" => groups,
                  "pressure difference, errors on all" => pressures,
                  "steady sensors beside a constant" => steady, "totals of channels" => totals,
                  "pressure difference, one exact record" => rng -> pressures(rng;exact=true)]

# The response with the other sign along the left singular vectors of the lost directions.
function mirrored(X, z, lost)
    A = big.(X)
    Y = A ./ transpose([norm(c) for c in eachcol(A)])
    V = big.(svd(Float64.(Y);full=true).V[:,end-lost+1:end])
    gram = Y'Y+big(1e-60)*I
    for _ in 1:30
        V = Matrix(qr(gram\V).Q)[:,1:lost]
    end
    # Exact copies have no left vector.
    F = qr(Y*V,ColumnNorm())
    kept = count(j -> abs(F.R[j,j]) > eps(eltype(X))/1000,1:lost)
    kept == 0 && return z
    Q = Matrix(F.Q)[:,1:kept]
    eltype(z).(z-2Q*(Q'z))
end

function score(k, seed; mirror=false)
    rng = Xoshiro(1_000_000k+500_000mirror+seed)
    T, draw, response, ridge, free, idle = last(FAMILIES[k])(rng)
    n, y = length(response), T.(response)
    record() = [T.(draw(rng)) zeros(T,n,idle)]
    X = record()
    p = size(X,2)
    spec = NARX([[constant() for _ in 1:free];[U(0,j) for j in 1:p]];contemporaneous=1:p)
    solve(y) = only(fit(spec,Experiment(y,permutedims(X),1.0),LeastSquares(;ridge)).equations)
    W = T === Float64 ? BigFloat : Float64
    records = [W.(record()) for _ in 1:REDRAWS]
    function loss(e, y)
        slopes = W.(e.coefficients[free+1:end])
        level = free ? W(e.coefficients[1]) : zero(W)
        sum(A -> sum(abs2,A*slopes .+ level .- W.(y)),records)/REDRAWS + ridge*sum(abs2,slopes)
    end
    e = solve(y)
    total, live = loss(e,y), p-idle+free
    if mirror && e.rank < live
        other = mirrored([ones(T,n,free) X[:,1:p-idle]],y,live-e.rank)
        total = (total+loss(solve(other),other))/2
    end
    e.rank, live, Float64(sqrt(total)/norm(W.(y)))
end

function measure(file, before=0; mirror=false)
    BLAS.set_num_threads(1)
    open(file,"w") do io
        for k in eachindex(FAMILIES)
            out = Vector{Any}(undef,DESIGNS)
            Threads.@threads :dynamic for seed in 1:DESIGNS
                out[seed] = score(k,before+seed;mirror)
            end
            foreach(seed -> println(io,join((k,before+seed,out[seed]...),",")),1:DESIGNS)
        end
    end
end

function compare(new, old)
    rows(file) = [parse.(Float64,split(l,",")) for l in eachline(file)]
    a, b = rows(new), rows(old)
    @assert [r[[1,2,4]] for r in a] == [r[[1,2,4]] for r in b]
    for k in eachindex(FAMILIES)
        kept = [(x[5],y[5]) for (x,y) in zip(a,b) if x[1] == k && x[3] < x[4] && y[3] < y[4]]
        n, d = length(kept), [log(x/y) for (x,y) in kept]
        average = sum(d)/n
        deviation = sqrt(sum(abs2,d .- average)/(n-1)/n)
        worse, better = count(>(log(1.1)),d), count(<(-log(1.1)),d)
        s = 1.96^2
        wilson = (worse/n+s/2n+1.96sqrt(worse/n*(1-worse/n)/n+s/4n^2))/(1+s/n)
        @printf("%-38s %5d designs, mean log ratio %+.5f, 95 %% interval %+.5f to %+.5f, more than 10 %% worse %d (limit %.2f %%), better %d, ratio %.3g to %.3g\n",
                first(FAMILIES[k]),n,average,average-1.96deviation,average+1.96deviation,worse,100wilson,better,exp(minimum(d)),exp(maximum(d)))
    end
end

# Size of single contributions relative to the response, on 700 designs, 100 with totals.
function contributions()
    BLAS.set_num_threads(1)
    sizes = Float64[]
    for k in eachindex(FAMILIES), seed in 1:(k == 5 ? 100 : 700)
        T, draw, response, ridge, free, idle = last(FAMILIES[k])(Xoshiro(1_000_000k+seed))
        n, y = length(response), T.(response)
        X = [T.(draw(Xoshiro(seed))) zeros(T,n,idle)]
        p = size(X,2)
        spec = NARX([[constant() for _ in 1:free];[U(0,j) for j in 1:p]];contemporaneous=1:p)
        e = only(fit(spec,Experiment(y,permutedims(X),1.0),LeastSquares(;ridge)).equations)
        e.rank < p-idle+free || continue
        A = [ones(BigFloat,n,free) big.(X)]
        push!(sizes,maximum(j -> norm(A[:,j])*abs(e.coefficients[j]),axes(A,2))/norm(big.(y)))
    end
    @printf("%d designs that lost rank, a contribution above 1e3 times the response in %d, above 1e6 times in %d\n",
            length(sizes),count(>(1e3),sizes),count(>(1e6),sizes))
end

setprecision(BigFloat,256)
ARGS[1] == "--contributions" ? contributions() :
ARGS[1] == "--compare" ? compare(ARGS[2],ARGS[3]) :
    measure(ARGS[2],parse(Int,get(ARGS,3,"1"))-1;mirror=ARGS[1] == "--mirror")
