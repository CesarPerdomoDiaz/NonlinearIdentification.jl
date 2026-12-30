# Ridge fits of records with few samples: groups of nearly equal sensors in unlike units.
#   julia --project=REVISION --threads=4 perf/ridge_short.jl --measure FILE [FIRSTSEED]
#   julia --project=. perf/ridge_short.jl --compare NEW_FILE OLD_FILE
#   julia --project=. --threads=4 perf/ridge_short.jl --wide [FIRSTSEED]
# Two scores for each fit, both relative to the response. The first is the root of the mean
# penalized loss on 20 records with the same signals and new sensor errors. The second is the
# error on 200 samples with new signals and new errors, without noise in the response.
# --wide compares wide records without such groups, and totals of channels, with the exact
# minimum of the penalized loss. Synthetic data only, one integer seed for each design.
using LinearAlgebra, NonlinearIdentification, Printf, Random

const DESIGNS = 3000
const KINDS = ("more samples than quantities", "at most as many as quantities", "as many as terms, or one or two more")
gains(X, y, ridge) = only(fit(NARX([U(0,j) for j in axes(X,2)];contemporaneous=axes(X,2)),
                              Experiment(y,permutedims(X),1.0),LeastSquares(;ridge)).equations)

# Two to six quantities with two to four sensors each that agree to 1 to 60 machine epsilon.
# The first two kinds have fewer samples than terms.
function score(kind, seed)
    rng = Xoshiro(1_000_000kind+seed)
    T, quantities = rand(rng,(Float32,Float32,Float64)), rand(rng,2:6)
    sensors = rand(rng,2:4,quantities)
    p = sum(sensors)
    n = rand(rng,kind == 1 ? (quantities+1:p-1) : kind == 2 ? (2:quantities) : (p:p+2))
    agree = eps(T)*exp10(log10(60.0)*rand(rng))
    unit = exp10.((T === Float32 ? 10 : 20) .* (rand(rng,quantities) .- 0.5))
    gain, level, spread = rand(rng,(1.0,-1.0,0.3),quantities), rand(rng,(1.0,1.0,0.0),quantities), rand(rng,(0.3,0.05),quantities)
    owner = shuffle(rng,reduce(vcat,[fill(q,sensors[q]) for q in 1:quantities]))
    signals(n) = level' .+ spread' .* randn(rng,n,quantities)
    record(A) = T.(A[:,owner] .* unit[owner]' .* (1 .+ agree .* randn(rng,size(A,1),p)))
    ridge = exp10(rand(rng,-14:2:2))
    A = signals(n)
    X, y = record(A), T.(A*gain .+ 0.05 .* randn(rng,n))
    W = T === Float64 ? BigFloat : Float64
    e = gains(X,y,ridge)
    c = W.(e.coefficients)
    loss = sum(_ -> sum(abs2,W.(record(A))*c-y),1:20)/20+ridge*sum(abs2,c)
    later = signals(200)
    kind, seed, p, e.rank, Float64(sqrt(loss)/norm(W.(y))), Float64(norm(W.(record(later))*c-later*gain)/norm(later*gain))
end
function measure(file, before)
    out = Matrix{Any}(undef,DESIGNS,length(KINDS))
    Threads.@threads :dynamic for i in CartesianIndices(out)
        out[i] = score(i[2],before+i[1])
    end
    open(io -> foreach(r -> println(io,join(r,",")),out),file,"w")
end
function compare(new, old)
    rows(file) = [parse.(Float64,split(l,",")) for l in eachline(file)]
    a, b = rows(new), rows(old)
    @assert [r[1:3] for r in a] == [r[1:3] for r in b]
    for kind in eachindex(KINDS), (column,name) in ((5,"new errors"),(6,"new signals"))
        # Differences below a thousandth of the response do not count.
        d = [log(max(x[column],1e-3)/max(y[column],1e-3)) for (x,y) in zip(a,b) if x[1] == kind && x[4] < x[3] && y[4] < y[3]]
        n = length(d)
        average = sum(d)/n
        deviation = sqrt(sum(abs2,d .- average)/(n-1)/n)
        worse, better = count(>(log(1.1)),d), count(<(-log(1.1)),d)
        share = (worse-better)/n
        error = sqrt(((worse+better)/n-share^2)/n)
        @printf("%-37s %-11s %4d designs, mean log ratio %+.4f to %+.4f, more than 10 %% worse %3d, better %3d, difference of shares at most %+.2f %%, ratio %.3g to %.3g\n",
                KINDS[kind],name,n,average-1.96deviation,average+1.96deviation,worse,better,100(share+1.96error),exp(minimum(d)),exp(maximum(d)))
    end
end

# Excess of the root of the penalized loss over the exact minimum, relative to the response and
# to the limit of the rank decision. Beside a pair of sensors at that limit the reference has
# one gain for the pair.
function excess(X, y, ridge, M=Matrix(1.0I,size(X,2),size(X,2)))
    A, z, p = big.(X), big.(y), size(X,2)
    B = [A*M;sqrt(big(ridge))*M]
    scale = [norm(c) for c in eachcol(B)]
    B = B ./ scale'
    root(c) = sqrt(sum(abs2,A*c-z)+ridge*sum(abs2,c))
    best = root(M*((cholesky(Symmetric(B'B)) \ (B'*[z;zeros(p)])) ./ scale))
    limit = p*eps(eltype(X))*opnorm(Float64.(X) ./ [norm(Float64.(c)) for c in eachcol(X)]')
    e = gains(X,y,ridge)
    @assert e.rank < p
    Float64((root(big.(e.coefficients))-best)/norm(z)), limit
end
function wide(before)
    report(name, r) = @printf("%-62s largest excess %.1e of the response, %.2f times the rank limit\n",name,maximum(first,r),maximum(x -> x[1]/x[2],r))
    function each(f)
        out = Vector{Any}(undef,24)
        Threads.@threads :dynamic for i in 1:24; out[i] = f(Xoshiro(before+i)); end
        out
    end
    for T in (Float32,Float64), (n,p) in ((10,20),(15,60),(30,60),(50,60)), ridge in (1e-8,1e-4,1e-2,1.0)
        report("$T, $n samples of $p terms, ridge $ridge",each() do rng
            unit = exp10.(4 .* rand(rng,p) .- 2)
            X = randn(rng,n,p)
            excess(T.(X .* unit'),T.(X[:,1] .+ 0.3 .* randn(rng,n)),ridge)
        end)
    end
    for channels in (30,120), pair in (false,true), ridge in (1e-2,1.0,100.0)
        report("Total of $channels channels"*(pair ? " beside a pair" : "")*", half as many samples, ridge $ridge",each() do rng
            n = channels÷2
            X = 1 .+ 0.3 .* randn(rng,n,channels)
            weights = exp10.(-rand(rng,(0,3)) .* rand(rng,channels))
            total = X*weights
            X, y, M = Float32.([X total]), total ./ norm(weights) .+ 0.05 .* randn(rng,n), Matrix(1.0I,channels+1,channels+1)
            if pair
                level = 1 .+ 0.3 .* randn(rng,n)
                limit = (channels+3)*eps(Float32)*opnorm(Float64.(X) ./ [norm(Float64.(c)) for c in eachcol(X)]')
                X = [X Float32.([level level .* (1 .+ sqrt(2)*limit*exp10(-0.5rand(rng)) .* randn(rng,n))] .* rand(rng,(1e5,1.0,1e-3)))]
                y .+= level
                M = [M zeros(channels+1);zeros(2,channels+1) fill(0.5,2)]
            end
            excess(X,Float32.(y),ridge,M)
        end)
    end
end

setprecision(BigFloat,256)
BLAS.set_num_threads(1)
before(k) = parse(Int,get(ARGS,k,"1"))-1
ARGS[1] == "--compare" ? compare(ARGS[2],ARGS[3]) :
    ARGS[1] == "--wide" ? wide(before(2)) : measure(ARGS[2],before(3))
