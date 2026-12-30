# How close to the minimum of the penalized loss is a ridge fit that lost rank? Synthetic designs only.
# julia --project=. --threads=4 perf/ridge_rank.jl
# Reference: normal equations in columns of unit length, 1024-bit arithmetic, without the package.
# Each problem has its own integer seed, so the output does not depend on the number of threads.
using LinearAlgebra, NonlinearIdentification, Printf, Random
const NI = NonlinearIdentification
setprecision(BigFloat,1024)

loss(X, y, w, b) = sum(abs2,y-X*b) + sum(w.*abs2.(b))
function minimizer(X, y, w)
    s = [sqrt(sum(abs2,X[:,j])+w[j]) for j in axes(X,2)]
    A = X./transpose(s)
    (cholesky(Hermitian(transpose(A)*A+Diagonal(w./s.^2)))\(transpose(A)*y))./s
end
# Independent columns, half of them with a level, then columns that depend on them.
function problem(T, seed, terms, copies, span)
    rng = Xoshiro(seed)
    p = rand(rng,terms)
    k = rand(rng,1:min(3,p-1))
    n = rand(rng,(p+2,3p,150))
    A = randn(rng,n,p) .+ rand(rng,(0.0,3.0),1,p)
    unit = copies ? 2.0.^rand(rng,-span:span,p) : 10.0.^(span*log10(2).*(2 .*rand(rng,p).-1))
    A = T.(A.*unit')
    for j in p-k+1:p
        i, l = rand(rng,1:p-k), rand(rng,1:p-k)
        x, z = Float64.(A[:,i])./unit[i], Float64.(A[:,l])./unit[l]
        A[:,j] = unit[j].*(copies ? x : rand(rng,(3.7x,x.+z,x.-0.3.*z,x.+rand(rng).*eps(T).*randn(rng,n))))
    end
    free = rand(rng,Bool)
    y = Float64.(A)*(randn(rng,p)./unit) .+ rand(rng,(1.0,1e-3)).*randn(rng,n)
    ridge = 10.0^(12rand(rng)-10)*rand(rng,(1.0,minimum(abs2,unit),maximum(abs2,unit)))
    s = NARX(free ? [constant();[U(0,j) for j in 1:p]] : [U(0,j) for j in 1:p];contemporaneous=1:p)
    s, Experiment(T.(y),permutedims(A),1.0), ridge, free
end
online(s, d, ridge) = (o = OnlineQR(s,d); push!(o,d); fit(o,LeastSquares(;ridge)))
# Excess of the loss over its minimum for each route, relative to the minimum.
function excess(T, args...)
    s, d, ridge, free = problem(T,args...)
    D = designmatrix(s,d)
    X, y = BigFloat.(D.X), BigFloat.(D.y)
    w = [free && j == 1 ? big(0.0) : big(ridge) for j in axes(X,2)]
    best = loss(X,y,w,minimizer(X,y,w))
    routes = Any[() -> fit(s,d,LeastSquares(;ridge,method);blockrows) for method in (:auto,:qr,:svd) for blockrows in (0,11)]
    push!(routes,() -> online(s,d,ridge))
    out = Tuple{Float64,Bool,Bool}[]
    for g in routes
        q = only(g().equations)
        e = loss(X,y,w,BigFloat.(q.coefficients)) - best
        :rank_deficient in q.warnings || continue
        # Differences that rounding of the response explains do not count.
        push!(out,(e/best,e > 1e4*(eps(T)*norm(y))^2,true))
    end
    out
end
function each(f, items)
    out = Vector{Any}(undef,length(items))
    Threads.@threads :dynamic for i in eachindex(items); out[i] = f(items[i]); end
    [x for x in out]
end

BLAS.set_num_threads(1)
println("Time of one ridge fit of 1000 rows with a copy, median of 5. Units further apart than 2^40 need BigFloat")
for terms in (10,30,100), span in (12,13)
    rng = Xoshiro(20271399)
    X = randn(rng,1000,terms)
    X[:,2] = X[:,1] .* 10.0^span
    d = Experiment(vec(sum(X[:,[1;3:terms]];dims=2)) .+ 0.1 .* randn(rng,1000),permutedims(X),1.0)
    s = NARX([U(0,j) for j in 1:terms];contemporaneous=1:terms)
    once() = @elapsed fit(s,d,LeastSquares(ridge=1e-3))
    once()
    @printf("  %3d terms, units 1e%d apart: %.4f s\n",terms,span,sort([once() for _ in 1:5])[3])
end
println("Exact copies of a channel in units up to 1e18 apart")
for T in (Float64,Float32), terms in (2:6,10:30)
    r = reduce(vcat,each(s -> excess(T,s,terms,true,30),(terms == 2:6 ? 610_001 : 620_001) .+ (0:299)))
    @printf("  %s, %d to %d terms: %d fits lost rank, loss above the minimum by at most %.1e of it\n",T,extrema(terms)...,length(r),maximum(first,r))
end
println("Nearly equal or nearly dependent terms, units up to 1e12 apart")
for T in (Float64,Float32), terms in (2:6,10:30)
    r = filter(!isempty,each(s -> excess(T,s,terms,false,20),(terms == 2:6 ? 630_001 : 640_001) .+ (0:999)))
    limit = T === Float64 ? 1e-6 : 1e-2
    over(x) = count(q -> any(e -> e[2] && e[1] > x,q),r)
    @printf("  %s, %d to %d terms: %d problems lost rank. Loss too high by more than %.0e: %d, 10%%: %d, 100%%: %d\n",
            T,extrema(terms)...,length(r),limit,over(limit),over(0.1),over(1.0))
end
