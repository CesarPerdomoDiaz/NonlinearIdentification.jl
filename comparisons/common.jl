# Independent of NonlinearIdentification's lag constructor, solver and simulator.
module Matched
using LinearAlgebra
export records, pool, expand, evaluate, verify_step, verify_final, oracle

const FIXTURES = joinpath(@__DIR__, "..", "test", "fixtures")
const LABELS = ["y1","y2","u1","u2","v1","u2*v1","y1*v1","y1*u1","u1^2","v1^2","1"]
const STEPS = split.(readlines(joinpath(FIXTURES, "forward_path.csv"))[2:end], ',')

function records()
    raw = readlines(joinpath(FIXTURES, "lagged.csv"))
    @assert raw[1] == "run,k,u,v,y"
    table = reduce(vcat, [permutedims(parse.(Float64, split(l, ','))) for l in raw[2:end]])
    return map(1:3) do i
        a = table[table[:, 1] .== i, :]
        @assert a[:,2] == 1:size(a,1)
        (y=a[:,5], u=a[:,3], v=a[:,4])
    end
end

function expand(M)
    a, _, c, d, e = eachcol(M)
    hcat(M, d .* e, a .* e, a .* c, c .^ 2, e .^ 2, ones(size(M,1)))
end

function design(r)
    y, u, v = r.y, r.u, r.v
    X = expand(hcat(y[2:end-1], y[1:end-2], u[2:end-1], u[1:end-2], v[2:end-1]))
    return X, y[3:end]
end

function pool(rs)
    blocks = design.(rs[1:2]) # Drop the warm-up in each trial before stacking.
    X, y = reduce(vcat, first.(blocks)), reduce(vcat, last.(blocks))
    @assert size(X) == (457,11) && length(y) == 457
    return X, y
end

function rollout(b, u, v, seed)
    @assert length(seed) == 2
    sim = [seed; zeros(length(u)-2)]
    for k in 3:length(u)
        a, c, d, e = sim[k-1], u[k-1], u[k-2], v[k-1]
        sim[k] = dot(b, [a, sim[k-2], c, d, e, d*e, a*e, a*c, c^2, e^2, 1.0])
        isfinite(sim[k]) || error("Divergence at test index $k")
    end
    return sim[3:end]
end

function evaluate(name, b, test; exact=true)
    @assert length(b) == length(LABELS) && all(isfinite, b)
    sim = rollout(b, test.u, test.v, test.y[1:2])
    X, y = design(test)
    @assert length(y) == 243
    one = X * b
    rms = (p -> norm(p .- y) / sqrt(length(y)))
    println(name, " one_step=", rms(one), " simulation=", rms(sim), " n=", length(y))
    println("  coefficients in dictionary order ", b)
    if !isempty(ARGS)
        path = joinpath(mkpath(only(ARGS)), name * ".csv")
        ispath(path) && error("Use a new directory. Already exists: $path")
        open(path, "w") do io
            println(io, "run,k,y,one_step,simulation")
            for k in eachindex(y)
                println(io, join((3,k+2,y[k],one[k],sim[k]), ','))
            end
        end
    end
    if exact
        @assert max(rms(sim), rms(one)) < 1e-10
    end
    return nothing
end

function verify_step(X, y, b, added, k, previous)
    rss = sum(abs2, X*b - y)
    err = (previous - rss) / sum(abs2,y)
    step = STEPS[k]
    println("step ", k, " ", LABELS[added], " ERR=", err, " RSS=", rss)
    @assert LABELS[added] == step[2]
    @assert abs(err - parse(Float64,step[3])) < 1e-10
    @assert abs(rss - parse(Float64,step[4])) < 1e-10
    return rss
end

function verify_final(b)
    expected = sort([only(findall(==(s[2]), LABELS)) for s in STEPS])
    @assert findall(x -> abs(x) > 1e-10, b) == expected
end

function oracle(X, y)
    s = Int[]
    b = zeros(size(X,2))
    rss = sum(abs2, y)
    for k in eachindex(STEPS)
        available = setdiff(axes(X,2), s)
        j = argmin(available) do i
            A = X[:,[s; i]]
            sum(abs2, A * (A \ y) - y)
        end
        push!(s, j)
        b[s] = X[:,s] \ y
        rss = verify_step(X, y, b, j, k, rss)
    end
    verify_final(b)
    return b
end

println("Julia ", VERSION, " ", Sys.KERNEL, " ", Sys.ARCH, " BLAS=", BLAS.get_config())
println("Dictionary ", join(LABELS,", "), " · fit records 1+2 · test record 3")
end
