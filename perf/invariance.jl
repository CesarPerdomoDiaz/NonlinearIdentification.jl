# Do results depend on things that must not matter? Synthetic records only.
# julia --project=. perf/invariance.jl COUNT SEED
# Each problem has three records of unequal length from an equation with two inputs and noise. The same
# records go through the package again in single precision, with inputs or outputs in another unit, in
# another order, with the channels swapped, with another clock, and beside an output of their own. Compared
# are predictions one and five steps ahead, free runs, selections, stop reasons, ranks, warnings, diagnostics,
# metrics, t ratios of both kinds of standard errors, design reports, direct fits, ELS, instruments, `tune`,
# `compare_direct` and `refine`. The tolerance is 2e-3 for single precision and 1e-7 otherwise, relative to
# the largest value. The exit code is 1 if a result differs.
module Invariance
using NonlinearIdentification, Random

# A refusal is a result too.
function attempt(f)
    try
        Base.CoreLogging.with_logger(f,Base.CoreLogging.NullLogger())
    catch err
        err isa EstimationError ? err.reason : err isa ArgumentError ? :argument : rethrow()
    end
end
number(x) = Float64.(vec(collect(x)))

# What a user reads, with outputs in the unit `c`, input channels `perm` and the records in `order`.
function results(rs; c=1.0, perm=(1,2), extra=false, order=1:3)
    out = Dict{String,Any}()
    a, b = U(1,perm[1]), U(1,perm[2])
    linear = [Y(1),Y(2),a,U(2,perm[1]),b]
    products = [linear;a*b;Y(1)*a;a^2]
    spec(t) = NARX(extra ? [t,[Y(1,2),U(1,1)]] : t)
    d = rs[findfirst(==(1),order)]
    path(p) = number(p.values[1,:])./c
    for (name,t) in ("linear" => linear,"products" => products),
        (method,solver) in ("auto" => LeastSquares(),"svd" => LeastSquares(method=:svd),"frols" => FROLS(max_terms=4)),
        weighting in (:rows,:records), blockrows in (0,97)
        k = "$name, $method, $weighting, $blockrows: "
        m = attempt(() -> fit(spec(t),rs,solver;weighting,blockrows))
        m isa Model || (out[k] = m; continue)
        q = m.equations[1]
        out[k*"equation"] = (q.selected,q.stop,q.rank_range,sort(q.warnings))
        p = predict(m,d)
        out[k*"one step"], out[k*"five steps"] = path(p), path(predict(m,d;horizon=5))
        r = attempt(() -> simulate(m,d.u;history=prefix(d,m.warmup)))
        out[k*"free"] = r isa Prediction ? path(r) : r
        weighting === :rows && iszero(blockrows) || continue
        out[k*"diagnostics"] = number([maximum(abs,x) for x in values(diagnostics(p,d))
            if x isa AbstractVector{<:Real} && !isempty(x) && all(isfinite,x)])
        out[k*"metrics"] = number(first(metrics(p,d)).fit)
    end
    for (name,f) in ("ols" => () -> ols_uncertainty(spec(linear),rs;output=1),
                     "hac" => () -> hac_uncertainty(spec(linear),rs;lags=5,output=1))
        u = attempt(f)
        out[name] = u isa NamedTuple ? number(u.coefficients./u.stderr) : u
    end
    r = design_report(spec(products),rs;output=1)
    out["report"], out["report, rank"] = number([r.condition;r.singular_values]), (r.rank_range,r.warnings)
    q = attempt(() -> fitdirect(spec(linear),rs;horizon=3,preprocess=:standardize))
    out["direct"] = q isa DirectModel ? path(predict(q,d)) : q
    extra && return out
    e = attempt(() -> fit(NARX([linear;E(1)]),rs,ELS()))
    out["els"] = e isa NamedTuple ? path(predict(e.model,d)) : e
    e isa NamedTuple && (out["els, state"] = (e.converged,e.reason,sort(e.warnings)))
    v = attempt(() -> fitiv(NARX([a,U(2,perm[1]),b]),rs;instruments=[a,U(2,perm[1]),b,U(2,perm[2]),U(3,perm[1])]))
    out["iv"] = v isa NamedTuple ? path(predict(v.model,d)) : v
    v isa NamedTuple && (out["iv, cosines"] = number(v.canonical_cosines); out["iv, warnings"] = v.warnings)
    choices = [(NARX(linear),LeastSquares()),(NARX(products),LeastSquares()),(NARX(products),FROLS(max_terms=3)),(NARX([Y(1),b]),LeastSquares())]
    t = tune(choices,rs;objective=:simulation)
    out["tune"], out["tune, loss"] = t.best, number([h.loss for h in t.history])./c
    t = compare_direct((;a=NARX(linear),b=NARX([Y(1),b])),rs;horizon=2,preprocess=:standardize)
    out["compare"], out["compare, loss"] = t.chosen, number([h.loss for h in t.summary])./c
    r = attempt(() -> refine(fit(NARX(linear),rs),rs;objective=:simulation))
    out["refine"] = r isa NamedTuple ? path(predict(r.model,d)) : r
    out
end

function signals(seed)
    rng = Xoshiro(seed)
    lengths, level, noise, a = rand(rng,120:400,3), rand(rng,(0.0,0.0,5.0)), rand(rng,(0.02,0.3)), rand(rng,(0.3,0.8,-0.5))
    map(lengths) do n
        u, y, e = [randn(rng,1,n);0.5randn(rng,1,n).+level], zeros(n), noise*randn(rng,n)
        for k in 3:n
            y[k] = a*y[k-1]-0.1y[k-2]+u[1,k-1]+0.4u[2,k-1]+0.2u[1,k-1]*u[2,k-1]+e[k]+0.3e[k-1]
        end
        (;y,u,other=randn(rng,n))
    end
end
function record(r, i; T=Float64, units=[1.0,1.0], c=1.0, swap=false, extra=false, Ts=1.0, start=nothing)
    u = T.(r.u.*units)[swap ? [2,1] : [1,2],:]
    y = T.(extra ? [c.*r.y';r.other'] : c.*r.y')
    isnothing(start) ? Experiment(y,u,Ts;id="r$i") : Experiment(y,u,Ts;id="r$i",timestamps=start.+Ts.*(0:size(y,2)-1))
end
function agree(a::Vector{Float64}, b, tol)
    b isa Vector{Float64} && length(a) == length(b) || return false
    size_ = maximum(abs,filter(isfinite,a);init=0.0)
    all(isequal(x,y) || abs(x-y) <= tol*size_ for (x,y) in zip(a,b))
end
agree(a, b, tol) = isequal(a,b)

function main(number_, seed0)
    compared, differs = Dict{String,Int}(), 0
    for seed in seed0+1:seed0+number_
        raw = signals(seed)
        again(;kw...) = [record(r,i;kw...) for (i,r) in enumerate(raw)]
        base = results(again())
        for (name,tol,f) in (("single precision",2e-3,() -> results(again(T=Float32))),
                ("units of the inputs",1e-7,() -> results(again(units=[2.0^12,2.0^-9]))),
                ("unit of the output",1e-7,() -> results(again(c=2.0^11);c=2.0^11)),
                ("order of the records",1e-7,() -> results([record(raw[i],i) for i in (3,1,2)];order=(3,1,2))),
                ("order of the channels",1e-7,() -> results(again(swap=true);perm=(2,1))),
                ("clock",1e-7,() -> results([record(r,i;Ts=0.02,start=1000.0i) for (i,r) in enumerate(raw)])),
                ("a second output",1e-7,() -> results(again(extra=true);extra=true)))
            for (k,v) in f()
                compared[name] = get(compared,name,0)+1
                agree(base[k],v,tol) && continue
                differs += 1
                differs <= 20 && println("seed $seed, $name, $k: ",first(string(base[k]),120)," and ",first(string(v),120))
            end
        end
    end
    println("seeds $(seed0+1) to $(seed0+number_), $(sum(values(compared))) results compared, $differs differ")
    foreach(k -> println("  $k: ",compared[k]),sort!(collect(keys(compared))))
    exit(iszero(differs) ? 0 : 1)
end
end
length(ARGS) == 2 || error("usage: invariance.jl COUNT SEED")
Invariance.main(parse(Int,ARGS[1]),parse(Int,ARGS[2]))
