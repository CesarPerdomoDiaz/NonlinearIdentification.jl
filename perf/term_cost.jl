# Time and memory of fits, reports, selections and online updates for small dictionaries: linear
# terms, quadratic ones, four sines and an on/off function, on raw and standardized records.
#
#   julia --project=. -O1 --threads=1 perf/term_cost.jl
#
# Each line has the case, the route, the least time of several runs (ms, or us for an online sample)
# and what one run allocates (kB, or bytes for an online sample). To compare two versions, copy both
# in the same way, run them in turn three times on a quiet machine and take the least of each line.
module TermCost
using LinearAlgebra, NonlinearIdentification, Random

best(f,k) = (f(); 1e3minimum(@elapsed(f()) for _ in 1:k))
allocated(f) = (f(); (@allocated f())/1e3)
function smooth(rng,n)
    x = randn(rng,n)
    for k in 2:n
        x[k] = 0.9x[k-1]+0.43x[k]
    end
    return x
end

function cases(rng,T,n)
    record = Experiment(T.(smooth(rng,n)),T.(permutedims([smooth(rng,n) smooth(rng,n)])),1.0)
    scaled = standardize(fit_scaling(record),record)
    valve = Experiment(record.y,[T.(rand(rng,0:1,1,n));record.u],1.0)
    linear = NARX([[Y(1),Y(2)];[U(l,1) for l in 1:6]])
    quadratic = NARX(ylags=1:2,ulags=[1:2,1:1],basis=PolynomialBasis(2))
    sine = NARX([[Y(1),Y(2),U(1,1),constant()];[basis(Symbol(:sin,l),sin,U(l,1)) for l in 1:4]])
    switch = NARX([Y(1),U(1,2),constant(),basis(:on,x -> x == 1,U(1,1))])
    pairs = ("linear 8"=>linear,"quadratic 21"=>quadratic,"sine 8"=>sine)
    list = Any[(name*form,model,data) for (name,model) in pairs for (form,data) in (", raw"=>record,", standardized"=>scaled)]
    return push!(list,("switch 4, raw",switch,valve))
end

function main()
    BLAS.set_num_threads(1); rng = Xoshiro(155090001)
    for T in (Float64,Float32), n in (300,2000,50000), (name,model,data) in cases(rng,T,n)
        routes = ("fit"=>() -> fit(model,data),"report"=>() -> design_report(model,data),
            "FROLS"=>() -> fit(model,data,FROLS(max_terms=6)))
        for (route,f) in routes
            println(join(("$T $n $name",route,round(best(f,n > 10000 ? 9 : 60),digits=4),round(allocated(f),digits=1)),"|"))
        end
        n == 2000 || continue
        online = OnlineQR(model,data); update() = (push!(online,data); nothing)
        println(join(("$T $n $name","online",round(1e3best(update,30)/n,digits=3),round(1e3allocated(update)/n,digits=1)),"|"))
    end
end
end
TermCost.main()
