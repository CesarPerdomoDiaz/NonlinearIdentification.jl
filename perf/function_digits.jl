# Two forms of one term that lose digits in their own Float64 arithmetic: does any route keep both without a word on the rank?
# julia --project=. perf/function_digits.jl COUNT SEED. Synthetic data only.
#
# The manual promises no silent decision, but leaves out what a function loses inside, and this counts
# that part. Exactly computed, the two terms of each design are the same, so rank 1 is always possible.
#   forms   1-cos(x) and sin(x/2)^2, log(1+x) and log1p(x), or sqrt(1+x)-1 and x/(sqrt(1+x)+1)
#   signal  40 to 400 numbers in Float64, between 1 and 2 times a size that is drawn evenly in its logarithm from 1e-6 to 1
# `silent` counts answers with rank 2, a range without 1 and no `:rank_ambiguous`, and `without a warning` those of them that warn of nothing at all.
using NonlinearIdentification, Printf, Random
const FORMS = (("1-cos(x)",v -> 1-cos(v),v -> sin(v/2)^2),("log(1+x)",v -> log(1+v),log1p),
               ("sqrt(1+x)-1",v -> sqrt(1+v)-1,v -> v/(sqrt(1+v)+1)))
function main(count_,seed0)
    routes = ("fit","report","FROLS","online","any route")
    tally = Dict(r => [0,0,0] for r in routes)
    bySize = zeros(Int,6,2)
    for seed in seed0+1:seed0+count_
        rng = Xoshiro(seed)
        name,f,g = rand(rng,FORMS)
        n, size_ = rand(rng,40:400), exp10(-6rand(rng))
        d = Experiment(randn(rng,n),size_.*(1 .+rand(rng,n)),1.0)
        spec = NARX([basis(:one,f,U(1)),basis(:other,g,U(1))])
        state = push!(OnlineQR(spec,d),d)
        answers = [only(fit(spec,d).equations),design_report(spec,d),only(fit(spec,d,FROLS(max_terms=2,min_err=0.0)).equations),only(fit(state).equations)]
        found = map(zip(routes,answers)) do (route,q)
            silent = q.rank == 2 && first(q.rank_range) == 2 && !(:rank_ambiguous in q.warnings)
            tally[route] .+= (1,silent,silent && isempty(q.warnings))
            silent, silent && isempty(q.warnings)
        end
        tally["any route"] .+= (1,any(first,found),any(last,found))
        k = clamp(ceil(Int,-log10(size_)),1,6)
        bySize[k,:] .+= (1,first(found[1]))
    end
    println("two forms of one term, seeds $(seed0+1) to $(seed0+count_)")
    @printf("%-14s%9s%9s%20s\n","","designs","silent","without a warning")
    foreach(r -> @printf("%-14s%9d%9d%20d\n",r,tally[r]...),routes)
    foreach(k -> println("size 1e-$k to 1e-$(k-1): $(bySize[k,1]) designs, silent in `fit` $(bySize[k,2])"),1:6)
end
length(ARGS) == 2 || error("usage: function_digits.jl COUNT SEED")
main(parse.(Int,ARGS)...)
