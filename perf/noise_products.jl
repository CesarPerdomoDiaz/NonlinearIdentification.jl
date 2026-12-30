# Do ELS models with products in the noise terms stay usable on a new record, and does a warning say if not?
# Clean processes measured with white sensor noise of 0.3 deviations. Their exact noise terms are known, and the
# true equation is stable at every level. The input moves between random levels in [-1,1].
#
#   julia --project=. --threads=4 perf/noise_products.jl FIRST_SEED COUNT
#
# For each law, length and mean hold of the training input it fits COUNT records and predicts a new record of
# 2,000 samples whose input holds each level for 20 samples on average. A model is bad if its one-step error there is
# more than ten times that of the true equation, and poor above twice. Each line counts the fits that converged, those
# with a warning, and the bad and poor ones among those with and without `:possible_noninvertibility`. `new` counts
# the warnings that the impulse alone, the check before, did not give, and `true` how often the true equation itself
# is called anything but `:decayed` on the training record. All lines use the same COUNT seeds, so their cases are not
# independent of each other: an interval for several lines together can be too narrow.
module NoiseProducts
using LinearAlgebra, NonlinearIdentification, Printf, Random, Statistics

# The law of the clean process, the candidate terms and their true coefficients.
pole(a,b) = (; name="pole $a + $b u", terms=[constant(),Y(1),U(1),U(1)*Y(1),E(1),U(1)*E(1)], truth=[0.1,a,0.3,b,-a,-b],
    step=(x,u,k) -> (a+b*u[k-1])*x[k-1]+0.3u[k-1]+0.1)
const LAWS = [pole(0.8,0.15),pole(0.7,0.25),pole(0.85,0.1),pole(0.5,0.3),
    (; name="two lags", terms=[Y(1),Y(2),U(1),U(1)*Y(1),E(1),E(2),U(1)*E(1)], truth=[1.2,-0.4,0.3,0.1,-1.2,0.4,-0.1],
       step=(x,u,k) -> k < 3 ? 0.0 : 1.2x[k-1]-0.4x[k-2]+0.3u[k-1]+0.1u[k-1]*x[k-1]),
    (; name="square of the output", terms=[constant(),Y(1),Y(1)^2,U(1),E(1),Y(1)*E(1),E(1)^2], truth=[0.3,1.2,-0.4,0.2,-1.2,0.8,-0.4],
       step=(x,u,k) -> 0.3+1.2x[k-1]-0.4x[k-1]^2+0.2u[k-1]),
    (; name="mean of two inputs", terms=[constant(),Y(1),U(1),U(1)*Y(1),U(2)*Y(1),E(1),U(1)*E(1),U(2)*E(1)],
       truth=[0.1,0.8,0.3,0.075,0.075,-0.8,-0.075,-0.075], step=(x,u,k) -> k < 3 ? 0.0 : (0.8+0.075(u[k-1]+u[k-2]))*x[k-1]+0.3u[k-1]+0.1),
    (; name="two stages", terms=[Y(1),U(1)*Y(1),U(2)*Y(1),Y(2),U(2)*Y(2),U(2)^2*Y(2),U(2),E(1),U(1)*E(1),U(2)*E(1),E(2),U(2)*E(2),U(2)^2*E(2)],
       truth=[1.2,0.3,0.3,-0.36,-0.36,-0.09,0.2,-1.2,-0.3,-0.3,0.36,0.36,0.09],
       step=(x,u,k) -> k < 3 ? 0.0 : (p = 0.6+0.3u[k-1]; q = 0.6+0.3u[k-2]; (p+q)*x[k-1]-q^2*x[k-2]+0.2u[k-2])),
    (; name="constant pole 0.8", terms=[constant(),Y(1),U(1),E(1)], truth=[0.1,0.8,0.3,-0.8], step=(x,u,k) -> 0.8x[k-1]+0.3u[k-1]+0.1)]

function record(seed,law,n,hold)
    rng = Xoshiro(seed); x,u = zeros(n),zeros(n); level = 2rand(rng)-1
    for k in 1:n
        k > 1 && (x[k] = law.step(x,u,k))
        rand(rng) < 1/hold && (level = 2rand(rng)-1)
        u[k] = level
    end
    Experiment(x .+ 0.3std(x) .* randn(rng,n),u,1.0;id=seed)
end
rmse(m,d) = (v = only(metrics(predict(m,d),d)).rmse; isfinite(v) ? v : Inf)

function one(seed,law,n,hold)
    spec,d,fresh = NARX(law.terms),record(2seed,law,n,hold),record(2seed+1,law,2000,20)
    truth = innovation_check(fitted(spec,d,law.truth),d).status !== :decayed
    r = fit(spec,d,ELS())
    r.converged || return (; converged=false,warned=false,new=false,ratio=NaN,truth)
    check = only(r.checks)
    warned = :possible_noninvertibility in r.warnings
    (; converged=true,warned,new=warned && check.tail_gain < 0.99,
       ratio=rmse(r.model,fresh)/rmse(fitted(spec,d,law.truth),fresh),truth)
end

function main(first_seed,count_)
    BLAS.set_num_threads(1)
    println("noise products, seeds $first_seed to $(first_seed+count_-1)")
    @printf("%-22s %6s %5s | %9s %7s %5s %5s | %10s %10s | %10s %10s\n","law","rows","hold","converged","warned","new","true","bad warned","bad silent","poor warned","poor silent")
    for law in LAWS, (n,hold) in ((400,1),(400,20),(1000,20))
        rows = Vector{Any}(undef,count_)
        Threads.@threads for i in 1:count_
            rows[i] = one(first_seed+i-1,law,n,hold)
        end
        c = filter(x -> x.converged,rows)
        tally(limit,warned) = count(x -> x.ratio > limit && x.warned == warned,c)
        @printf("%-22s %6d %5d | %9d %7d %5d %5d | %10d %10d | %10d %10d\n",law.name,n,hold,length(c),count(x -> x.warned,c),count(x -> x.new,c),count(x -> x.truth,rows),
                tally(10,true),tally(10,false),tally(2,true),tally(2,false))
    end
end
end
length(ARGS) == 2 || error("give the first seed and the number of records")
NoiseProducts.main(parse.(Int,ARGS)...)
