# Coverage of the paired_bootstrap interval, for the table in
# docs/src/validation.md. Synthetic data only. From the package root run
#
#     julia --project=. benchmarks/paired_interval.jl exact
#     julia --project=. benchmarks/paired_interval.jl develop
#     julia --project=. benchmarks/paired_interval.jl confirm
#     julia --project=. benchmarks/paired_interval.jl limits
#
# "exact" integrates the distribution of the interval numerically for Gaussian
# differences, without the package or random numbers. The other two simulate
# with the package on separate seeds. The method and both seeds were fixed
# before the first run. Each simulation takes about one minute. "limits" shows
# two uses the level does not cover: noisier end records and several candidates.
using LinearAlgebra, Printf, Random, NonlinearIdentification

const SEEDS = (develop=5520001, confirm=8840001)
const LEVEL = 0.95

function wilson(k,n;z=1.959964)
    p = k/n
    half = z*sqrt(p*(1-p)/n+z^2/4n^2)
    (p+z^2/2n-half,p+z^2/2n+half)./(1+z^2/n)
end

# --- Independent calculation -------------------------------------------------

# P(sum of w[i]*chi2_1 > 0) by Imhof's inversion formula on a logarithmic grid.
function positive_probability(w)
    w = w./maximum(abs,w)
    w = w[abs.(w) .> 1e-14]
    f(u) = sin(sum(x -> atan(x*u),w)/2)*exp(-sum(x -> log1p((x*u)^2),w)/4)
    0.5 + 0.01/pi*sum(x -> f(exp(x)),-40:0.01:60)
end

# Simpson's rule on Student's density and a bisection for its quantile.
function t_quantile(level,dof)
    area(angle) = let x=range(0,angle;length=2001), y=cos.(x).^(dof-1)
        step(x)/3*(y[1]+y[end]+4sum(y[2:2:end-1])+2sum(y[3:2:end-2]))
    end
    lo,hi = 0.0,pi/2
    for _ in 1:60
        mid = (lo+hi)/2
        area(mid) < level*area(pi/2) ? (lo = mid) : (hi = mid)
    end
    sqrt(dof)*tan(hi)
end

# The interval covers when mean(d)^2 <= t^2*stderr^2. Both sides are
# quadratic forms in d, here with correlation rho^|i-j| between pairs.
# Records can differ in their standard deviation `spread`.
function exact_coverage(n,block;rho=0.0,level=LEVEL,spread=ones(n))
    starts = n-block+1
    B = [i <= j < i+block for i in 1:starts, j in 1:n]
    C = B .- sum(B;dims=1)./starts
    Q = C'*C
    dof = floor(Int,tr(Q)^2/tr(Q*Q)+1e-9)
    L = Diagonal(spread)*cholesky(Symmetric([float(rho)^abs(i-j) for i in 1:n, j in 1:n])).L
    M = t_quantile(level,dof)^2*Q/(n*tr(Q)) .- 1/n^2
    positive_probability(eigvals(Symmetric(L'*M*L)))
end

function exact()
    println("Exact coverage in percent, normal differences, nominal 95%")
    println("pairs  block 1  block 3")
    for n in (2,3,5,6,8,10,15,20,30,50)
        @printf("%5d  %7.2f  %s\n",n,100exact_coverage(n,1),
                n < 6 ? "refused" : @sprintf("%7.2f",100exact_coverage(n,3)))
    end
    for level in (0.8,0.9,0.95,0.99)
        c,at = findmin(((n,b),) -> exact_coverage(n,b;level),
                       [(n,b) for n in 2:50 for b in 1:n÷2])
        n,b = [(n,b) for n in 2:50 for b in 1:n÷2][at]
        @printf("level %.2f: lowest coverage for 2 to 50 pairs and every allowed block %.2f%% (n=%d, block=%d)\n",
                level,100c,n,b)
    end
    println("Neighbours with correlation rho^lag, 60 pairs")
    println(" rho  block 1  block 3  block 5  block 10  block 20  block 30")
    for rho in (0.3,0.6,0.8)
        @printf("%4.1f",rho)
        foreach(b -> @printf("  %7.1f",100exact_coverage(60,b;rho)),(1,3,5,10,20,30))
        println()
    end
end

# --- Simulation with the package ---------------------------------------------

# Each generator returns one difference with mean zero. "worse candidate" is a
# difference of squared errors in which the candidate has twice the standard
# deviation of the baseline, "better candidate" has half of it.
const DIFFERENCES = (
    normal = rng -> randn(rng),
    lognormal = rng -> exp(randn(rng))-exp(0.5),
    worse_candidate = rng -> 4randn(rng)^2-randn(rng)^2-3,
    better_candidate = rng -> randn(rng)^2-4randn(rng)^2+3)

function simulate_coverage(rng,draw,n,block,repetitions)
    baseline,d = zeros(n),zeros(n)
    hits = below = above = 0
    for _ in 1:repetitions
        for i in eachindex(d)
            d[i] = draw(rng)
        end
        r = paired_bootstrap(d,baseline;block,level=LEVEL,draws=2)
        below += r.upper < 0
        above += r.lower > 0
        hits += r.lower <= 0 <= r.upper
    end
    (;hits,below,above)
end

function percentile_coverage(rng,n,block,repetitions)
    hits = 0
    for _ in 1:repetitions
        s = sort!(paired_bootstrap(randn(rng,n),zeros(n);block,draws=1000).replicates)
        hits += s[25] <= 0 <= s[976]
    end
    hits
end

function report(which)
    repetitions = 10_000
    seed = SEEDS[which]
    println("$which seeds from $seed, $repetitions repetitions per row, nominal 95%")
    println("Every length from 2 to 50, normal differences:")
    for block in (1,3)
        lowest,at,refused = 1.0,0,Int[]
        for n in 2:50
            rng = Xoshiro(seed+100block+n)
            if 2block > n
                try
                    paired_bootstrap(randn(rng,n),zeros(n);block,draws=2)
                    error("n=$n, block=$block was accepted")
                catch err
                    err isa ArgumentError || rethrow()
                end
                push!(refused,n)
                continue
            end
            r = simulate_coverage(rng,DIFFERENCES.normal,n,block,repetitions)
            w = first(wilson(r.hits,repetitions))
            w < lowest && ((lowest,at) = (w,n))
        end
        @printf("  block %d: lowest Wilson limit %.2f%% at n=%d, refused n=%s\n",block,100lowest,at,refused)
        lowest >= 0.9 || println("  FAILED the 90% limit")
    end
    println("differences        pairs block  coverage  [95% interval]   too low  too high")
    k = 0
    for (name,draw) in pairs(DIFFERENCES), block in (1,3), n in (2,3,5,6,8,10,20,50)
        2block > n && continue
        k += 1
        r = simulate_coverage(Xoshiro(seed+1000+k),draw,n,block,repetitions)
        lo,hi = wilson(r.hits,repetitions)
        @printf("%-18s %5d %5d  %7.1f%%  [%.1f, %.1f]  %7.1f%%  %7.1f%%\n",name,n,block,
                100r.hits/repetitions,100lo,100hi,100r.below/repetitions,100r.above/repetitions)
    end
    println("Percentiles of 1000 replicates, normal differences, 2000 repetitions:")
    for block in (1,3), n in (2,3,5,6,10,20,50)
        2block > n && continue
        hits = percentile_coverage(Xoshiro(seed+2000+100block+n),n,block,2000)
        lo,hi = wilson(hits,2000)
        @printf("  n=%2d block %d  %5.1f%% [%.1f, %.1f]\n",n,block,100hits/2000,100lo,100hi)
    end
end

# --- Limits of the level -----------------------------------------------------

function limits(;seed=5520600,repetitions=20_000)
    println("Exact coverage, 50 normal pairs, first and last with 5 times the spread")
    spread = [5;ones(48);5]
    foreach(b -> @printf("  block %d  %5.1f%%\n",b,100exact_coverage(50,b;spread)),(1,2,3,5))
    println("Equal candidates against one baseline, 10 normal scores each, $repetitions repetitions")
    println("candidates  some interval misses  lowest estimate looks better [95% interval]")
    for m in (1,5,20), level in unique((LEVEL,1-(1-LEVEL)/m))
        rng = Xoshiro(seed+m)
        missed = better = 0
        for _ in 1:repetitions
            baseline = randn(rng,10)
            rs = [paired_bootstrap(randn(rng,10),baseline;level,draws=2) for _ in 1:m]
            missed += any(r -> !(r.lower <= 0 <= r.upper),rs)
            better += argmin(r -> r.estimate,rs).upper < 0
        end
        lo,hi = wilson(better,repetitions)
        @printf("%6d  level %.4f  %5.1f%%  %5.1f%% [%.1f, %.1f]\n",m,level,100missed/repetitions,
                100better/repetitions,100lo,100hi)
    end
end

mode = isempty(ARGS) ? :none : Symbol(only(ARGS))
mode === :exact ? exact() : mode === :limits ? limits() : haskey(SEEDS,mode) ? report(mode) :
    error("choose exact, develop, confirm or limits")
