# How often does ELS settle, and is the answer a solution? Synthetic records only.
# julia --project=. --threads=4 perf/els_convergence.jl [part ...]
# Parts: overshoot, table, pole, reference, multiplier, repel, rounding, cost,
# noninvertible, short, callback, runaway, runaway_again. Add Float32 for records in that type.
# Without a part all but the last run. The last two need Julia 1.12 or later. Each record has its own integer seed, so the output does
# not depend on the number of threads.
#
# The checks use plain arrays and no code of the package: `errors_of` runs the
# inverse recursion, `refit` solves the regression with its innovations. They take zeros before the record, as the first stage of
# a fit does, so they check the pass that settled there. test/innovations.jl checks the last stage, with estimated values.
using LinearAlgebra, NonlinearIdentification, Printf, Random, Statistics
const NI = NonlinearIdentification

struct Record
    y::Vector{Float64}
    u::Vector{Float64}      # empty without an input
    na::Int                 # output lags
    nc::Int                 # noise lags
end
first_row(r) = max(r.na,r.nc,1) + 1
columns(r) = r.na + !isempty(r.u) + r.nc
targets(r) = r.y[first_row(r):end]

function errors_of(r, b)
    e, q = zeros(length(r.y)), r.na + !isempty(r.u)
    for k in first_row(r):length(e)
        s = r.y[k]
        for i in 1:r.na; s -= b[i]*r.y[k-i]; end
        isempty(r.u) || (s -= b[q]*r.u[k-1])
        for i in 1:r.nc; s -= b[q+i]*e[k-i]; end
        e[k] = s
    end
    e
end
function regressors(r, e)
    rows = first_row(r):length(r.y)
    past = Vector{Float64}[r.y[rows.-i] for i in 1:r.na]
    isempty(r.u) || push!(past,r.u[rows.-1])
    reduce(hcat,[past;[e[rows.-i] for i in 1:r.nc]])
end
solve(X, y) = (s = [norm(c) for c in eachcol(X)]; (qr(X./s',ColumnNorm())\y)./s)
refit(r, b) = solve(regressors(r,errors_of(r,b)),targets(r))

# Coefficients after many short refits, or nothing if they do not settle.
function short_refits(r; fraction=0.05, passes=6000, tol=1e-9)
    q = columns(r) - r.nc
    b = [solve(regressors(r,zeros(length(r.y)))[:,1:q],targets(r));zeros(r.nc)]
    for _ in 1:passes
        e = errors_of(r,b)
        maximum(abs,e) < 1e6maximum(abs,r.y) || return nothing
        change = solve(regressors(r,e),targets(r)) - b
        b += fraction*change
        maximum(abs,change) < tol && return b
    end
    nothing
end

terms(r) = NI.Term[[Y(i) for i in 1:r.na];isempty(r.u) ? NI.Term[] : U(1);[E(i) for i in 1:r.nc]]
trial(T, r) = isempty(r.u) ? Experiment(T.(r.y),1.0) : Experiment(T.(r.y),T.(r.u),1.0)
els(r, T=Float64) = fit(NARX(terms(r)),trial(T,r),ELS())
coefficients(f) = Float64.(only(f.model.equations).coefficients)
restarted(f) = any(t -> t.reason === :restart, f.trace)
# The solution of the first stage, or nothing.
settled(f) = (i = findfirst(t -> t.reason === :settled, f.trace); isnothing(i) ? nothing : Float64.(f.trace[i].coefficients))

# A process with the given poles, a white input and white sensor noise.
function sensor(seed, n, poles, sd)
    rng = Xoshiro(seed)
    u, x, a = randn(rng,n), zeros(n), ComplexF64[1]
    for p in poles; a = [a;0] .- p.*[0;a]; end
    a, order = -real.(a[2:end]), length(poles)
    for k in max(order,2)+1:n
        x[k] = sum(a[i]*x[k-i] for i in 1:order) + u[k-1]
    end
    Record(x .+ sd.*randn(rng,n),u,order,order)
end
pair(r, w) = (r*cis(w),r*cis(-w))
const TABLE = [
    ("pole 0.9",2000,(0.9,),2.0), ("pole 0.9",8000,(0.9,),3.0),
    ("pole 0.95",2000,(0.95,),2.0), ("pole 0.98",2000,(0.98,),4.0),
    ("1.5, -0.7",2000,pair(sqrt(0.7),acos(0.75/sqrt(0.7))),0.5),
    ("0.9exp(0.5i)",2000,pair(0.9,0.5),1.0),
    ("0.9 and 0.6",2000,(0.9,0.6),0.5), ("0.95 and 0.8",2000,(0.95,0.8),1.0),
    ("0.98 and 0.7",2000,(0.98,0.7),1.0), ("0.8, 0.7, 0.6",2000,(0.8,0.7,0.6),1.0),
    ("0.9, 0.8, 0.7",2000,(0.9,0.8,0.7),1.0), ("0.9, 0.9exp(0.4i)",2000,(0.9,pair(0.9,0.4)...),1.0)]

each(f, items) = (out = Vector{Any}(undef,length(items));
                  Threads.@threads :dynamic for i in eachindex(items); out[i] = f(items[i]); end; [x for x in out])
middle(x) = isempty(x) ? 0 : sort(x)[(end+1)÷2]

function summary(name, fits)
    good = filter(f -> f.converged, fits)
    passes = [length(f.trace) for f in good]
    reasons = [string(f.reason) for f in fits if !f.converged]
    @printf("%-28s fits %4d  converged %4d  second attempt %3d  passes %2d, at most %3d  warned %2d  %s\n",name,length(fits),
            length(good),count(restarted,fits),middle(passes),maximum(passes;init=0),count(f -> !isempty(f.warnings),good),
            join(["$(count(==(x),reasons)) $x" for x in unique(reasons)],", "))
end

function overshoot(T)
    for sd in (0.5,1.0), pole in (0.5,0.7,0.8,0.9)
        fits = each(s -> els(sensor(s,2000,(pole,),sd),T),930_001:930_040)
        summary("pole $pole, noise $sd",fits)
        @printf("    RMS error of the pole %.4f\n",sqrt(mean(abs2,[coefficients(f)[1]-pole for f in fits if f.converged])))
    end
end
function table(T)
    for (i,(name,n,poles,sd)) in enumerate(TABLE)
        records = each(s -> sensor(s,n,poles,sd),(i <= 2 ? 910_001 : 920_001) .+ (0:99))
        fits = each(r -> els(r,T),records)
        summary("$name, noise $sd, n=$n",fits)
        T === Float64 || continue
        moves = [(b = settled(f); e = errors_of(r,b); norm(regressors(r,e)*(refit(r,b)-b))/norm(e[first_row(r):end]))
                 for (r,f) in zip(records,fits) if !isnothing(settled(f))]
        @printf("    first stage settled %d, last stage took %d passes in the median, at most %d\n",length(moves),
                (last_ = [length(f.trace)-findfirst(t -> t.reason === :settled,f.trace) for f in fits if f.converged && !isnothing(settled(f))]; middle(last_)),maximum(last_;init=0))
        @printf("    one more refit moves the predictions by at most %.0e of the RMS innovation\n",maximum(moves))
    end
end
function pole(T)
    for n in (500,2000,8000), sd in (1.0,1.5,2.0,3.0)
        summary("pole 0.9, noise $sd, n=$n",each(s -> els(sensor(s,n,(0.9,),sd),T),910_001:910_100))
    end
end
# The solution found by a solver that only ever applies 5% of a refit.
function reference(T)
    for (name,n,poles,sd) in TABLE[[1;3:10]]
        gaps = each(920_001:920_020) do s
            r = sensor(s,n,poles,sd)
            f, b = els(r,T), short_refits(r)
            isnothing(settled(f)) || isnothing(b) ? nothing : maximum(abs,settled(f)-b)
        end
        found = Float64[g for g in gaps if !isnothing(g)]
        @printf("%-28s 5%% refits settled on %2d of %d, largest difference %.0e\n",name,length(found),length(gaps),maximum(found;init=0.0))
    end
end

# By how much does a full refit multiply a small error at the solution? The
# eigenvalues of the derivative of the refit, by central differences.
function multiplier(T)
    for (name,n,poles,sd) in TABLE
        values = each(920_001:920_020) do s
            r = sensor(s,n,poles,sd)
            f = els(r,T)
            b = settled(f)
            isnothing(b) && return nothing
            J = reduce(hcat,[(h = 1e-5; d = [i == j ? h : 0.0 for i in eachindex(b)]; (refit(r,b+d)-refit(r,b-d))./2h) for j in eachindex(b)])
            minimum(real,eigvals(J))
        end
        found = Float64[v for v in values if !isnothing(v)]
        @printf("%-28s most negative multiplier from %.1f to %.1f in %d fits\n",name,maximum(found),minimum(found),length(found))
    end
end

# The process of Ljung, Soderstrom and Gustavsson, where refits of any length leave the solution.
function repel(T)
    truth = [-0.9,-0.95,1.5,0.75]
    results = each([4101:4110;52001:52020]) do seed
        e, y = randn(Xoshiro(seed),3000), zeros(3000)
        for k in 3:3000
            y[k] = -0.9y[k-1] - 0.95y[k-2] + e[k] + 1.5e[k-1] + 0.75e[k-2]
        end
        r = Record(y,Float64[],2,2)
        f = els(r,T)
        b = settled(f)
        v = errors_of(r,b)
        move = norm(regressors(r,v)*(refit(r,b)-b))/norm(v[3:end])
        c = b .+ 1e-3
        for _ in 1:1500
            all(isfinite,errors_of(r,c)) || break
            c += 0.05*(refit(r,c)-c)
        end
        (;f,move,error=maximum(abs,coefficients(f)-truth),left=!(maximum(abs,c-b) <= 1e-3))
    end
    summary("repelling noise model",[x.f for x in results])
    passes = [length(x.f.trace) for x in results]
    # Power of the output, |C/A|^2, where the real part of C is negative.
    z = [cis(-pi*(k-0.5)/100_000) for k in 1:100_000]
    C, A = 1 .+ 1.5z .+ 0.75z.^2, 1 .+ 0.9z .+ 0.95z.^2
    power = abs2.(C./A)
    @printf("    %d to %d passes. C has a negative real part over %.0f%% of the output power\n",extrema(passes)...,100sum(power[real.(C) .< 0])/sum(power))
    @printf("    largest error %.3f, one more refit moves the predictions by at most %.0e, 5%% refits left on %d of %d\n",
            maximum(x.error for x in results),maximum(x.move for x in results),count(x -> x.left,results),length(results))
end

# How far is a converged Float32 fit from the solution, in standard errors, and
# how far does one more refit from the rounded coefficients go? The output has
# a level of 1 and the noise is given as a fraction of it.
function rounding(_)
    n = 100_000
    for (name,poles) in (("0.7",(0.7,)),("0.95 and 0.8",(0.95,0.8))), noise in (1e-2,1e-3,1e-4)
        results = each(830_001:830_004) do seed
            r = sensor(seed,n,poles,1.0)
            Y32, U32 = Float32.(1 .+ noise.*r.y), Float32.(r.u)
            q = length(poles)
            f = fit(NARX([constant();terms(r)]),Experiment(Y32,U32,1.0),ELS())
            y, u = Float64.(Y32), Float64.(U32)
            # The level is known, so the design can be centered on it.
            centered = Record(y .- 1,u,q,q)
            back = Matrix(1.0I,2q+2,2q+2)
            back[1,2:q+1] .= -1
            rows = first_row(centered):n
            function again(b)
                v = zeros(n)
                for k in rows
                    v[k] = y[k]-b[1]-b[q+2]*u[k-1]
                    for i in 1:q; v[k] -= b[1+i]*y[k-i]+b[q+2+i]*v[k-i]; end
                end
                X = [ones(length(rows)) regressors(centered,v)]
                C = back*inv(Symmetric(X'X))*back'
                # A shift in standard errors, for each coefficient and for the
                # combination of coefficients that it moves most.
                sigma = norm(v)/sqrt(n)
                worst(d) = (maximum(abs.(d)./sqrt.(diag(C)))/sigma, norm(X*(back\d))/sigma)
                b + back*(X\v[rows]), worst
            end
            b = coefficients(f)
            exact = last(f.trace).coefficients
            c, worst = again(b)
            # Refits repel an error here, so take the coefficients that passed the test. A refit of both shows what it does to rounding.
            (worst(b-exact)...,worst(c-first(again(exact)))...,f.converged)
        end
        @printf("poles %s, noise %.0e: converged %d of %d. Rounding: coefficient %.1e, combination %.1e. Next refit: %.1e and %.1e standard errors\n",
                name,noise,count(last,results),length(results),(maximum(x[i] for x in results) for i in 1:4)...)
    end
end

# Time of third-order fits with 2,000 samples that need the second attempt, beside fits that settle in the first one. Run this part alone.
function cost(T)
    seconds(r) = minimum(@elapsed(els(r,T)) for _ in 1:5)
    easy = filter(r -> (f = els(r,T); f.converged && !restarted(f)),[sensor(s,2000,(0.3,0.2,0.1),0.05) for s in 930_001:930_020])
    records = [sensor(s,2000,(0.8,0.7,0.6),1.0) for s in 920_001:920_300]
    fits = each(r -> els(r,T),records)
    a, b = seconds.(easy), seconds.(records[1:20][restarted.(fits[1:20])])
    @printf("%.0f ms for a fit that settles in the first attempt, median of %d. %.0f to %.0f ms for one that needs the second, median %.0f of %d. %d of %d fits did not converge\n",
            1e3middle(a),length(a),1e3 .* extrema(b)...,1e3middle(b),length(b),count(f -> !f.converged,fits),length(fits))
end

# How often does a short record settle on a noise model with a zero outside
# the unit circle, and does the fit say so?
function noninvertible(T)
    for (a,sd,n) in ((0.9,2.0,40),(0.9,2.0,80),(0.98,4.0,80),(0.98,4.0,200))
        fits = filter(f -> f.converged,each(s -> els(sensor(s,n,(a,),sd),T),970_001:970_300))
        outside(f) = abs(last(coefficients(f))) > 1
        told(f) = :possible_noninvertibility in f.warnings
        late, early = filter(restarted,fits), filter(!restarted,fits)
        @printf("pole %.2f, noise %.0f, n=%d: outside in %d of %d after a second attempt, %d of %d without, warned in %d of %d\n",a,sd,n,
                count(outside,late),length(late),count(outside,early),length(early),
                count(f -> outside(f) && told(f),fits),count(outside,fits))
    end
end

# Random models. Roots lie within 0.95 of the origin.
roots(rng, order) = order == 1 ? (0.95*(2rand(rng)-1),) :
    rand(rng,Bool) ? (0.95*(2rand(rng)-1),0.95*(2rand(rng)-1)) : pair(0.95sqrt(rand(rng)),pi*rand(rng))
lags(p) = length(p) == 1 ? [real(p[1])] : [real(p[1]+p[2]),-real(p[1]*p[2])]
function random_record(kind, seed, n)
    rng = Xoshiro(seed)
    kind === :sensor && return sensor(seed,n,roots(rng,rand(rng,1:2)),10.0^(-1.5+1.5rand(rng)))
    order = rand(rng,1:2)
    a, c = lags(roots(rng,order)), -lags(roots(rng,order))
    b = kind === :noise ? 0.0 : randn(rng)
    u = kind === :noise ? Float64[] : rand(rng,Bool) ? randn(rng,n) : rand(rng,(-1.0,1.0),n)
    e, y = 10.0^(-2+2.3rand(rng)).*randn(rng,n), zeros(n)
    for k in 1:n
        y[k] = e[k] + (k > 1 && b != 0 ? b*u[k-1] : 0.0)
        for i in 1:min(order,k-1); y[k] += a[i]*y[k-i] + c[i]*e[k-i]; end
    end
    Record(y,u,order,order)
end
function short(T)
    for n in (25,40,80,300,1000,2500), (j,kind) in enumerate((:input,:noise,:sensor))
        summary("$kind, n=$n",each(s -> els(random_record(kind,s,n),T),(940_000+10_000j) .+ (1:260)))
    end
end

# A callback that adds a large output to a small innovation.
function callback(_)
    law = basis(:s,(a,b) -> a+b,Y(1),E(1))
    for (T,sizes) in ((Float32,(1e-2,1e-3,1e-4,1e-5,1e-6)),(Float64,(1e-6,1e-8,1e-9,1e-10,1e-12))), size in sizes
        found = map(980_001:980_020) do seed
            e, y = size.*randn(Xoshiro(seed),400), ones(400)
            for k in 2:400; y[k] = 0.03 + 0.97*(y[k-1]+e[k-1]) + e[k]; end
            d = Experiment(T.(y),1.0)
            innovation_check(fitted(NARX([constant(),law]),d,[T[0.03,0.97]]),d).status
        end
        @printf("%s, innovations of %.0e: underresolved in %d of %d\n",T,size,count(==(:underresolved),found),length(found))
    end
end

# The first attempt ends once the innovations have grown far beyond the start.
# Compare with the same code without that rule. This part changes the loaded
# package, so it comes last. `runaway` has the records of the first test, `runaway_again`
# those of the second one, which judges the upper 95 % Wilson limit of the lost share.
upper(k, n; z=1.959964) = (p = k/n; (p+z^2/2n+z*sqrt(p*(1-p)/n+z^2/4n^2))/(1+z^2/n))
runaway_again(T) = runaway(T,3_992_001:3_992_400)
function runaway(T, seeds=991_001:991_100)
    VERSION >= v"1.12" || return println("needs Julia 1.12 or later")
    records = [each(s -> sensor(s,n,poles,sd),seeds) for (_,n,poles,sd) in TABLE]
    with = [each(r -> els(r,T),rs) for rs in records]
    Core.eval(NI,:(const _ELS_RUNAWAY = Inf))
    without = [Base.invokelatest(each,r -> els(r,T),rs) for rs in records]
    for ((name,n,_,_),a,b) in zip(TABLE,with,without)
        both = [maximum(abs,coefficients(x)-coefficients(y)) for (x,y) in zip(a,b) if x.converged && y.converged]
        passes(fits) = middle([length(f.trace) for f in fits if f.converged])
        good = count(f -> f.converged,b)
        lost = count(x.converged < y.converged for (x,y) in zip(a,b))
        @printf("%-20s n=%d  converged %d, without the rule %d. Median passes %d, without %d. Largest difference %.0e. Lost %d, upper limit %.2f %%\n",
                name,n,count(f -> f.converged,a),good,passes(a),passes(b),maximum(both),lost,100upper(lost,good))
    end
end

function main(args)
    parts = [overshoot,table,pole,reference,multiplier,repel,rounding,cost,noninvertible,short,callback,runaway,runaway_again]
    T = "Float32" in args ? Float32 : Float64
    wanted = filter(!=("Float32"),args)
    unknown = setdiff(wanted,string.(parts))
    isempty(unknown) || error("unknown part: $(join(unknown,", "))")
    BLAS.set_num_threads(1)
    # `runaway` leaves the package without the rule, so only one of the two can follow.
    all(in(wanted),("runaway","runaway_again")) && error("run the two runaway parts separately")
    isempty(wanted) && pop!(parts)
    for part in parts
        isempty(wanted) || string(part) in wanted || continue
        println("== $part, $T")
        seconds = @elapsed part(T)
        @printf("%.0f s\n",seconds)
    end
end
main(ARGS)
