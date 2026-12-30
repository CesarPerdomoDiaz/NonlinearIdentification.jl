# Online fits with forgetting while inputs stop and return, against the weighted least squares
# solution in 2500-bit arithmetic. Random dictionaries, term orders, products, forgetting factors
# from 0.3 to 0.9, rests of up to 5000/log(1/forgetting) rows at zero or at a level, relays, ramps,
# glitches, fill values, load changes and outputs with a level of up to 1e5.
#
#   julia --project=. perf/online_idle.jl FIRST_SEED LAST_SEED [units] [keep]
#   julia --project=. perf/online_idle.jl onset
#   julia --project=. perf/online_idle.jl setpoint
#
# With "units" the channels have units from 1e-12 to 1e12. With "keep" nothing is forgotten.
# "setpoint" prints the input gain of a PI loop after its setpoint stops moving, see docs/src/streaming.md.
# "onset" prints how long after a stop the first warning comes, and how long one fill value spoils
# a fit, both in rows times log(1/forgetting).
# A gain is wrong if it is off by more than 1 % of itself and if, times the largest value of its
# term so far, it is off by more than 1 % of the weighted standard deviation of the output. The error
# of a gain is the smaller one of these two shares. An effect below 100 times the rounding of the
# output does not count.
module OnlineIdle
using LinearAlgebra, Random, Printf, NonlinearIdentification
import NonlinearIdentification: _rounding_change

# When does an input move? Lengths are in units of 1/log(1/forgetting) rows.
function schedule(rng, n, L)
    on, k, state, style = falses(n), 1, rand(rng,Bool), rand(rng,1:5)
    while k <= n
        len = style == 1 ? rand(rng,(20,50,300,800,1500,2500))/L*(0.5+rand(rng)) :
              style == 2 ? (state ? rand(rng,1:3) : rand(rng,(10,100,400,900))/L*rand(rng)) :
              style == 3 ? (state ? 30/L : 3000/L) :
              style == 4 ? (state ? 10/L : 60/L)*(0.5+rand(rng)) : exp(rand(rng)*log(2500))/L
        stop = min(n,k+max(1,ceil(Int,len))-1)
        on[k:stop] .= state
        k, state = stop+1, !state
    end
    on
end

function stream(seed, units)
    rng = Xoshiro(seed)
    forgetting = rand(rng,(0.3,0.5,0.5,0.8,0.8,0.9))
    L = -log(forgetting)
    n, nu = min(8000,ceil(Int,rand(rng,(2500,5000))/L)), rand(rng,1:4)
    s = units ? 10.0 .^ rand(rng,-12:12,nu) : ones(nu)
    sy = units ? 10.0^rand(rng,-12:12) : 1.0
    common, rho, u = randn(rng,n), rand(rng,(0.0,0.7,0.99)), zeros(nu,n)
    for i in 1:nu
        on = i == 1 && rand(rng) < 0.6 ? trues(n) : schedule(rng,n,L)
        kind, level = rand(rng,1:5), rand(rng,(0.0,0.0,rand(rng),10rand(rng),293.15))
        size, slope = rand(rng,(1.0,1.0,0.1,0.01)), 0.0
        for k in 1:n
            if on[k]
                slope = kind == 5 ? clamp(slope+0.1randn(rng),-1,1) : 0.0
                moved = kind == 1 ? 1.0 : kind == 2 ? rand(rng,(-1.0,1.0)) : kind == 5 ? slope :
                        rho*common[k]+sqrt(1-rho^2)*randn(rng)
                u[i,k] = s[i]*(level+size*moved)
            else
                # A ramp stays where it is. Every other input goes back to its level.
                u[i,k] = kind == 5 && k > 1 ? u[i,k-1] : s[i]*level
            end
        end
        rand(rng) < 0.1 && (u[i,rand(rng,1:n)] *= 10.0^rand(rng,2:6))
    end
    gain, a = randn(rng,nu), rand(rng,(0.0,0.5,0.8))
    noise, offset = rand(rng,(0.0,0.01,0.3)), rand(rng,(0.0,1.0,50.0,300.0,1e5))
    load = zeros(n)
    for _ in 1:rand(rng,(0,0,1,5,20))
        load[rand(rng,1:n):n] .+= rand(rng,(0.1,1.0,10.0))*randn(rng)
    end
    y, w = zeros(n), randn(rng,n)
    for k in 3:n
        y[k] = a*y[k-1]+sy*(offset+load[k]+sum(gain[i]*u[i,k-1]/s[i] for i in 1:nu)+noise*w[k])
    end
    # The recorder writes a fill value, the plant never saw it.
    rand(rng) < 0.1 && (u[rand(rng,1:nu),rand(rng,1:n)] = rand(rng,(-9999.0,1e20,9.96921e36)))
    terms = Tuple{Any,Function,Any}[(constant(),k -> 1.0,()),(Y(1),k -> y[k-1],(:y,))]
    for i in 1:nu
        push!(terms,(U(1,i),k -> u[i,k-1],((1,i),)))
        rand(rng) < 0.3 && push!(terms,(U(2,i),k -> u[i,k-2],((2,i),)))
        rand(rng) < 0.25 && push!(terms,(U(1,i)*U(1,i),k -> u[i,k-1]^2,((1,i),(1,i))))
        rand(rng) < 0.15 && push!(terms,(U(1,i)*U(1,i)*U(1,i),k -> u[i,k-1]^3,((1,i),(1,i),(1,i))))
        j = rand(rng,1:nu)
        j != i && rand(rng) < 0.25 && push!(terms,(U(1,i)*U(1,j),k -> u[i,k-1]*u[j,k-1],minmax((1,i),(1,j))))
    end
    unique!(last,terms)
    terms = shuffle(rng,terms)[1:min(length(terms),rand(rng,2:7))]
    (;forgetting,L,n,y,u,terms,rng)
end

function exact(G, b, columns)
    s = [iszero(G[j,j]) ? big(1.0) : sqrt(G[j,j]) for j in columns]
    p = length(columns)
    A, x = G[columns,columns] ./ (s .* s'), b[columns] ./ s
    for k in 1:p, i in k+1:p
        f = A[i,k]/A[k,k]
        A[i,k:p] .-= f .* A[k,k:p]
        x[i] -= f*x[k]
    end
    for k in p:-1:1
        x[k] = (x[k]-sum(A[k,j]*x[j] for j in k+1:p;init=big(0.0)))/A[k,k]
    end
    Float64.(x ./ s)
end

# Error of each gain over the estimate of the package. Missing if the design is weak anyway.
function excess(state, columns, eq, off, weight)
    R = UpperTriangular(only(state.factors))
    p = size(R,2)-1
    A, y = R[:,columns], R[:,end]
    lengths = [norm(v) for v in eachcol(A)]
    S = svdvals(A ./ lengths')
    last(S) < sqrt(eps())*first(S) && return missing
    estimate = _rounding_change(A,y,eq,LeastSquares(),lengths,eq.coefficients .* lengths,p*eps(),(p+2weight)*eps())
    maximum(off .* lengths ./ estimate)
end

mutable struct Tally
    silent::Int; wrong::Int; largest::Float64
    warned::Int; needless::Int; moving::Int
    checked::Int; excess::Float64
end
Tally() = Tally(0,0,0.0,0,0,0,0,0.0)

function check(seed, units, keep, tally, thrown)
    c = stream(seed,units)
    forgetting = keep ? 1.0 : c.forgetting
    p, terms = length(c.terms), first.(c.terms)
    state = OnlineQR(NARX(terms;warmup=2),Experiment(c.y,c.u,1.0);forgetting)
    subset = shuffle(c.rng,1:p)[1:rand(c.rng,1:p)]
    plan = OnlineSubset(state,NARX(terms[subset];warmup=2))
    fits = ("full"=>() -> fit(state), "qr"=>() -> fit(state,LeastSquares(method=:qr)),
            "svd"=>() -> fit(state,LeastSquares(method=:svd)), "FROLS"=>() -> fit(state,FROLS(max_terms=8)),
            "subset"=>() -> fit(plan))
    G, b, top, weight, moved = zeros(BigFloat,p,p), zeros(BigFloat,p), zeros(p), 0.0, zeros(Int,p)
    energy, total, count_ = big(0.0), big(0.0), big(0.0)
    at, before = Set([rand(c.rng,10:c.n,60);c.n]), fill(NaN,p)
    for k in 1:c.n
        try
            push!(state,c.y[k],c.u[:,k])
        catch err
            err isa EstimationError || rethrow()
            thrown["push! "*string(err.reason)] = get(thrown,"push! "*string(err.reason),0)+1
            return
        end
        k > 2 || continue
        x = Float64[t[2](k) for t in c.terms]
        G .= big(forgetting) .* G .+ big.(x) .* big.(x)'
        b .= big(forgetting) .* b .+ big.(x) .* c.y[k]
        energy = big(forgetting)*energy+big(c.y[k])^2
        total = big(forgetting)*total+big(c.y[k])
        count_ = big(forgetting)*count_+1
        weight = Float64(count_)
        top .= max.(top,abs.(x))
        moved[x .!= before] .= k
        returned = any((x .!= before) .& (moved .< k)) && k > 5
        before = x
        # Also look when an input has just returned.
        k in at || returned && rand(c.rng) < 0.05 || continue
        rms = Float64(sqrt(energy/count_))
        iszero(rms) && continue
        deviation = Float64(sqrt(max(energy/count_-(total/count_)^2,0)))
        scale = max(deviation,1e4*(p+2weight)*eps()*rms)
        for (name,f) in fits
            eq = try
                only(f().equations)
            catch err
                err isa EstimationError || rethrow()
                thrown[name*" "*string(err.reason)] = get(thrown,name*" "*string(err.reason),0)+1
                continue
            end
            columns = name == "subset" ? subset : eq.selected
            (isempty(columns) || :rank_deficient in eq.warnings) && continue
            t, g = tally[name], exact(G,b,columns)
            off = abs.(eq.coefficients .- g)
            wrong = min.(off ./ abs.(g),off .* top[columns] ./ scale)
            wrong[iszero.(off)] .= 0
            e = excess(state,columns,eq,off,weight)
            ismissing(e) || (t.checked += 1; t.excess = max(t.excess,e))
            if :ill_conditioned in eq.warnings
                t.warned += 1
                t.needless += maximum(wrong) < 0.001
                live = (k .- moved[columns]) .* c.L .< 1
                t.moving += any(>(0.01),wrong[live])
            else
                t.silent += 1
                t.wrong += !(maximum(wrong) <= 0.01)
                maximum(wrong) > 0.01 && println("wrong: seed $seed k $k $name $columns $(eq.coefficients) $g $(eq.warnings)")
                t.largest = max(t.largest,maximum(wrong))
            end
        end
    end
end

function main(first_seed, last_seed, units=false, keep=false)
    names = ("full","qr","svd","FROLS","subset")
    tally, thrown = Dict(name => Tally() for name in names), Dict{String,Int}()
    setprecision(BigFloat,2500) do
        foreach(seed -> check(seed,units,keep,tally,thrown),first_seed:last_seed)
    end
    println("seeds $first_seed to $last_seed",units ? ", units from 1e-12 to 1e12" : "",keep ? ", without forgetting" : "")
    println("fit      no warning: snapshots, wrong, largest error   :ill_conditioned: snapshots, right to 0.1 %, moving input wrong   error/estimate: snapshots, largest")
    for name in names
        t = tally[name]
        @printf("%-8s %21d %6d %15.1e %29d %16d %19d %24d %8.2g\n",name,t.silent,t.wrong,t.largest,t.warned,t.needless,t.moving,t.checked,t.excess)
    end
    isempty(thrown) || println("errors thrown: ",join(("$k $v" for (k,v) in sort!(collect(thrown))),", "))
    tally, thrown
end

# An input that varies by 1 around `rest` stops there. The output varies by about 1.6 around `level`.
function first_warning(rng, forgetting; rest=0.0, stays=rest, level=0.0)
    L = -log(forgetting)
    stop, step = max(60,ceil(Int,3/L)), max(1,floor(Int,0.1/L))
    state = OnlineQR(NARX([constant(),Y(1),U(1,1),U(1,2)]),Experiment(zeros(3),zeros(2,3),1.0);forgetting)
    y, u = 0.0, zeros(2)
    for k in 1:stop+ceil(Int,80/L)
        y = 0.5y + (u[1]-rest) + u[2] + 0.1randn(rng)
        u = [k <= stop ? rest+randn(rng) : stays,randn(rng)]
        push!(state,y+level,u)
        k > stop+2/L && k % step == 0 && !isempty(only(fit(state).equations).warnings) && return (k-stop)*L
    end
    Inf
end

# y = 1 + 0.5u^power. Rows after the fill value until the gain is right to 10 %, and until the last warning.
function spoiled(rng, forgetting, fill, power)
    L = -log(forgetting)
    n = 300+ceil(Int,(2power*log(fill)+60)/L)
    state = OnlineQR(NARX([constant(),prod(U(1) for _ in 1:power)]),Experiment(zeros(3),zeros(3),1.0);forgetting)
    u, wrong, warned = 1.5, 0, 0
    for k in 1:n
        y = 1+0.5u^power+0.01randn(rng)
        k == 302 && (y = 2.0) # The sensor failed, not the process.
        u = k == 301 ? fill : 1+rand(rng)
        push!(state,y,u)
        k > 302 && k % 10 == 0 || continue
        eq = only(fit(state).equations)
        abs(eq.coefficients[2]-0.5) > 0.05 && (wrong = k-301)
        isempty(eq.warnings) || (warned = k-301)
    end
    wrong*L, warned*L
end

function onset()
    factors = (0.5,0.8,0.9,0.98,0.995,0.999)
    println("First warning after the stop, rows times log(1/forgetting), smallest and largest of 6 records\n",
            "the input rests          output around ",join((lpad(string(f),13) for f in factors)))
    for (name,options) in (("at zero",(;)),("at 1",(;stays=1.0)),("at 293, moved by 1",(;rest=293.0))),
        level in (0.0,21.0,294.0,101325.0)
        @printf("%-24s %13g ",name,level)
        for forgetting in factors
            t = [first_warning(Xoshiro(12000+i),forgetting;options...,level) for i in 1:6]
            @printf("%6.1f-%6.1f",extrema(t)...)
        end
        println()
    end
    println("\nOne fill value in an input, forgetting 0.98: gain wrong by more than 10 % until, last warning")
    for (fill,power) in ((1e20,1),(9.96921e36,1),(1e20,2),(9.96921e36,2),(9.96921e36,3))
        @printf("%8.3g in u^%d %8.0f %8.0f   2 power log(fill) = %.0f\n",fill,power,spoiled(Xoshiro(12007),0.98,fill,power)...,2power*log(fill))
    end
end

# A plant x[k+1] = 0.9x[k] + 0.5u[k] under PI control. The setpoint jumps every 20 samples up to `stop`
# and then stays. Only sensor noise moves the loop from there on.
function held_loop(rng, forgetting, marks; stop=1500, noise=0.02, tail=2000)
    n = stop+last(marks)
    y, u, x, integral, setpoint = zeros(n+1), zeros(n), 0.0, 0.0, 0.0
    for k in 1:n
        y[k] = x+noise*randn(rng)
        k <= stop && k%20 == 1 && (setpoint = randn(rng))
        integral += 0.15*(setpoint-y[k])
        u[k] = 0.8*(setpoint-y[k])+integral
        x = 0.9x+0.5u[k]
    end
    y[n+1] = x+noise*randn(rng)
    state = OnlineQR(NARX([constant(),Y(1),U(1)]),Experiment(y[1:n],u,0.1);forgetting)
    fits = map(1:n) do k
        push!(state,y[k],u[k])
        k-stop in marks ? only(fit(state).equations) : nothing
    end
    b = last(fits).coefficients
    errors = [y[k+1]-b[1]-b[2]*y[k]-b[3]*u[k] for k in n-tail:n]
    [fits[stop+m].coefficients[3] for m in marks], any(m -> !isempty(fits[stop+m].warnings),marks), sqrt(sum(abs2,errors)/length(errors))
end

function setpoint()
    marks = (0,100,300,1000,3000)
    middle(v) = (s = sort(v); (s[end÷2]+s[end÷2+1])/2)
    println("Median input gain of 200 loops (true 0.5) by samples since the setpoint stopped\n",
            "forgetting ",join(lpad(string(m),8) for m in marks),"   loops with a warning   one-step error at the end")
    for forgetting in (0.98,0.995,1.0)
        runs = [held_loop(Xoshiro(14000+i),forgetting,marks) for i in 1:200]
        @printf("%10.3f ",forgetting)
        for j in eachindex(marks); @printf("%8.3f",middle([r[1][j] for r in runs])); end
        @printf("   %20d   %.4f\n",count(r -> r[2],runs),middle([r[3] for r in runs]))
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ARGS == ["onset"] ? OnlineIdle.onset() :
    ARGS == ["setpoint"] ? OnlineIdle.setpoint() :
    OnlineIdle.main(parse(Int,ARGS[1]),parse(Int,ARGS[2]),"units" in ARGS,"keep" in ARGS)
end
