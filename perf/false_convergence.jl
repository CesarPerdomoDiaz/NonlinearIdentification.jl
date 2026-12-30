# Does `converged = true` ever hide a point away from the minimum?
# julia --project=. perf/false_convergence.jl [scale] [fits.csv] [family ...]
# julia --project=. perf/false_convergence.jl remedy
# The environment variable NLI_SEED replaces the seed.
# Synthetic records only. Every accepted point is handed to an independent
# solver: Levenberg-Marquardt in 256-bit arithmetic on parameters scaled by
# their true size, which can only go downhill. It stops when no output changes
# any more, not when the sum does. If one output feeds the other, it works in the
# transfer function coefficients of the larger one. The larger output fixes
# these, so the small one is free to move along the rest.
# A fit is false if this lowers the loss of any output by more than 1e-6 of its
# value and the way down has no hump, even if another output pays for it and the
# sum hardly changes. `sum` counts the false fits whose total loss falls by more
# than 1e-6 of its value, `over 1%` those without a warning in which an output is
# more than 1% above its value at the minimum, and `alarms` the fits at their
# minimum that warn of an unresolved output. `unproven` counts fits that the independent
# solver could not lower but where it had not come to its end either.
# Records without noise need a floor: 1e-9 of the output's variation.
using LinearAlgebra, NonlinearIdentification, Printf, Random, Statistics

setprecision(BigFloat, 256)
const SEED = parse(Int,get(ENV,"NLI_SEED","6120000"))
uniform(rng,n) = 2 .* rand(rng,n) .- 1
levels(n,period) = [isodd(k÷period) ? 1.0 : -1.0 for k in 1:n]

# (name, uses the past output, law, true parameters, input). Textbook sizes in SI units.
const PHYSICAL = [
    ("capacitor", false, (p,v)->p[1]*v + p[2]*v^2, [2.2e-12,-1e-13], (r,n)->4 .+ randn(r,n)),
    ("room heating", true, (p,T,q)->T + 60/p[1]*(q - p[2]*T), [3e6,150.0], (r,n)->2e3 .* (1 .+ levels(n,31)) .+ 50 .* randn(r,n)),
    ("stiffening spring", false, (p,x)->p[1]*x + p[2]*x^3, [4e4,5e11], (r,n)->3e-4 .* uniform(r,n)),
    ("RC charging", true, (p,y,u)->(a = exp(-1e-7/p[1]); a*y + (1-a)*p[2]*u), [8e-7,3.3], (r,n)->0.5 .+ 0.5 .* levels(n,19)),
    ("diode", false, (p,v)->p[1]*(exp(v/(0.02585p[2])) - 1), [2e-9,1.8], (r,n)->0.5 .+ 0.2 .* rand(r,n)),
    ("Arrhenius", false, (p,T)->p[1]*exp(-p[2]/(8.314T)), [5e7,4.5e4], (r,n)->290 .+ 80 .* rand(r,n)),
    ("Michaelis", false, (p,s)->p[1]*s/(p[2]+s), [2e-8,5e-5], (r,n)->4e-4 .* rand(r,n)),
    ("draining tank", true, (p,h,u)->h - p[1]*sqrt(abs(h)) + p[2]*u, [0.05,0.02], (r,n)->4 .+ levels(n,27) .+ 0.2 .* randn(r,n)),
    ("Stribeck", false, (p,v)->sign(v)*(p[1] + (p[2]-p[1])*exp(-(v/p[3])^2)) + p[4]*v, [5.0,9.0,4e-3,120.0], (r,n)->0.03 .* uniform(r,n)),
    ("friction", false, (p,v)->p[1]*tanh(v/p[2]) + p[3]*v, [25.0,2e-3,80.0], (r,n)->0.04 .* uniform(r,n)),
    ("thermistor", false, (p,T)->p[1]*exp(p[2]*(1/T - 1/298.15)), [4.7e3,3400.0], (r,n)->275 .+ 70 .* rand(r,n)),
    ("resonance", false, (p,f)->p[3]/sqrt((1-(f/p[1])^2)^2 + (f/(p[1]*p[2]))^2), [340.0,12.0,2e-5], (r,n)->250 .+ 200 .* rand(r,n)),
    ("actuator", true, (p,y,u)->p[1]*y + p[2]*tanh(p[3]*u), [0.8,3e4,2e-2], (r,n)->90 .* uniform(r,n)),
    ("wind profile", false, (p,z)->p[1]/0.4*log(abs(z/p[2])), [0.4,3e-2], (r,n)->2 .+ 80 .* rand(r,n)),
    ("cogging", false, (p,x)->p[1]*sin(2pi*x/p[2] + p[3]), [0.2,0.012,0.4], (r,n)->0.04 .* rand(r,n))]

# Rows of the residual by output, at any precision.
function map_rows(law, dynamic, d, objective)
    Y, X = big.(vec(d.y)), big.(vec(d.u))
    function (p)
        dynamic || return [[law(p,X[k]) - Y[k] for k in eachindex(Y)]]
        past, out = Y[1], similar(Y,length(Y)-1)
        for k in 2:length(Y)
            z = law(p,past,X[k-1])
            out[k-1] = z - Y[k]
            past = objective === :simulation ? z : Y[k]
        end
        [out]
    end
end

square(rows) = [sum(abs2,r) for r in rows]
finite(rows) = all(r -> all(isfinite,r), rows)

# The independent solver. `sizes` are the true sizes of the parameters. Returns
# every point on the way down and whether the search came to its end.
function descend(rows, start, lo, hi, sizes; iterations)
    guarded(q) = try rows(q) catch e; e isa DomainError || rethrow(); nothing end
    ok(z) = !isnothing(z) && finite(z)
    p, s = big.(start), big.(sizes)
    z = rows(p)
    loss, damping = sum(square(z)), big(1e-8)
    path, finished = [p], false
    for _ in 1:iterations
        columns = map(eachindex(p)) do j
            h = zeros(BigFloat,length(p)); h[j] = max(abs(p[j]),1e-9s[j])*big(1e-40)
            a, b = guarded(p+h), guarded(p-h)
            ok(a) && ok(b) || return zeros(BigFloat,sum(length,z))
            (reduce(vcat,a) .- reduce(vcat,b)) ./ 2h[j]
        end
        r = reduce(vcat,z)
        width = [norm(c) for c in columns]
        score = [iszero(w) ? w : dot(c,r)/w for (c,w) in zip(columns,width)]
        free = [j for j in eachindex(p) if width[j] > 0 && lo[j] < hi[j] &&
                !(p[j] <= lo[j] && score[j] >= 0) && !(p[j] >= hi[j] && score[j] <= 0)]
        isempty(free) && (finished = true; break)
        B = reduce(hcat,[columns[j] ./ width[j] for j in free])
        change = big(0.0)
        for attempt in 1:30
            # Many good steps leave almost no damping. Thirty increases must reach a short step.
            attempt == 2 && (damping = max(damping,big(1e-20)))
            F = lu(B'B + damping*I; check=false)
            if issuccess(F)
                q = copy(p); q[free] = clamp.(p[free] .- (F\(B'r)) ./ width[free], lo[free], hi[free])
                t = guarded(q)
                if ok(t) && sum(square(t)) < loss
                    change = maximum(abs.(square(z) .- square(t)) ./ max.(square(t),floatmin(Float64)))
                    p, z, loss = q, t, sum(square(t))
                    push!(path,p)
                    damping /= 30
                    break
                end
            end
            damping *= 10
        end
        # A damped step along a weak direction is small without being the last.
        finished = iszero(change) || change < 1e-12 && damping < 1e-60
        finished && break
    end
    path, finished
end

# Coordinates in which the larger of two coupled outputs says nothing about the
# last ones, and the way back. p = [a11,b1,a12,a22,b2,a21] for
# x1' = a11*x1 + a12*x2 + b1*u and x2' = a21*x1 + a22*x2 + b2*u. Without `mutual`
# a12 is missing and zero, with `indirect` b2.
function transfer_coordinates(y, mutual, indirect)
    second = norm(y[2,:] .- mean(y[2,:])) > norm(y[1,:] .- mean(y[1,:]))
    if !mutual
        second || return identity, identity
        return p -> ((a,b,c,d,e) = p; [a,c,e*b-a*d,d,e]), t -> ((a,c,g,d,e) = t; [a,(g+a*d)/e,c,d,e])
    end
    full(p) = indirect ? [p[1:4];0;p[5]] : p
    short(p) = indirect ? p[[1,2,3,4,6]] : p
    if second
        into = p -> ((a,b,k,o,d,c) = full(p); t = [a+o,a*o-k*c,c*b-a*d,c,a,d]; indirect ? t[1:5] : t)
        back = t -> ((s,q,g,c,a) = t; d = indirect ? zero(a) : t[6]; short([a,(g+a*d)/c,(a*(s-a)-q)/c,s-a,d,c]))
    else
        into = p -> ((a,b,k,o,d,c) = full(p); t = [a+o,a*o-k*c,b,k,o,k*d-o*b]; indirect ? t[1:5] : t)
        back = t -> ((s,q,b,k,o) = t; d = indirect ? zero(o) : (t[6]+o*b)/k; short([s-o,b,k,o,d,((s-o)*o-q)/k]))
    end
    into, back
end

# Is the accepted point a minimum, or can the loss be lowered from there, or only
# elsewhere? Also the largest ratio of loss to minimum among the outputs.
function verdict(c, r)
    here = square(c.rows(big.(r.parameters)))
    into, back = get(c,:coordinates,(identity,identity))
    start = into(big.(r.parameters))
    maximum(abs.(back(start) .- r.parameters)) <= 1e-60*maximum(abs,r.parameters) || error("coordinates")
    # A few searches along a flat valley are long. They matter most if nothing warns.
    iterations = isempty(r.warnings) ? 3000 : 400
    path, finished = into === identity ? descend(c.rows, start, c.lo, c.hi, c.sizes; iterations) :
        descend(c.rows ∘ back, start, fill(-Inf,length(start)), fill(Inf,length(start)), abs.(start); iterations)
    # Not rounded to Float64: with units far apart that alone can throw the small output off.
    there = square(c.rows(back(last(path))))
    sum(there) <= sum(here)*(1+big(1e-40)) || error("the reference ended above the fit")
    floor = [(1e-9*norm(y .- mean(y)) + 8eps()*norm(y))^2 for y in c.outputs]
    drop = here .- there
    total = sum(drop) > 1e-6*sum(there) + sum(floor)
    bad = total || any(k -> drop[k] > 1e-6*there[k] + floor[k], eachindex(drop))
    ratio = Float64(maximum((here .+ floor) ./ (there .+ floor)))
    bad || return (finished ? :minimum : :unproven), ratio, total
    top = sum(here)*(1+big(1e-12))
    line = [back(a .+ big(t).*(b .- a)) for (a,b) in zip(path,path[2:end]) for t in range(0,1;length=17)]
    hump = any(line) do q
        z = try c.rows(q) catch e; e isa DomainError || rethrow(); return true end
        !finite(z) || sum(square(z)) > top
    end
    hump ? :elsewhere : :improvable, ratio, total
end

map_case(law, dynamic, d, start, sizes; objective=:prediction, lo=fill(-Inf,length(start)),
         hi=fill(Inf,length(start)), options...) =
    (; rows=map_rows(law,dynamic,d,objective), lo, hi, sizes, outputs=[vec(d.y)],
       solve=() -> fitmap(ParametricMap(:law,law,dynamic ? [Y(1),U(1)] : [U(0)];
                          contemporaneous=dynamic ? Int[] : [1]), d, start; objective,
                          (all(isinf,lo) && all(isinf,hi) ? (;) : (;lower=lo,upper=hi))..., options...))

# Known laws in arbitrary units, started `decades` away, some of them at zero.
function physical(rng, i; decades, zeros_, n=140)
    name, dynamic, law, truth, draw = PHYSICAL[mod1(i,length(PHYSICAL))]
    q, x = length(truth), draw(rng,n)
    y = zeros(n)
    if dynamic
        y[1] = name == "draining tank" ? 1.5 : 0.0
        for k in 2:n; y[k] = law(truth,y[k-1],x[k-1]); end
    else
        y .= law.(Ref(truth),x)
    end
    y .+= rand(rng,(0.0,1e-5,1e-3,0.03))*std(y) .* randn(rng,n)
    unit, yu, xu = 10.0 .^ rand(rng,-9:9,q), 10.0^rand(rng,-6:6), 10.0^rand(rng,-6:6)
    start = truth .* 10.0 .^ (rand(rng,decades) .* uniform(rng,q))
    rand(rng) < zeros_ && (start[rand(rng,1:q)] = 0.0)
    lo, hi = fill(-Inf,q), fill(Inf,q)
    if rand(rng) < 1/3
        a, b = truth .* 10.0 .^ -rand(rng,q), 1.1 .* truth
        rand(rng,Bool) && (j = rand(rng,1:q); b[j] = 0.96truth[j])   # an active bound
        lo, hi = min.(a,b,start), max.(a,b,start)
    end
    scaled = dynamic ? ((p,y,u) -> yu*law(ntuple(j->p[j]/unit[j],q),y/yu,u/xu)) :
                       ((p,u) -> yu*law(ntuple(j->p[j]/unit[j],q),u/xu))
    objective = dynamic ? rand(rng,(:prediction,:simulation)) : :prediction
    map_case(scaled,dynamic,Experiment(yu .* y,xu .* x,1.0),start .* unit,abs.(truth) .* unit;
             objective,lo=lo .* unit,hi=hi .* unit,maxiter=100)
end

# Laws that are linear in their parameters, one or all of them started at zero.
function linear_zero(rng, i; n=80)
    powers = rand(rng,((1,),(1,2),(1,3),(0,1,2)))
    q, size = length(powers), 10.0^rand(rng,-12:12)
    x = size .* (rand(rng,Bool) ? rand(rng,n) : uniform(rng,n))
    natural = 10.0^rand(rng,-9:9) .* [size^-k for k in powers] .* 10.0 .^ (0.5 .* uniform(rng,q))
    truth = natural .* rand(rng,(-1,1),q)
    y = [sum(truth[j]*v^powers[j] for j in 1:q) for v in x]
    y .+= rand(rng,(0.0,1e-5,1e-2))*maximum(abs,y) .* randn(rng,n)
    start = truth .* 2.0 .^ uniform(rng,q)
    rand(rng,Bool) ? fill!(start,0.0) : (start[rand(rng,1:q)] = 0.0)
    wide = rand(rng) < 0.3 ? natural .* 10.0^rand(rng,1:6) : fill(Inf,q)
    map_case((p,x)->sum(p[j]*x^powers[j] for j in 1:q),false,Experiment(y,x,1.0),start,natural;
             lo=-wide,hi=wide,maxiter=100)
end

# a*g(b*x) with b at zero. log1p and the root exist on one side of the start only
# once the step is too long.
function curved_zero(rng, i; n=100)
    name, g = rand(rng,(("tanh",tanh),("ratio",x->x/(1+abs(x))),("expm1",expm1),
                        ("log1p",x->x > -1 ? log1p(x) : throw(DomainError(x))),
                        ("root",x->x > -1 ? sqrt(1+x)-1 : throw(DomainError(x)))))
    size = 10.0^rand(rng,-15:15)
    x = size .* (rand(rng,Bool) ? 2 .* rand(rng,n) : 0.8 .* uniform(rng,n))
    a, b = 10.0^rand(rng,-6:6), rand(rng,(0.5,1.0))/size
    y = a .* g.(b .* x)
    y .+= rand(rng,(0.0,1e-4,1e-2))*maximum(abs,y) .* randn(rng,n)
    box = rand(rng) < 0.3
    lo, hi = box ? ([0.1a,0.0],[10a,20/size]) : (fill(-Inf,2),fill(Inf,2))
    map_case((p,x)->p[1]*g(p[2]*x),false,Experiment(y,x,1.0),[a*2.0^only(uniform(rng,1)),0.0],
             [a,1/size]; lo,hi,maxiter=100)
end

# Times and frequencies: a large offset with a narrow range of interest.
function offset(rng, i; n=100)
    width = 10.0^rand(rng,-3:3)
    centre = width*10.0^rand(rng,2:8)
    x = centre .+ width .* sort(6 .* rand(rng,n) .- 3)
    kind = rand(rng,1:5)
    gain, noise = 10.0^rand(rng,-3:3), rand(rng,(1e-5,1e-3,1e-2))
    if kind == 1       # when did the ramp start?
        y = gain .* (x .- centre)./width
        law, truth, spread = (p,x)->gain*(x-p[1])/width, [centre], [width]
    elseif kind == 2   # one clock against another
        y = centre .+ 0.3width .+ 1.00004 .* (x .- centre)
        law, truth, spread, x = (p,x)->p[1]+p[2]*x, [centre+0.3width,1.00004], [width,1.0], x .- centre
    else
        shape = (tanh, z->exp(-z^2), z->inv(1+z^2))[kind-2]
        y = gain .* shape.((x .- centre .- 0.3width)./width)
        law, truth, spread = (p,x)->p[1]*shape((x-p[2])/p[3]), [gain,centre+0.3width,width], [gain,width,width]
    end
    y = y .+ noise*std(y) .* randn(rng,n)
    start = truth .+ 0.5 .* spread .* uniform(rng,length(truth))
    kind == 2 && rand(rng,Bool) && (start = [0.0,1.0])
    map_case(law,false,Experiment(y,x,1.0),start,spread;maxiter=100)
end

# Laws whose slope jumps or is infinite at a parameter value.
function kinks(rng, i; n=80)
    signed(z) = sign(z)*sqrt(abs(z))
    g = rand(rng,(signed, z->max(zero(z),z), z->z*abs(z), z->tanh(z/0.02)+z/2, z->z > 0 ? 1-exp(-5z) : zero(z)))
    x = rand(rng,(uniform(rng,n), 0.6 .* rand(rng,(-1.0,1.0),n), fill(0.3,n) .+ 1e-6 .* randn(rng,n),
                  rand(rng,(-0.5,0.0,0.5),n)))
    zero_, gain = rand(rng,(0.0,0.1,-0.25)), 1.7
    y = gain .* g.(x .- zero_) .+ rand(rng,(0.0,1e-6,1e-3,0.03)) .* randn(rng,n)
    first = zero_ + 0.4randn(rng)
    rand(rng,Bool) ?
        map_case((p,x)->p[1]*g(x-p[2]),false,Experiment(y,x,1.0),[gain*2.0^only(uniform(rng,1)),first],[1.0,1.0];maxiter=100) :
        map_case((p,x)->gain*g(x-p[1]),false,Experiment(y,x,1.0),[first],[1.0];maxiter=100)
end

# Two outputs in units that differ by up to 1e14, refined from least squares.
# Uncoupled, or the first drives the second. If `mutual`, each drives the other,
# and the second may have no input of its own.
function two_outputs(rng, i; n=160, ratios=-14:14, mutual=false, coupled=mutual,
                     poles=(0.9,0.8), gains=(0.1,0.2), drive=0.15, sensor=0.02)
    ratio = 10.0^rand(rng,ratios)
    cascade = coupled || rand(rng,Bool)
    back = mutual ? -gains[1] : 0.0
    indirect = mutual && rand(rng,Bool)
    a, b, c = [poles[1],gains[1],0.0], [poles[2],indirect ? 0.0 : gains[2],0.0], cascade ? drive : 0.0
    u = levels(n,17) .+ 0.4 .* randn(rng,n)
    y = zeros(2,n)
    process = rand(rng,(0.0,0.02))
    for k in 2:n
        y[1,k] = a[1]*y[1,k-1] + a[2]*u[k-1] + back*y[2,k-1] + process*randn(rng)
        y[2,k] = b[1]*y[2,k-1] + b[2]*u[k-1] + c*y[1,k-1] + process*randn(rng)
    end
    y .+= [sensor,rand(rng,(1e-3,0.02,0.2))] .* randn(rng,2,n)
    y[2,:] .*= ratio
    d = Experiment(y,u,1.0)
    terms = [mutual ? [Y(1,1),U(1),Y(1,2)] : [Y(1,1),U(1)],
             indirect ? [Y(1,2),Y(1,1)] : cascade ? [Y(1,2),U(1),Y(1,1)] : [Y(1,2),U(1)]]
    objective = rand(rng,(:prediction,:simulation,:simulation))
    Y_, U_ = big.(y), big.(u)
    f = mutual ? 4 : 3   # first parameter of the second equation
    function rows(p)
        x1, x2 = Y_[1,1], Y_[2,1]
        z = [zeros(BigFloat,n-1) for _ in 1:2]
        for k in 2:n
            f1 = p[1]*x1 + p[2]*U_[k-1] + (mutual ? p[3]*x2 : 0)
            f2 = p[f]*x2 + (indirect ? 0 : p[f+1]*U_[k-1]) + (cascade ? p[end]*x1 : 0)
            z[1][k-1], z[2][k-1] = f1 - Y_[1,k], f2 - Y_[2,k]
            x1, x2 = objective === :simulation ? (f1,f2) : (Y_[1,k],Y_[2,k])
        end
        z
    end
    m = mutual ? fit(NARX(terms),d) : fitted(NARX(terms),d,[a[1:2] .* (1 .+ 0.3 .* [-1,1] .* rand(rng,2)),
        [b[1]*(1-0.4rand(rng)),ratio*b[2]*2rand(rng),(cascade ? [ratio*c*2rand(rng)] : Float64[])...]])
    sizes = [1.0; gains[1]; mutual ? [gains[1]/ratio] : Float64[]; 1.0; indirect ? Float64[] : [gains[2]*ratio];
             cascade ? [drive*ratio] : Float64[]]
    coordinates = cascade && objective === :simulation ? transfer_coordinates(y,mutual,indirect) : (identity,identity)
    (; rows, lo=fill(-Inf,length(sizes)), hi=fill(Inf,length(sizes)), sizes, coordinates, record=d,
       outputs=[y[1,:],y[2,:]], solve=() -> refine(m,d;objective,maxiter=100))
end

# A precise small output drives a larger one, through a weak coupling or with slow
# poles in short records. Here the sum says least about the small one.
function weak_drive(rng, i)
    decades(a,b) = 10.0^(a+(b-a)*rand(rng))
    slow = rand(rng,Bool)
    poles = slow ? (1-decades(-3,-1),1-decades(-3,-1)) : (0.9,0.8)
    gains = 1 .- poles
    two_outputs(rng,i;n=slow ? rand(rng,(30,60,300)) : 160,ratios=1:8,mutual=rand(rng,Bool),coupled=true,
                poles,gains,drive=slow ? gains[2] : gains[2]*decades(-4,-1),sensor=decades(-4,-2))
end

# Well scaled problems, the everyday case.
function ordinary(rng, i; n=rand(rng,(80,200)))
    if i % 4 == 0
        c = two_outputs(rng,i;n=160,ratios=0:0)
        return c
    end
    law, truth = rand(rng,(((p,y,u)->p[1]*y+p[2]*tanh(p[3]*u),[0.7,1.1,0.8]),
                           ((p,y,u)->p[1]*y+p[2]*u/(p[3]+abs(u)),[0.4,1.3,0.6]),
                           ((p,y,u)->(a=exp(-1/p[1]);a*y+(1-a)*p[2]*u),[5.0,1.5]),
                           ((p,y,u)->p[1]*y+p[2]*u+p[3],[0.85,0.4,2.0]),
                           ((p,y,u)->p[1]*y-p[2]*y^3+p[3]*u,[0.9,0.04,0.5])))
    q, u, y = length(truth), 1.4 .* uniform(rng,n), zeros(n)
    noise = rand(rng,(0.0,1e-3,0.05))
    for k in 2:n; y[k] = law(truth,y[k-1],u[k-1]) + noise*randn(rng); end
    start = truth .* (1 .+ rand(rng,(0.1,0.4,0.8)) .* uniform(rng,q))
    rand(rng) < 0.1 && (start[q] = 0.0)
    lo, hi = rand(rng,Bool) ? (fill(-Inf,q),fill(Inf,q)) :
             (min.(start,0.0),max.(start,truth .* [1.0;fill(rand(rng,(0.95,3.0)),q-1)]))
    map_case(law,true,Experiment(y,u,1.0),start,truth;lo,hi,objective=rand(rng,(:prediction,:simulation)),
             maxiter=rand(rng,(30,100)))
end

# A weak curved effect on a large steady reading, such as a crystal of 5 MHz that
# falls by 0.5 Hz. The input and its parameter may have any unit.
function weak_effect(rng, i; n=120)
    g, span = rand(rng,((z->z/(1+z),4.0),(z->log1p(max(z,-1.0)),10.0),(z->1-exp(-z),3.0),(tanh,2.0)))
    steady = 10.0^rand(rng,-3:7)
    effect, rate = steady*10.0^rand(rng,-9:-5), 10.0^rand(rng,-9:9)
    x = span/rate .* rand(rng,n)
    y = steady .+ effect .* g.(rate .* x)
    y .+= rand(rng,(0.005,0.02,0.05))*effect .* randn(rng,n)
    start = [y[1]; [effect,rate] .* 1.6 .^ uniform(rng,2)]
    map_case((p,x)->p[1]+p[2]*g(p[3]*x),false,Experiment(y,x,1.0),start,[effect,effect,rate];maxiter=100)
end

# A free run started with a pole on or outside the unit circle. The start grows by up to
# exp(60) over the record, so the last samples decide everything and rounding is large.
function unstable_start(rng, i; n=rand(rng,(40,120,300)))
    law, truth = rand(rng,(((p,y,u)->p[1]*y+p[2]*u,[0.8,0.5]),
                           ((p,y,u)->p[1]*y+p[2]*u+p[3],[0.9,0.4,0.3]),
                           ((p,y,u)->p[1]*y+p[2]*tanh(p[3]*u),[0.7,1.1,0.8])))
    q, u, y = length(truth), 1.4 .* uniform(rng,n), zeros(n)
    y[1] = rand(rng,(0.0,1.0,-3.0))
    noise = rand(rng,(0.0,1e-3,0.05))
    for k in 2:n; y[k] = law(truth,y[k-1],u[k-1]) + noise*randn(rng); end
    start = truth .* (1 .+ 0.8 .* uniform(rng,q))
    start[1] = exp(60rand(rng)/n)
    map_case(law,true,Experiment(y,u,1.0),start,truth;objective=:simulation,maxiter=rand(rng,(30,100)))
end

# Two inputs that share almost everything, such as two sensors on one quantity.
# Only their small difference tells the two gains apart.
function near_equal(rng, i; n=100)
    shared, own = randn(rng,n) .+ rand(rng,(0.0,3.0)), randn(rng,n)
    gap = 10.0^-(5+5rand(rng))
    x = [shared shared .+ gap .* own]
    y = 0.7 .* shared .+ 10.0^only(uniform(rng,1)) .* own .+ 0.1 .* randn(rng,n)
    d = Experiment(y,permutedims(x),1.0)
    X, Y_ = big.(x), big.(y)
    m = fitted(NARX([U(0,1),U(0,2)];contemporaneous=1:2),d,[0.5,0.2] .* (1 .+ rand(rng,2)))
    (; rows=p -> [X*p .- Y_], lo=fill(-Inf,2), hi=fill(Inf,2), sizes=[1.0,1.0]/gap, outputs=[y],
       solve=() -> refine(m,d;objective=:prediction,maxiter=200))
end

const FAMILIES = [
    ("physical laws, within 2 decades", 1500, (rng,i)->physical(rng,i;decades=(0.3,1.0,2.0),zeros_=0.0)),
    ("physical laws, 0 to 5 decades or zero", 1500, (rng,i)->physical(rng,i;decades=(0.0,1.0,3.0,5.0),zeros_=0.4)),
    ("linear laws from zero", 1000, linear_zero),
    ("curved laws from zero", 1000, curved_zero),
    ("large offsets", 800, offset),
    ("two outputs in unlike units", 800, two_outputs),
    ("roots, kinks and dead zones", 800, kinks),
    ("ordinary fits", 1200, ordinary),
    ("outputs that drive each other", 400, (rng,i)->two_outputs(rng,i;mutual=true)),
    ("weak effects on a large reading", 400, weak_effect),
    ("nearly equal inputs", 400, near_equal),
    ("small output that drives a larger one", 800, weak_drive),
    ("free runs from an unstable start", 800, unstable_start)]

function study(scale=1.0, path=nothing, only_=1:length(FAMILIES))
    lines = String[]
    @printf("%-39s %5s %9s %6s %6s %6s %7s %9s %9s %7s %8s %7s\n","family","fits","converged","false","warned","sum","over 1%","largest","elsewhere","alarms","unproven","solver s")
    for f in only_
        name, count_, draw = FAMILIES[f]
        fits, tally, seconds, examples = round(Int,scale*count_), Dict{Symbol,Int}(), 0.0, String[]
        largest = 1.0   # loss over minimum among the false fits without a warning
        for i in 1:fits
            c = draw(Xoshiro(SEED + 100_000*f + i),i)
            r = c.solve()
            seconds += i > 20 ? (@elapsed c.solve()) : 0.0
            state, ratio, total = r.converged ? verdict(c,r) : (:open,NaN,false)
            warned = !isempty(r.warnings)
            key = state === :improvable ? (warned ? :warned : :silent) : state
            tally[key] = get(tally,key,0)+1
            state === :improvable && total && (tally[:total] = get(tally,:total,0)+1)
            key === :silent && (largest = max(largest,ratio))
            key === :silent && ratio > 1.01 && (tally[:over] = get(tally,:over,0)+1)
            state === :minimum && :unresolved_output in r.warnings && (tally[:alarm] = get(tally,:alarm,0)+1)
            key === :silent && length(examples) < 12 && push!(examples,@sprintf("    fit %d %s after %d steps, loss/minimum %.4g",
                i,r.reason,length(r.trace)-1,ratio))
            push!(lines,join((f,i,r.converged,r.reason,length(r.trace)-1,key,total,isempty(r.warnings) ? "none" : join(r.warnings,"+"),
                ratio,r.loss,join(r.parameters,";")),","))
        end
        n(k) = get(tally,k,0)
        @printf("%-39s %5d %9d %6d %6d %6d %7d %9.5f %9d %7d %8d %7.1f\n",name,fits,fits-n(:open),n(:silent)+n(:warned),n(:warned),n(:total),n(:over),largest,n(:elsewhere),n(:alarm),n(:unproven),seconds)
        foreach(println,examples)
    end
    isnothing(path) || write(path,"family,fit,converged,reason,steps,verdict,sum_falls,warnings,loss_over_minimum,loss,parameters\n"*join(lines,"\n")*"\n")
    nothing
end

# Repeat the coupled free runs that warn, with the second output in units that
# give it the size of the first. This is what the manual advises. Also count how
# many of all these fits converge, by the ratio of the two outputs.
function remedy(seeds=(6120000,7340000,8450000))
    warned = converged = clean = 0
    near, far = [0,0], [0,0]   # converged and all
    for seed in seeds, i in 1:400
        c = two_outputs(Xoshiro(seed+900_000+i),i;mutual=true)
        c.coordinates == (identity,identity) && continue
        r = c.solve()
        ratio = abs(log10(std(c.record.y[2,:])/std(c.record.y[1,:])))
        ratio < 1 && (near .+= (r.converged,1))
        ratio > 3 && (far .+= (r.converged,1))
        r.converged && !isdisjoint(r.warnings,(:unresolved_output,:unidentified)) || continue
        d = Experiment(c.record.y .* [1,std(c.record.y[1,:])/std(c.record.y[2,:])],c.record.u,1.0)
        q = refine(fit(NARX([eq.terms for eq in r.model.equations]),d),d;maxiter=100)
        warned += 1
        converged += q.converged
        clean += q.converged && isempty(q.warnings)
    end
    println("Converged: $(near[1]) of $(near[2]) with outputs within a factor of 10, $(far[1]) of $(far[2]) beyond a factor of 1000")
    println("$warned coupled fits warned. In units of similar size $converged converged, $clean without a warning")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    ARGS == ["remedy"] ? remedy() :
    study(length(ARGS) > 0 ? parse(Float64,ARGS[1]) : 1.0, length(ARGS) > 1 && ARGS[2] != "-" ? ARGS[2] : nothing,
          length(ARGS) > 2 ? parse.(Int,ARGS[3:end]) : 1:length(FAMILIES))
end
