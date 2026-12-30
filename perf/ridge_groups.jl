# Ridge fits of nearly equal sensors on the rank limit and of totals. Synthetic records only.
# julia --project=. --threads=4 perf/ridge_groups.jl
# With --fresh 1 to 4, 7, 9 or 11 it repeats the seeds of earlier studies.
# The rules and warnings tested there were refused, so the code of this checkout gives the
# figures of the fits without them.
# Reference: one gain for each group of equal sensors, split as the penalty wants for exact
# copies, solved in 256-bit arithmetic without the package. For a total beside its channels
# it is the exact minimum. The figure is the root of the penalized loss over that of the
# reference. Only fits that lost rank count.
# Each record has its own integer seed, so the output does not depend on the threads.
using LinearAlgebra, NonlinearIdentification, Printf, Random
setprecision(BigFloat,256)

const constant_term = NonlinearIdentification.constant
only_equation(m) = only((m isa DirectModel ? m.model : m).equations)
function reference(A, z, penalty, groups)
    B = [A*groups;Diagonal(sqrt.(penalty))*groups]
    scale = [norm(c) for c in eachcol(B)]
    C = B ./ scale'
    groups*(((C'C)\(C'*[z;zeros(BigFloat,length(penalty))])) ./ scale)
end
# Fits that are too high and do not carry both warnings about the rank.
const unflagged = Threads.Atomic{Int}(0)
root(A, z, penalty, c) = sqrt(sum(abs2,A*c-z)+sum(penalty .* abs2.(c)))
function score(e, A, z, penalty, best)
    ratio = Float64(root(A,z,penalty,oftype.(best,e.coefficients))/best)
    ratio > 1.02 && !issubset([:rank_deficient,:rank_ambiguous],e.warnings) && Threads.atomic_add!(unflagged,1)
    ratio
end

# Sensors in Pa and two strain gauges, all in Float32. With `scaled` every channel is divided
# by its typical value before it is stored.
function gauges(sensors, agree, seed; scaled=false)
    rng = Xoshiro(seed)
    n, p = 60, sensors+2
    pressure = 1e5 .* (1 .+ 0.3 .* randn(rng,n))
    strain = 1e-6 .* (1 .+ 0.3 .* randn(rng,n))
    X = reduce(hcat,[pressure .* (1 .+ (j > 1)*agree .* randn(rng,n)) for j in 1:sensors])
    X = [X strain strain .* (1 .+ agree .* randn(rng,n))]
    scaled && (X ./= [fill(1e5,1,sensors) fill(1e-6,1,2)])
    X = Float32.(X)
    y = Float32.(pressure ./ 1e5 .+ strain ./ 1e-6 .+ 0.05 .* randn(rng,n))
    spec = NARX([U(0,j) for j in 1:p];contemporaneous=1:p)
    e = only_equation(fit(spec,Experiment(y,permutedims(X),1.0),LeastSquares(ridge=1e-6)))
    e.rank == p && return Float64[]
    A, z, penalty = big.(X), big.(y), fill(big(1e-6),p)
    best = reference(A,z,penalty,[[ones(sensors);0;0] [zeros(sensors);1;1]])
    [score(e,A,z,penalty,root(A,z,penalty,best))]
end

# Two to four groups in units up to 30 decades apart. Sensors of a group agree to 1 to 60
# machine epsilon. With idle inputs, a constant, two records of either weighting.
function random_groups(seed)
    rng = Xoshiro(9_900_000+seed)
    T = rand(rng,(Float32,Float32,Float64))
    n = rand(rng,(12,60,200))
    close = eps(T)*exp10(log10(60.0)*rand(rng))
    span = rand(rng,T === Float32 ? (3:14) : (8:30))
    X, group, ratio, y = zeros(n,0), Int[], Float64[], zeros(n)
    count = rand(rng,(2,2,2,3,3,4))
    top = exp10(T === Float32 ? 5 : 8)
    for g in 1:count
        a = rand(rng,(1.0,1.0,0.0)) .+ rand(rng,(0.3,0.05)) .* randn(rng,n)
        unit = g == 1 ? top : g == 2 ? top*exp10(-span) : top*exp10(-span*rand(rng))
        y .+= rand(rng,(1.0,-1.0,0.3)) .* a
        for c in 1:(g == 1 ? rand(rng,2:3) : rand(rng,(1,1,1,2)))
            r = rand(rng,(1.0,1.0,1.0,1.0,1.0,2.0^-10))
            X = [X r .* unit .* a .* (1 .+ (c == 1 ? 0.0 : close) .* randn(rng,n))]
            push!(group,g)
            push!(ratio,r)
        end
    end
    idle = rand(rng,(0,1,2,3,4,8,12))
    X = [X zeros(n,idle)]
    append!(group,zeros(Int,idle))
    append!(ratio,zeros(idle))
    order = randperm(rng,size(X,2))
    X, group, ratio = T.(X[:,order]), group[order], ratio[order]
    p = length(group)
    y = T.(y .+ 0.05 .* randn(rng,n))
    ridge = exp10(rand(rng,-14:2:2))
    free = Int(rand(rng,(false,false,true)))
    two = n >= 60 && rand(rng,Bool)
    weighting = two ? rand(rng,(:rows,:records)) : :rows
    record(rows,id) = Experiment([zero(T);y[rows]],permutedims([zeros(T,1,p);X[rows,:]]),1.0;id)
    cut = n÷5
    ds = two ? [record(1:cut,"a"),record(cut+1:n,"b")] : [record(1:n,"a")]
    spec = NARX([[constant() for _ in 1:free];[U(0,j) for j in 1:p]];contemporaneous=1:p,warmup=1)
    D = designmatrix(spec,ds;weighting)
    A, z = big.(D.X), big.(D.y)
    penalty = big.([zeros(free);fill(ridge,p)])
    M = zeros(BigFloat,p+free,count+free)
    free == 1 && (M[1,1] = 1)
    for g in 1:count, j in findall(==(g),group)
        M[j+free,g+free] = big(ratio[j])/sum(abs2,big.(ratio[group .== g]))
    end
    best = root(A,z,penalty,reference(A,z,penalty,M))
    solver = LeastSquares(;ridge)
    routes = Any[() -> fit(spec,ds,solver;weighting),() -> fit(spec,ds,solver;weighting,blockrows=9),
                 () -> fit(spec,ds,LeastSquares(;ridge,method=:svd);weighting)]
    weighting === :rows && push!(routes,() -> (o = OnlineQR(spec,first(ds)); foreach(d -> push!(o,d),ds); fit(o,solver)))
    out = Float64[]
    for route in routes
        e = only_equation(route())
        e.rank == p+free && continue
        push!(out,score(e,A,z,penalty,best))
    end
    out
end
# One pressure in Pa recorded twice among ten channels of order 1e-3, few samples per term.
# `level` is added to the response, which has a deviation of about one, with a free `constant`
# or with an `inlet` that has the same level, as two temperatures in kelvin. The first `held`
# of the ten channels stand still, and `copied` repeats the last one in another unit.
function crowd(seed, ridge; scaled=false, constant=false, level=0.0, held=0, copied=false, inlet=false)
    rng = Xoshiro(6_600_000+seed)
    n, others = 36, 10
    agree = 4e-6+3e-6rand(rng)
    pressure = 1 .+ 0.3 .* randn(rng,n)
    rest = 1 .+ 0.3 .* randn(rng,n,others)
    rest[:,1:held] .= 1
    X = [pressure .* (1 .+ agree .* randn(rng,n,2)) rest]
    X = Float32.(scaled ? X : X .* [1e5 1e5 fill(1e-3,1,others)])
    y = pressure .+ rest*ones(others) ./ sqrt(others) .+ 0.05 .* randn(rng,n) .+ level
    p = others+2
    M = [[1;1;zeros(others)] [zeros(2,others);Matrix(1.0I,others,others)]]
    if copied
        X = [X X[:,p] ./ 1024]
        M = [M;zeros(1,others+1)]
        M[p:p+1,end] = [1,1/1024] ./ (1+1/1024^2)
        p += 1
    end
    if inlet
        warm = level .+ randn(rng,n)
        y = y .+ warm .- level
        X = [X Float32.(scaled ? warm ./ level : warm)]
        M = [M zeros(p);zeros(1,size(M,2)) 1]
        p += 1
    end
    y = Float32.(y)
    spec = NARX([[constant_term() for _ in 1:constant];[U(0,j) for j in 1:p]];contemporaneous=1:p)
    e = only_equation(fit(spec,Experiment(y,permutedims(X),1.0),LeastSquares(;ridge)))
    e.rank == p+constant && return Float64[]
    A, z, penalty = big.(X), big.(y), fill(big(ridge),p)
    if constant
        A, penalty = [ones(n) A], [0;penalty]
        M = [1 zeros(1,size(M,2));zeros(p) M]
    end
    [score(e,A,z,penalty,root(A,z,penalty,reference(A,z,penalty,M)))]
end
# One slow pressure in Pa with three lags beside two lags of small quick signals. The lags of
# the pressure differ by a few millionths and are the group.
function slow_lags(seed, ridge; scaled=false)
    rng = Xoshiro(6_700_000+seed)
    n, quick = 43, 5
    step = exp10(-5.7+0.9rand(rng))
    slow = 1 .+ 0.2 .* sin.(2pi*rand(rng) .+ 5step .* (1:n)) .+ step/3 .* randn(rng,n)
    rest = 1 .+ 0.3 .* randn(rng,n,quick)
    y = [zeros(1);slow[1:n-1] .+ rest[1:n-1,:]*ones(quick) ./ sqrt(quick)] .+ 0.05 .* randn(rng,n)
    X = scaled ? [slow rest] : [1e5 .* slow 1e-6 .* rest]
    d = Experiment(Float32.(y),permutedims(Float32.(X)),1.0)
    spec = NARX([[U(l,1) for l in 1:3];[U(l,j) for j in 2:quick+1 for l in 1:2]])
    e = only_equation(fit(spec,d,LeastSquares(;ridge)))
    p = length(e.terms)
    e.rank == p && return Float64[]
    D = designmatrix(spec,d)
    A, z, penalty = big.(D.X), big.(D.y), fill(big(ridge),p)
    M = [[ones(3);zeros(2quick)] [zeros(3,2quick);Matrix(1.0I,2quick,2quick)]]
    [score(e,A,z,penalty,root(A,z,penalty,reference(A,z,penalty,M)))]
end
# Two static pressures, each recorded twice, and a response that follows their difference.
# With `exact` the first record of each has no error, and the reference profits from that.
function differential(exact, seed)
    rng = Xoshiro(7_700_000+seed)
    n = 100
    ratio = exp10(rand(rng,(-2.0,-3.0,-3.5,-4.0)))
    agree = exp10(-7.5+1.7rand(rng))
    ridge = exp10(rand(rng,-10:2:-2))
    first_side = 1e5 .* (1 .+ rand(rng,(0.1,0.01)) .* randn(rng,n))
    difference = 1e5*ratio .* (1 .+ 0.5 .* randn(rng,n))
    second_side = first_side .- difference
    wobble() = 1 .+ agree .* randn(rng,n)
    bar = rand(rng,(1.0,1e-5))
    noisy(v) = exact ? v : v .* wobble()
    X = Float32.([noisy(first_side) first_side .* wobble() .* bar noisy(second_side) second_side .* wobble() .* bar])
    y = Float32.(difference ./ (1e5*ratio) .+ rand(rng,(0.05,0.01,0.003)) .* randn(rng,n))
    spec = NARX([U(0,j) for j in 1:4];contemporaneous=1:4)
    e = only_equation(fit(spec,Experiment(y,permutedims(X),1.0),LeastSquares(;ridge)))
    e.rank == 4 && return Float64[]
    A, z, penalty = big.(X), big.(y), fill(big(ridge),4)
    gains = [1/(1+bar^2),bar/(1+bar^2)]
    best = reference(A,z,penalty,[[gains;0;0] [0;0;gains]])
    [score(e,A,z,penalty,root(A,z,penalty,best))]
end

# A supply pressure recorded twice beside a difference that the model needs: the flow through a
# filter from two absolute pressures, or the rate of a slow temperature in kelvin from two
# lags. With current loops in ampere and a free constant. Only fits that lose one direction and
# keep that difference count.
function needed(kind, seed; scaled=false)
    rng = Xoshiro((kind === :flow ? 5_500_000 : 5_600_000)+seed)
    loops = rand(rng,(6,20,40))
    n = rand(rng,(loops+10,3loops,100))
    change = randn(rng,n)
    if kind === :flow
        high = 2e5 .* (1 .+ 0.1 .* randn(rng,n))
        two = [high high .- exp10(1+2rand(rng)) .* change]
    else
        step = exp10(-2+2rand(rng))
        warm = 300 .+ step .* accumulate((a,b) -> 0.98a+b,[randn(rng);change])
        two = [warm[2:end] warm[1:end-1]]
        change = diff(warm) ./ step
    end
    supply = 1 .+ 0.3 .* randn(rng,n)
    current = 0.012 .+ 0.003 .* randn(rng,n,loops)
    X = [ones(n) two 1e5 .* supply .* (1 .+ exp10(-6+1.5rand(rng)) .* randn(rng,n,2)) current]
    scaled && (X ./= [1 fill(kind === :flow ? 2e5 : 300.0,1,2) 1e5 1e5 fill(0.012,1,loops)])
    X = Float32.(X)
    y = 2 .* change .+ supply .+ (current .- 0.012)*randn(rng,loops) ./ (0.003sqrt(loops))
    y = Float32.(y .+ rand(rng,(0.0,300.0)) .+ 0.05 .* randn(rng,n))
    p, ridge = loops+5, exp10(-8+mod(seed,9))
    spec = NARX([constant_term();[U(0,j) for j in 1:p-1]];contemporaneous=1:p-1)
    e = only_equation(fit(spec,Experiment(y,permutedims(X[:,2:end]),1.0),LeastSquares(;ridge)))
    unit = Float64.(X)
    unit ./= [norm(v) for v in eachcol(unit)]'
    limit = p*eps(Float32)*opnorm(unit)
    kept = svdvals(unit[:,setdiff(1:p,5)])[end]
    e.rank == p-1 && kept > limit || return Float64[]
    A, z, penalty = big.(X), big.(y), big.([0;fill(ridge,p-1)])
    M = Matrix(1.0I,p,p)[:,setdiff(1:p,5)]
    M[4:5,4] .= 0.5
    [score(e,A,z,penalty,root(A,z,penalty,reference(A,z,penalty,M)))]
end

# Many channels with a common level beside their total. With `pair` also two records of one
# sensor in a unit of its own that differ by 0.3 to 1 times what the rank limit resolves.
# Their reference is one shared gain.
function totals(channels, seed; pair=false)
    rng = Xoshiro(8_800_000+seed)
    n = 2channels+100
    X = 1 .+ 0.3 .* randn(rng,n,channels)
    weights = isodd(seed) ? ones(channels) : exp10.(-3 .* rand(rng,channels))
    total = X*weights
    X = Float32.([X total])
    y = Float32.(total ./ norm(weights) .+ 0.05 .* randn(rng,n))
    ridge = rand(rng,(1.0,100.0))
    M = Matrix(1.0I,channels+1,channels+1)
    if pair
        level = 1 .+ 0.3 .* randn(rng,n)
        unit = rand(rng,(1e5,1.0,1e-3))
        limit = (channels+3)*eps(Float32)*opnorm(Float64.(X) ./ [norm(Float64.(c)) for c in eachcol(X)]')
        agree = sqrt(2)*limit*exp10(-0.5rand(rng))
        X = [X Float32.([level level .* (1 .+ agree .* randn(rng,n))] .* unit)]
        y = Float32.(y .+ level)
        M = [M zeros(channels+1);zeros(2,channels+1) fill(0.5,2)]
    end
    p = size(X,2)
    spec = NARX([U(0,j) for j in 1:p];contemporaneous=1:p)
    e = only_equation(fit(spec,Experiment(y,permutedims(X),1.0),LeastSquares(;ridge)))
    e.rank < p-pair || return Float64[]
    # The records are Float32, so QR in Float64 gives the minimum to many digits.
    A, z, penalty = Float64.(X), Float64.(y), fill(ridge,p)
    B = [A*M;sqrt(ridge)*M]
    scale = [norm(c) for c in eachcol(B)]
    best = M*(((B ./ scale')\[z;zeros(p)]) ./ scale)
    [score(e,A,z,penalty,root(A,z,penalty,best))]
end
function each(f, seeds)
    out = Vector{Vector{Float64}}(undef,length(seeds))
    Threads.@threads :dynamic for i in eachindex(seeds); out[i] = f(seeds[i]); end
    reduce(vcat,out)
end
function report(name, r)
    @printf("%-85s %6d fits lost rank, above the reference by more than 2 %%: %d, largest ratio %.3f, of these without both warnings about the rank %d\n",
            name,length(r),count(>(1.02),r),maximum(r;init=1.0),unflagged[])
    unflagged[] = 0
    length(r),count(>(1.02),r),maximum(r;init=1.0)
end

# The same pair with a level of the response, channels at rest and copies in another unit.
const harder = ("free constant" => (;constant=true),
    "constant and level 300" => (;constant=true,level=300.0),
    "constant and level 10,000" => (;constant=true,level=1e4),
    "constant and one channel at rest" => (;constant=true,held=1),
    "constant, level 300 and three channels at rest" => (;constant=true,level=300.0,held=3),
    "one channel in two units" => (;copied=true),
    "constant, level 300, one channel at rest and one in two units" => (;constant=true,level=300.0,held=1,copied=true),
    "inlet at level 300" => (;level=300.0,inlet=true),
    "inlet at level 10,000" => (;level=1e4,inlet=true))

const differences = ("flow through a filter" => :flow,"rate of a slow temperature" => :rate)

BLAS.set_num_threads(1)
if "--fresh" in ARGS
    turn = parse(Int,get(ARGS,2,"1"))
    for sensors in 2:4, agree in (3e-7,6e-7,1e-6,1.5e-6,3e-6)
        report("$sensors pressure sensors that agree to $agree",each(s -> gauges(sensors,agree,s),(3001:4000) .+ 1000turn))
    end
    for channels in (turn == 1 ? (100,150,200,250) : (100,150,200,250,300)), pair in (false,true)
        report("$channels channels and their total"*(pair ? ", beside a pair" : ""),each(s -> totals(channels,s;pair),(961:1000) .+ 40turn))
    end
    if turn > 2
        report("random groups, 1 to 60 eps apart",each(random_groups,(1:5000) .+ 10_000turn))
        for (name,design) in ("one pressure twice among ten small channels" => crowd,"three lags of a slow pressure among small signals" => slow_lags), ridge in (1e-6,1e-4,1e-2)
            report("$name, ridge $ridge",each(s -> design(s,ridge),(1:1000) .+ 10_000turn))
        end
        report("difference of two pressures, errors on all records",each(s -> differential(false,s),(1:4000) .+ 10_000turn))
    end
    if turn > 4
        for (name,options) in harder, scaled in (false,true)
            report("one pressure twice, $name"*(scaled ? ", scaled" : ""),each(s -> crowd(s,exp10(-8+mod(s,9));scaled,options...),(1:2000) .+ 10_000turn))
        end
    end
    if turn > 10
        for (name,kind) in differences, scaled in (false,true)
            report("needed difference, $name"*(scaled ? ", scaled" : ""),each(s -> needed(kind,s;scaled),(1:6000) .+ 10_000turn))
        end
    end
    if turn > 3
        for sensors in 2:4, agree in (6e-7,1e-6,1.5e-6,3e-6)
            report("the same $sensors sensors to $agree, scaled",each(s -> gauges(sensors,agree,s;scaled=true),(3001:4000) .+ 1000turn))
        end
        for (name,design) in ("one pressure twice among ten small channels" => crowd,"three lags of a slow pressure among small signals" => slow_lags), ridge in (1e-6,1e-4,1e-2)
            report("$name, ridge $ridge, scaled",each(s -> design(s,ridge;scaled=true),(1:1000) .+ 10_000turn))
        end
    end
    exit()
end
all_fits = Any[]
for sensors in 2:4, agree in (3e-7,6e-7,1e-6,1.5e-6,3e-6)
    push!(all_fits,report("$sensors pressure sensors that agree to $agree",each(s -> gauges(sensors,agree,s),1:2000)))
end
push!(all_fits,report("random groups, 1 to 60 eps apart",each(random_groups,1:5000)))
@printf("%d fits of groups, %d above 2 %%, largest ratio %.3f\n",sum(first,all_fits),sum(x -> x[2],all_fits),maximum(last,all_fits))
for sensors in 2:4, agree in (6e-7,1e-6,1.5e-6,3e-6)
    report("the same $sensors sensors to $agree, scaled",each(s -> gauges(sensors,agree,s;scaled=true),1:2000))
end
for (name,design) in ("one pressure twice among ten small channels" => crowd,"three lags of a slow pressure among small signals" => slow_lags), scaled in (false,true)
    for ridge in (1e-6,1e-4,1e-2)
        report("$name, ridge $ridge"*(scaled ? ", scaled" : ""),each(s -> design(s,ridge;scaled),1:1000))
    end
    end
for (name,options) in harder, scaled in (false,true)
    report("one pressure twice, $name"*(scaled ? ", scaled" : ""),each(s -> crowd(s,exp10(-8+mod(s,9));scaled,options...),1:2000))
end
for (name,kind) in differences, scaled in (false,true)
    report("needed difference, $name"*(scaled ? ", scaled" : ""),each(s -> needed(kind,s;scaled),1:6000))
end
for channels in (100,250), pair in (false,true)
    report("$channels channels and their total"*(pair ? ", beside a pair" : ""),each(s -> totals(channels,s;pair),1:40))
end
report("difference of two pressures, errors on all records",each(s -> differential(false,s),1:4000))
report("difference of two pressures, one exact record each",each(s -> differential(true,s),1:4000))
