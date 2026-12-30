# Does any route call a rank clear although the exact signals behind the record have a lower one? Synthetic data only.
# julia --project=. perf/exact_signals.jl COUNT SEED [ROUTE]
#
# Each design has exact signals, seen by sensors in several units. All exact signals round to the numbers in the record,
# and with them some terms depend on each other. So the design of the exact signals has a lower rank than it has terms.
# Whatever the package computes, `rank_range` has to hold that rank or a lower one, and a fit of full rank has to warn
# `:rank_ambiguous`. That needs no reference and no tolerance, so it holds for every scaling of the columns, any number of rows
# and all routes. It cannot see a rank that is too low, or a warning without need, see perf/rank_check.jl for these.
# `warned` counts the full ranks with the warning, the cases that test a route.
#
# Drawn at random for each design:
#   records    one to three of 12 to 400 rows, one design in 12 with 20,000 rows. Each in Float16, Float32 or Float64, also
#              unlike records together, and unlike sensors in one record
#   signal     noise, slow, quiet on a level of up to 1,000 times its movement, moving by a few steps of the recording,
#              near the smallest normal number, zeros with a few small pulses, zero in one half, positive over many decades,
#              a decay down to the smallest numbers, tiny above zero and ordinary below, or ordinary at first and tiny since.
#              or a light that is dark at first, or in some records, with less than its record can show, and faint in the rest.
#              Some have a single large value that is in no row: the last sample, or one in a long warm-up. Some records
#              were cut from longer ones, are one part of `split_gaps`, or were scaled and back
#   structure  two sensors of one signal, three sensors of one signal (two ranks less), a balance of three signals, one
#              sensor of a ramp or a sine at several lags, or two sensors that are outputs
#   terms      for two sensors: the plain signal, powers up to the fifth, products with another signal, also a large one or a
#              valve that is open only while the signal is small, or a function: sqrt, abs, rectified, a sign, a cube, log, one over
#              the signal, sine in rad and deg, less a level, a ratio of two signals, a function of a function, a function times
#              a signal, or a switch of two signals that move together. For records up to Float32 also forms that lose digits
#              in their own arithmetic, such as 1-cos(x), since functions run in Float64, in one function or in two. For
#              the light one or two switches, on above zero, beside a constant. Up to two other terms
#   scaling    none, the statistics of the records, those of livelier records, or a scale without a center
# Routes: `fit` with each method, a ridge, blocks and record weights, the report, selections that keep both terms, online fits
# by record, by sample, with forgetting of 0.999 and 0.99 and as subset, a horizon of 1 and 3, `fitdirect` with its own scaling, `fitiv`, and `ELS` also with
# the terms times the innovation. Zeros in a function count as exact if the signal shows only zeros and ordinary numbers. The promise in
# docs/src/equations.md leaves that out, so designs in which such a zero stands for another number are counted apart, with `fit` alone. The exit code is 1 after a miss. A refusal is counted. With ROUTE only the misses of routes whose name holds that
# text are shown. Run several processes for more speed.
using LinearAlgebra, NonlinearIdentification, Printf, Random
setprecision(BigFloat,256)

const TYPES = (Float16,Float32,Float64)
tally = Dict{String,Vector{Int}}()   # cases, refused, full rank with the warning, ranges without the lower rank
shown = String[]
const missed = Set{Int}()            # the seeds of designs with a miss
const outside = [0,0]                # designs outside the scope, and those of them that `fit` misses
const drawn = Dict{String,Vector{Int}}() # designs of each kind, and those in which `fit` had to warn
one_(m) = first((m isa DirectModel ? m.model : m).equations)
function check(route, f, p, lost, seed, note; terms=nothing)
    c = get!(tally,route,[0,0,0,0])
    q = try f() catch err; err isa EstimationError ? err : rethrow() end
    if q isa EstimationError
        c[1] += 1; c[2] += 1
        return
    end
    # A selection counts if it kept the terms that depend on each other.
    isnothing(terms) || issubset(terms,q.selected) || return
    k = isnothing(terms) ? p : length(q.selected)
    c[1] += 1
    if first(q.rank_range) <= k-lost && (q.rank < k || :rank_ambiguous in q.warnings)
        c[3] += q.rank == k
        # An online state with a short memory is what the faded signals are for.
        route == note.main && q.rank == k && foreach(n -> drawn[n][2] += 1,note.kinds)
        return
    end
    c[4] += 1
    push!(missed,seed)
    length(shown) < 40 && push!(shown,"seed $seed, $route: rank $(q.rank) of $k, range $(q.rank_range), $(q.warnings), $(note.text)")
end

# The number of type T next to an exact one, by one rounding.
function record_(T, v::BigFloat)
    x = T(v)
    for c in (prevfloat(x),nextfloat(x))
        isfinite(c) && abs(BigFloat(c)-v) < abs(BigFloat(x)-v) && (x = c)
    end
    # The premise of everything here. A number beyond the largest one of its type would break it.
    isfinite(x) && 2abs(BigFloat(x)-v) <= BigFloat(eps(x)) || throw(RoundsElsewhere())
    x
end
struct RoundsElsewhere <: Exception end
problem(seed) = try draw(seed) catch err; err isa RoundsElsewhere || rethrow(); nothing end
# Does a zero stand for another number, in a signal that shows none below the smallest normal one? `S` is exact.
function hides(S,xs,ranges)
    shows(T) = any(x -> any(v -> !iszero(v) && (issubnormal(v) || abs(v) < floatmin(T)),x),xs)
    any(((x,r),) -> any(k -> iszero(x[k]) && !iszero(S[r[k]]) && !shows(typeof(x[k])),eachindex(x)),zip(xs,ranges))
end
function draw(seed)
    rng = Xoshiro(seed)
    R = rand(rng,(1,1,2,3))
    lengths = rand(rng,1:12) == 1 ? [20_000] : [rand(rng,12:rand(rng,(40,150,400))) for _ in 1:R]
    R = length(lengths); n = sum(lengths)
    ranges = [a+1:b for (a,b) in zip([0;cumsum(lengths)[1:end-1]],cumsum(lengths))]
    # The types of the two sensors in each record.
    T = rand(rng,TYPES)
    types = [(k = rand(rng,1:4); k == 1 ? (rand(rng,TYPES),rand(rng,TYPES)) : k == 2 ? (S = rand(rng,TYPES); (S,S)) : (T,T)) for _ in 1:R]
    kind = rand(rng,(:noise,:slow,:level,:steps,:steps,:tiny,:tiny,:pulses,:half,:decades,:decay,:above,:faded,:dark))
    # A light in unlike records is dark in the coarse ones, and the others show how faint it is.
    unlike = kind === :dark && R > 1 && rand(rng,Bool)
    if unlike
        S = rand(rng,((Float16,Float32),(Float16,Float64),(Float32,Float64)))
        types = [(t = S[1+isodd(i+shift)]; (t,t)) for (shift,i) in zip(fill(rand(rng,0:1),R),1:R)]
    end
    coarse = argmax(eps,(t for v in types for t in v))
    structure = kind in (:noise,:slow,:level,:steps,:tiny,:half) ? rand(rng,(:pair,:pair,:pair,:three,:balance,:lags,:outputs)) : :pair
    structure === :lags && !(kind in (:level,:steps)) && (kind = rand(rng,(:level,:steps)))
    kind === :faded && length(lengths) == 1 && (lengths = [4_000]; n = 4_000; ranges = [1:n]; types = types[1:1])
    a = randn(rng,n)
    level, size_ = 0.0, exp10(rand(rng,-3:3)/2)
    small = Float64(floatmin(coarse))
    # The smallest numbers of the type, as a part of the smallest normal one.
    reach = coarse === Float16 ? 10 : coarse === Float32 ? 23 : 52
    if kind === :slow
        a = cumsum(a)./sqrt(n)
    elseif kind === :level
        level = rand(rng,(10.0,300.0,1000.0))
    elseif kind === :steps       # moves by 1 to 30 steps of the recording
        level = 1.0+rand(rng); a .*= Float64(eps(coarse))*exp2(5rand(rng))
    elseif kind === :tiny
        size_ = small*exp2(4-0.95reach*rand(rng))
    elseif kind === :pulses
        a .*= rand(rng,n) .< min(0.2,rand(rng,(4,20))/n)
        a[rand(rng,1:n-1)] = 1.0
        rand(rng,Bool) && (size_ = small*exp2(6rand(rng)-2))
    elseif kind === :half
        a[rand(rng,Bool) ? (1:n÷2) : (n÷2+1:n)] .= 0
    elseif kind === :decades     # positive, from its size down to a few smallest steps
        size_ = 1.0; a = exp2.((log2(small)-reach+2).*rand(rng,n))
    elseif kind === :decay
        size_ = 1.0; a = exp2.((log2(small)-reach+3).*(1:n)./n)
    elseif kind === :above       # a rectifier or a valve leaves only the tiny part
        size_ = 1.0; a = [v > 0 ? small*exp2(1-0.9reach*rand(rng))*v : v for v in a]
    elseif kind === :faded
        size_ = 1.0; a[min(n-1,101):end] .*= small*exp2(2-0.9reach*rand(rng))
    end
    # One large value that no row has: the last sample of a record, or the first one of a long warm-up.
    apart = structure === :pair && kind !== :dark ? rand(rng,(:none,:none,:none,:last,:warmup)) : :none
    apart === :warmup && minimum(lengths) < 40 && (apart = :none)
    apart === :last && (a[last.(ranges)] .= clamp(1/size_,1.0,1e300))
    apart === :warmup && (a[first.(ranges)] .= clamp(1/size_,1.0,1e300))
    form = kind === :dark ? :light : structure !== :pair ? :plain : kind === :above ? rand(rng,(:function,:valve)) : kind in (:decades,:decay) ? :function :
        rand(rng,(:plain,:plain,:plain,:power,:product,:product,:large,:valve,:both,:function,:function,:function))
    scaling = form in (:plain,:product) ? rand(rng,(:none,:own,:lively,:size)) : :none
    # Lags of one raw signal lose their rank whatever the rounding does. On a level that is gone they can keep it.
    structure === :lags && (scaling = rand(rng,(:own,:own,:lively,:none)))
    exact = BigFloat.(size_).*(BigFloat(level).+BigFloat.(a))
    name, f, g, factor = "", identity, identity, big(rand(rng,(0.01,100.0,3.7,1.8)))
    wrap = identity    # makes a term of the function
    if form === :function
        # Each of these gives columns in proportion, or with a constant between them for `log`.
        same = (("sqrt",x -> sqrt(abs(x))),("abs",abs),("rectified",x -> max(x,zero(x))),("sign",x -> x > 0),("cube",x -> x*x*x),("log",x -> log(abs(x))),("inverse",x -> 1/x))
        name, f = kind === :above ? rand(rng,(same[3],same[4],("root of the positive part",x -> sqrt(max(x,zero(x)))))) :
            kind in (:decades,:decay) ? rand(rng,(same[1:2]...,same[4:4]...,same[4:4]...,same[6:7]...)) : rand(rng,same)
        g = f
        if kind in (:noise,:slow,:level) && rand(rng,1:4) == 1
            name, f, g, factor = rand(rng,(("sine",sin,sind,big(180)/big(pi)),("gap",x -> x-101325,x -> x-1013.25,big(1)/100)))
            exact = name == "gap" ? 101325 .+BigFloat.(100 .*randn(rng,n)) : BigFloat(2pi*rand(rng,(0,1,20,300))).+cumsum(BigFloat.(0.3 .+0.1randn(rng,n)))
            apart = :none
        end
        name in ("log","inverse") && !(kind in (:decades,:decay)) && (exact = abs.(exact).+BigFloat(size_)/10)
        name == "gap" && coarse === Float16 && return nothing
        wrap = name in ("sine","gap","log","sign") ? identity : rand(rng,(identity,identity,:nested,:times,:ratio))
        # Two forms of one function, or of one that is a multiple. The first loses digits of a small signal in its own arithmetic.
        if coarse !== Float64 && kind in (:noise,:slow,:half) && rand(rng,1:3) > 1
            name, f, g, factor = rand(rng,(("one less cosine",x -> 1-cos(x),x -> sind(x/2)^2,big(180)/big(pi)),("log of one more",x -> log(1+x),x -> log1p(x/8),big(8)),
                ("root of one more",x -> sqrt(1+x)-1,x -> x/8/(sqrt(1+x/8)+1),big(8))))
            exact = BigFloat.(0.03 .*(1 .+rand(rng,n))); apart = :none; wrap = rand(rng,(identity,:apart))
            # In records that are Float32 throughout the value between two functions could be rounded as well.
            wrap === :apart && (types = [(Float32,Float32) for _ in types])
        end
    end
    # A multiple of a power leaves the number range of Float16 soon.
    top = Float64(maximum(abs,exact))*max(1.0,Float64(factor))
    m = form === :power ? rand(rng,2:5) : 1
    top^m < 1e4 || form === :function && name in ("gap","sine") && coarse !== Float16 && top < 1e6 || return nothing
    S1, S2 = exact, factor.*exact
    c = rand(rng,Bool) ? randn(rng,n) : Float64.(rand(rng,0:3,n))
    if form === :valve           # open only while the signal is small
        c = Float64.(abs.(Float64.(exact)) .< (kind in (:above,:faded) ? 4small : 0.5size_))
    end
    wrap === :ratio && (c = 1 .+rand(rng,n))
    # Two valves that move together in steps of 0.1 from 0.3 up. The exact numbers are above the Float64 number 0.3.
    if form === :both
        exact = big.(rand(rng,3:9,n))./10; S1 = exact; S2 = exact
    end
    # Less than half the smallest step of the coarsest record, and later down to a few such steps.
    if form === :light
        step_, m1 = big(small)*big(2.0)^-reach, unlike ? n : n÷2
        exact = [k > m1 ? exp2(log2(4step_)*(k-m1)/(n-m1)) : rand(rng,1:3) == 1 ? big(1.0) : step_*big(2.0)^(-9-10rand(rng)) for k in 1:n]
        S1, S2 = exact, factor.*exact
    end
    # Of the other structures: a third sensor, or the sum of two signals.
    third = BigFloat[]
    if structure === :three
        third = big(rand(rng,(0.1,7.5))).*exact
    elseif structure === :balance
        S2 = BigFloat(size_).*(BigFloat(level).+BigFloat.(kind === :steps ? Float64(eps(coarse)).*3 .*randn(rng,n) : randn(rng,n)))
        third = S1.+S2
    elseif structure === :lags
        # On its level or by a few steps of the recording. With the constant three lags of either depend on each other.
        w_, high = 2pi/rand(rng,(20,300)), kind === :steps ? Float64(eps(coarse))*exp2(3+5rand(rng)) : 1.0
        exact = BigFloat(size_).*(BigFloat(level).+(rand(rng,Bool) ? BigFloat(high).*(1:n)./rand(rng,(7,100)) : BigFloat(high).*sin.(BigFloat(w_).*(1:n))))
        S1 = exact; S2 = BigFloat.(randn(rng,n))
    end
    other, y = randn(rng,n), randn(rng,n)
    # Gains of a response of ordinary size would leave the number range.
    kind === :tiny && coarse === Float64 && (y .*= 1e-60)
    big_ = form === :large ? exp2(coarse === Float16 ? 8 : 80)*rand(rng,(1.0,3.0)) : 1.0
    records = map(1:R) do i
        r = ranges[i]
        t1,t2 = types[i]
        s1, s2 = record_.(t1,S1[r]), record_.(t2,S2[r])
        s3 = isempty(third) ? nothing : record_.(rand(rng,(t1,t2)),third[r])
        t3 = wrap === :apart ? Float32 : rand(rng,(t1,Float64)) === Float16 ? Float32 : rand(rng,(t1 === Float16 ? Float32 : t1,Float64))
        s4 = isnothing(s3) ? t3.(big_.*c[r]) : s3
        ty = wrap === :apart ? Float32 : rand(rng,(t3,t3,Float64))
        table(columns...) = allequal(eltype.(columns)) ? permutedims(hcat(columns...)) : permutedims(hcat((Vector{AbstractFloat}(v) for v in columns)...))
        structure === :outputs ? (;y=table(ty.(y[r]),s1,s2),u=table(t3.(big_.*c[r]),t3.(other[r]))) :
            (;y=ty.(y[r]),u=table(s1,s2,s4,t3.(other[r])))
    end
    data = [Experiment(d.y,d.u,1.0;id="r$i") for (i,d) in enumerate(records)]
    beyond = form in (:function,:light) && any(((c,S),) -> hides(S,[d.u[c,:] for d in records],ranges),((1,S1),(2,S2)))
    # The same samples, cut from a longer record or scaled and back.
    way = form === :both ? :none : rand(rng,form === :light ? (:none,:none,:cut,:part) : (:none,:none,:none,:none,:cut,:back,:part))
    if way === :cut && minimum(length,data) > 40
        data = [Experiment(d,rand(rng,Bool) ? (1:length(d)-rand(rng,1:15)) : (rand(rng,2:15):length(d))) for d in data]
    elseif way === :part && minimum(length,data) > 40
        # The parts before or after a new run in each recording.
        which = rand(rng,1:2)
        data = [split_gaps(d.y,d.u,1.0;id="r$i",runs=1 .+((1:length(d.y isa AbstractVector ? d.y : axes(d.y,2))) .> 0.6size(d.u,2))).records[which] for (i,d) in enumerate(records)]
    elseif way === :back
        s = redirect_stderr(() -> fit_scaling(data),devnull)
        # A scale of one marks a constant and sets small changes to zero, which is no rounding.
        any(isone,s.uscale) || any(isone,s.yscale) || (data = [unstandardize(s,standardize(s,d)) for d in data])
    end
    n = sum(length,data)
    # The two sensors, another signal and one more.
    A, B, C, D = structure === :outputs ? (Y(1,2),Y(1,3),U(1,1),U(1,2)) : (U(1,1),U(1,2),U(1,3),U(1,4))
    D2 = structure === :outputs ? U(2,2) : U(2,4)
    term(h,z,k) = begin
        b = basis(Symbol(name,k),h,z)
        wrap === :nested ? basis(Symbol(name,k,"_abs"),abs,b) : wrap === :times ? b*C : wrap === :ratio ? basis(Symbol(name,k,"_ratio"),(v,c) -> h(v)/c,z,C) :
            wrap === :apart && k == 1 ? basis(:outer,PARTS[name][2],basis(:inner,PARTS[name][1],z)) : b
    end
    pair = form === :light ? [rand(rng,Bool) ? basis(:on,v -> v > 0,A) : basis(:on_both,(v,z) -> v > 0 && z > 0,A,B),constant()] : form === :both ? [basis(:both,(v,z) -> v > 0.3 && z > 0.3,A,B),constant()] : form === :power ? [A^m,B^m] : form in (:product,:large,:valve) ? [A*C,B*C] : form === :function ? [term(f,A,1),term(g,B,2)] :
        structure in (:three,:balance) ? [A,B,C] : structure === :lags ? [U(1,1),U(2,1),U(3,1)] : [A,B]
    lost = structure === :three ? 2 : 1
    # The scaled sensors differ by a constant as well, and their products by the other factor. So does a logarithm.
    needed = scaling in (:own,:lively) ? (form === :product ? [C] : [constant()]) : name == "log" || structure === :lags ? (wrap === :times ? [C] : [constant()]) : Term[]
    extra = setdiff([constant(),C,D,D2],needed,pair)
    chosen = extra[randperm(rng,length(extra))[1:rand(rng,0:min(2,length(extra)))]]
    others = [needed;form in (:large,:valve) ? filter(t -> t != C,chosen) : chosen]
    w = apart === :warmup ? 20 : structure === :lags ? 3 : D2 in others ? 2 : 1
    all(d -> length(d) > w+1,data) && n-w*R > length(others)+6 || return nothing
    # No column without a value in it.
    side(d) = structure === :outputs ? view(d.y,2:3,:) : view(d.u,1:(structure === :lags ? 1 : isempty(third) ? 2 : 3),:)
    any(j -> all(d -> all(iszero,view(side(d),j,w:length(d)-(structure === :lags ? 3 : 1))),data),axes(side(first(data)),1)) && return nothing
    raw = data
    if scaling !== :none
        s = if scaling === :own
            fit_scaling(data)
        else
            # Statistics of the exact signals, for each channel of a record.
            signals = structure === :lags ? [nothing,S1,nothing,nothing,nothing] : structure === :outputs ? [nothing,S1,S2,nothing,nothing] : [nothing,S1,S2,isempty(third) ? nothing : third,nothing]
            times = scaling === :lively ? 9.0 : 1.7
            center = [isnothing(v) || scaling === :size ? 0.0 : Float64(sum(v)/n) for v in signals]
            scale = [isnothing(v) ? 1.0 : max(times*Float64(size_)*Float64(maximum(abs,v)/maximum(abs,exact)),floatmin(Float64)) for v in signals]
            isnothing(signals[4]) && scaling === :lively && (center[4] = 0.1)
            ny = size(data[1].y,1)
            ChannelScaling(1.0,data[1].ynames,data[1].unames,data[1].yunits,data[1].uunits,center[1:ny],center[ny+1:end],scale[1:ny],scale[ny+1:end])
        end
        any(isone,structure === :outputs ? s.yscale[2:3] : s.uscale[1:(isempty(third) ? 2 : 3)]) && return nothing
        data = standardize.(Ref(s),data)
    end
    kinds = ["record $(way === :none ? "as it came" : way === :cut ? "cut" : way === :part ? "one part" : "scaled and back")","signal $kind","structure $structure","form $form","$(apart === :none ? "no value" : "large value") apart, $apart"]
    form === :function && append!(kinds,["function $name","wrapped $(wrap === identity ? :not : wrap)"])
    (;rng,data,raw,pair,needed,others,lost,D,scaling,form,way,beyond,name,kinds,structure,types,lengths,w)
end

# The forms that lose digits, as a function of a function.
const PARTS = Dict("one less cosine" => (cos,v -> 1-v),"log of one more" => (v -> 1+v,log),"root of one more" => (v -> sqrt(1+v),v -> v-1))

function run_design(seed)
    q = problem(seed)
    isnothing(q) && return false
    (;rng,data,raw,pair,others,lost,scaling,w) = q
    terms = [pair;others]
    order = randperm(rng,length(terms))
    terms = terms[order]
    joint = findall(<=(length(pair)+length(q.needed)),order)
    p = length(terms)
    spec = NARX(terms;warmup=w)
    if q.beyond
        m = try one_(fit(spec,data)) catch err; err isa EstimationError || rethrow(); nothing end
        println("seed $seed is outside the scope: $(join(q.kinds,", ")), $(q.types)")
        outside .+= (1,!isnothing(m) && !(first(m.rank_range) <= p-lost && (m.rank < p || :rank_ambiguous in m.warnings)))
        return false
    end
    note = (;main="signal faded" in q.kinds ? "online, forgetting 0.99" : "fit",q.kinds,text="$(join(q.kinds,", ")), $scaling, $(q.types), $(q.lengths), $(string.(terms))")
    foreach(n -> get!(drawn,n,[0,0])[1] += 1,q.kinds)
    go(route,f;kw...) = check(route,f,p,lost,seed,note;kw...)
    n = sum(length,data)
    blocks = rand(rng,1:max(1,n÷2))
    blocks = n > 5000 ? max(blocks,500) : blocks
    for weighting in (:rows,:records), blockrows in (0,blocks)
        tag = (weighting === :records ? ", record weights" : "")*(blockrows > 0 ? ", blocks" : "")
        go("fit"*tag,() -> one_(fit(spec,data;weighting,blockrows)))
        go("report"*tag,() -> design_report(spec,data;weighting,blockrows))
        # The outputs of the other sensors are no instruments, and it takes one output.
        q.structure === :outputs || go("fitiv"*tag,() -> (r = fitiv(spec,data;instruments=terms,weighting,blockrows); (;rank=p,r.rank_range,r.warnings)))
        go("FROLS"*tag,() -> one_(fit(spec,data,FROLS(max_terms=p,min_err=0.0);weighting,blockrows));terms=joint)
    end
    go("SVD",() -> one_(fit(spec,data,LeastSquares(method=:svd))))
    go("QR",() -> one_(fit(spec,data,LeastSquares(method=:qr))))
    go("ridge",() -> one_(fit(spec,data,LeastSquares(ridge=exp10(-8rand(rng))))))
    scaling === :own && go("report, own scaling",() -> design_report(spec,raw;preprocess=:standardize))
    # A direct fit computes its scaling on the rows that it uses.
    scaling === :own && go("fitdirect, own scaling",() -> one_(fitdirect(spec,raw;horizon=1,preprocess=:standardize)))
    go("fitdirect",() -> one_(fitdirect(spec,data;horizon=1)))
    minimum(length,data) > w+4 && go("fitdirect, horizon 3",() -> one_(fitdirect(spec,data;horizon=3)))
    online(;kw...) = (o = OnlineQR(spec,first(data);kw...); foreach(d -> push!(o,d),data); o)
    go("online",() -> one_(fit(online())))
    go("online, forgetting",() -> one_(fit(online(forgetting=0.999))))
    go("online, forgetting 0.99",() -> one_(fit(online(forgetting=0.99))))
    go("online, horizon",() -> one_(fit(online(horizon=1))))
    minimum(length,data) > w+4 && go("online, horizon 3",() -> one_(fit(online(horizon=3))))
    go("online, subset",() -> (o = OnlineQR(NARX([terms;q.D*q.D];warmup=w),first(data)); foreach(d -> push!(o,d),data); one_(fit(o,NARX(terms;warmup=w)))))
    # Bare numbers do not say that a record was scaled and back, or what other parts of the recording showed.
    if scaling === :none && q.way in (:none,:cut) && !(q.way === :cut && q.form === :light)
        samples(more) = begin
            o = OnlineQR(spec,first(raw))
            for d in q.raw
                y, u = d.y, d.u
                reset_history!(o)
                for j in 1:length(d)
                    push!(o,typed(d.origin.y,y,j),typed(d.origin.u,u,j))
                end
            end
            # A sample that no row has yet, larger than all others, changes nothing.
            d = last(q.raw)
            more && push!(o,typed(d.origin.y,ones(size(d.y,1),1),1),typed(d.origin.u,ones(size(d.u,1),1),1))
            one_(fit(o))
        end
        go("online, samples",() -> samples(false))
        go("online, one more sample",() -> samples(true))
    end
    if n <= 1500 && size(first(data).y,1) == 1 && rand(rng,1:3) == 1
        go("ELS",() -> begin r = fit(NARX([terms;E(1)];warmup=w),data,ELS()); v = one_(r.model)
            r.reason in (:converged,:maxiter,:rank_deficient) || throw(EstimationError(:diverged,"")); (;rank=v.rank-1,rank_range=v.rank_range.-1,v.warnings) end)
        # Only one of the dependent terms alone, all of them times the innovation, and what they need between them.
        single = [first(pair);others]
        products = [[t*E(1) for t in pair if t != constant()];[t*E(1) for t in q.needed if t != constant()]]
        go("ELS, times innovation",() -> begin r = fit(NARX([single;E(1);products];warmup=w),data,ELS()); v = one_(r.model); m = length(v.terms)-p
            r.reason in (:converged,:maxiter,:rank_deficient) || throw(EstimationError(:diverged,"")); (;rank=v.rank-m,rank_range=v.rank_range.-m,v.warnings) end)
    end
    true
end
# A sample in the types in which its record came.
typed(spacing,x,j) = AbstractFloat[(s = spacing[i]; s == eps(Float16) ? Float16(x[i,j]) : s == eps(Float32) ? Float32(x[i,j]) : x[i,j]) for i in axes(x,1)]

function main(count_, seed0, only_="")
    done = 0
    for s in seed0+1:seed0+count_
        done += run_design(s)
    end
    println("exact signals, seeds $(seed0+1) to $(seed0+count_), $done designs, $(count_-done) left out, $(length(missed)) with a miss")
    println("outside the scope, among those left out: $(outside[1]) designs, $(outside[2]) missed by `fit`")
    @printf("%-34s%9s%9s%9s%9s\n","","cases","refused","warned","missed")
    for (route,c) in sort!(collect(tally);by=first)
        @printf("%-34s%9d%9d%9d%9d\n",route,c...)
    end
    for (kind,c) in sort!(collect(drawn);by=first)
        println("kind $kind: $(c[1]) designs, $(c[2]) in which `fit` had to warn$(kind == "signal faded" ? ", or a state with forgetting of 0.99" : "")")
    end
    foreach(v -> occursin(only_,v) && println(v),shown)
    exit(any(c -> c[4] > 0,values(tally)) ? 1 : 0)
end
length(ARGS) in (2,3) || error("usage: exact_signals.jl COUNT SEED [ROUTE]")
main(parse(Int,ARGS[1]),parse(Int,ARGS[2]),ARGS[3:end]...)
