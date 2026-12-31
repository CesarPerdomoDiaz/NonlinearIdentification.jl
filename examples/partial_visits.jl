# See docs/partial_visits.md. Running without arguments uses development data only.
module PartialVisits
using NonlinearIdentification, LinearAlgebra, SHA

const PANELS = 1024
const METHODS = (:joint,:separate,:bonferroni)
const POLICIES = (:strict,:padded)
const MASKS = (:clean,:independent,:informative)
const MARGIN = 0.001

# The example fixes two visits per rig. Rig numbers partition development,
# calibration and a single fresh rig, in that order. Never infer N from survivors.
struct Plan
    development::Int
    calibration::Int
    samples::Int
    level::Rational{Int}
    rank::Int
    adjusted::Int
    function Plan(nd,nc,n,q)
        all(x -> x isa Integer && !(x isa Bool) && 0 < x <= typemax(Int), (nd,nc,n)) &&
            nd >= 2 && n >= 5 && q isa Rational && 0 < q < 1 ||
            throw(ArgumentError("choose valid rig counts, length and rational level"))
        m = Base.Checked.checked_add(Int(nc),1)
        Base.Checked.checked_add(Int(nd),m)
        k = ceil(Int,m*q)
        b = ceil(Int,m*((1+q)/2))
        b <= nc || throw(ArgumentError("too few rigs for the adjusted rank"))
        new(nd,nc,n,q,k,b)
    end
end
fresh(p) = p.development + p.calibration + 1
visit_id(i,v) = "rig-$i-$v"
row(i,v,y,u) = (;unit=i,visit=v,record=Experiment(y,u,1.;id=visit_id(i,v)))

"""Check independent unit and visit labels against a fixed synthetic schedule."""
function inventory(p::Plan,rows)
    ds = Matrix{Union{Nothing,Experiment{Float64}}}(nothing,fresh(p),2)
    status = fill(:absent,size(ds))
    for r in rows
        i,v,d = r.unit,r.visit,r.record
        i isa Integer && !(i isa Bool) && 1 <= i <= fresh(p) &&
            v isa Integer && !(v isa Bool) && 1 <= v <= 2 &&
            d isa Experiment{Float64} && d.id == visit_id(i,v) ||
            throw(ArgumentError("visit does not match the planned rig and acquisition ID"))
        isnothing(ds[i,v]) || throw(ArgumentError("duplicate visit $(d.id)"))
        d.Ts == 1. && d.ynames == ["y1"] && d.unames == ["u1"] &&
            d.yunits == [""] && d.uunits == [""] && d.availability == [:measured] &&
            1 <= length(d) <= p.samples && d.timestamps == (0:length(d)-1) &&
            size(d.u) == size(d.y) == (1,length(d)) && all(isfinite,d.u) && all(isfinite,d.y) ||
            throw(ArgumentError("invalid length, grid, signals or layout for $(d.id)"))
        ds[i,v] = d
        status[i,v] = length(d) == p.samples ? :complete : :short
    end
    complete = [status[i,1] == status[i,2] == :complete for i in 1:fresh(p)]
    all(complete[1:p.development]) || throw(ArgumentError("incomplete development roster"))
    (;ds,status,complete)
end

function truncate_visits(p,rows,flags,cut)
    flags isa AbstractVector{Bool} && length(flags)==p.calibration+1 ||
        throw(DimensionMismatch("one mask per calibration and fresh rig"))
    cut isa Integer && !(cut isa Bool) && 1 <= cut < p.samples ||
        throw(ArgumentError("expected a proper prefix length"))
    all(inventory(p,rows).complete) || throw(ArgumentError("mask a complete roster only"))
    map(rows) do r
        i,v,d = r.unit,r.visit,r.record
        if i > p.development && v == 2 && flags[i-p.development]
            return row(i,v,d.y[1,1:cut],d.u[1,1:cut])
        end
        r
    end
end

# Deterministic addressing makes a skipped visit incapable of shifting any
# later draw. The first 16 digest bytes encode two big-endian UInt64s.
function uniforms(address)
    digest = sha256(address)
    function word(start)
        x = UInt64(0)
        for k in start:start+7
            x = (x << 8) | UInt64(digest[k])
        end
        Float64(x >> 11) * 0x1.0p-53
    end
    word(1),word(9)
end

# Separating the source from the recursion permits hand-checked driver fixtures.
function generate(p::Plan,source)
    gains = [0.4+0.4*first(source(i,0,0)) for i in 1:fresh(p)]
    rows = [begin
        y,u = zeros(p.samples),zeros(p.samples)
        e = 0.
        for t in 1:p.samples-1
            a,b = source(i,v,t)
            u[t] = 2a-1
            e = 0.7*e + 0.12*(b-0.5)
            y[t+1] = 0.5*y[t] + gains[i]*u[t] + 0.035*u[t]^2 + e
        end
        row(i,v,y,u)
    end for i in 1:fresh(p) for v in 1:2]
    rigs = p.development+1:fresh(p)
    independent = [first(source(i,0,1)) < 0.05 for i in rigs]
    informative = [abs(gains[i]-0.6) > 0.19 for i in rigs]
    (;rows,independent,informative)
end

function checkclose(actual,reference)
    isfinite(actual) && isfinite(reference) &&
        abs(actual-reference) <= 1e-10*(1+abs(reference)) ||
        error("numerical mismatch: $actual versus $reference")
end

# Independent reference. Construct raw rows by target index without using
# package terms, transforms, selection, design matrices or prediction routines.
function raw_fit(records,h,cols)
    n = sum(d -> length(d)-h,records)
    X = Matrix{Float64}(undef,n,cols)
    y = Vector{Float64}(undef,n)
    k = 0
    for d in records, target in h+1:length(d)
        k += 1
        t = target-h
        X[k,1],X[k,2],X[k,3] = 1.,d.y[1,t],d.u[1,t]
        cols == 4 && (X[k,4] = d.u[1,t]^2)
        y[k] = d.y[1,target]
    end
    F = svd(X;full=false)
    last(F.S) > max(n,cols)*eps()*first(F.S) || error("rank-deficient raw design")
    F.V*((F.U'*y)./F.S)
end

function raw_value(beta,d,t)
    x = d.u[1,t]
    beta[1]+beta[2]*d.y[1,t]+beta[3]*x+(length(beta)==4 ? beta[4]*x^2 : 0.)
end

function check_scaling(s,train)
    for (field,center,scale) in ((:y,s.ycenter,s.yscale),(:u,s.ucenter,s.uscale))
        z = [x for d in train for x in getfield(d,field)]
        avg = sum(z)/length(z)
        checkclose(only(center),avg)
        checkclose(only(scale),sqrt(sum(x -> (x-avg)^2,z)/length(z)))
    end
end

function verify_selection(r,dev,h)
    r.horizon == h && r.warmup == 1 && r.split === :grouped &&
        !isnothing(r.model) || error("development fit failed at horizon $h")
    rigs = length(dev) ÷ 2
    losses = map((:affine,:quadratic),(3,4)) do name,cols
        folds = r.history[name].folds
        length(folds)==rigs || error("wrong number of held-out rigs")
        cv = 0.
        for (i,f) in enumerate(folds)
            val = dev[2i-1:2i]
            train = [d for d in dev if d.id != val[1].id && d.id != val[2].id]
            f.converged && f.train_ids == [d.id for d in train] &&
                f.validation_ids == [d.id for d in val] || error("fold membership or fit failed")
            check_scaling(f.scaling,train)
            beta = raw_fit(train,h,cols)
            loss = 0.
            for (j,d) in enumerate(val)
                n = length(d)-h
                a = f.scores[j]
                a.id == d.id && a.status === :ok && a.nfinite == a.n == n ||
                    error("incomplete validation fold")
                rmse = sqrt(sum(t -> (raw_value(beta,d,t)-d.y[1,t+h])^2,1:n)/n)
                checkclose(a.loss,rmse)
                loss += rmse/2
            end
            checkclose(f.loss,loss)
            cv += loss/rigs
        end
        checkclose(r.summary[cols-2].loss,cv)
        cv
    end
    winner = losses[1]-losses[2] <= MARGIN ? :affine : :quadratic
    r.chosen === winner && r.tolerance == MARGIN || error("selection mismatch")
    cols = winner === :affine ? 3 : 4
    only(r.model.model.equations).rank == cols || error("rank-deficient refit")
    check_scaling(r.model.scaling,dev)
    (;model=r.model,beta=raw_fit(dev,h,cols),winner)
end

# Exercise the grouped package API on a complete roster. No calibration
# observations or score arrays are passed to the masked-arm forecasters.
function freeze(p,a)
    specs = (affine=NARX([constant(),Y(1),U(1)]),
             quadratic=NARX([constant(),Y(1),U(1),U(1)^2]))
    rigs = 1:p.development
    held = p.development+1:fresh(p)-1
    dev = [a.ds[i,v] for i in rigs for v in 1:2]
    groups = repeat(rigs;inner=2)
    fits = map((1,2)) do h
        opts = (;horizon=h,margin=MARGIN,preprocess=:standardize,weighting=:rows)
        band = if all(a.complete[held])
            cal = [a.ds[i,v] for i in held for v in 1:2]
            calibrate_runs(specs,dev,cal;opts...,training_units=groups,
                           calibration_units=repeat(held;inner=2),visits=2,level=p.level)
        end
        r = isnothing(band) ? compare_direct(specs,dev;opts...,groups) : band.selection
        (;forecast=verify_selection(r,dev,h),band)
    end
    (;models=map(f->f.forecast,fits),bands=map(f->f.band,fits))
end

function score_units(p,a,models)
    complete = a.complete[p.development+1:end]
    scores = fill(Inf,p.calibration+1,2)
    reference = copy(scores)
    for (j,ok) in enumerate(complete)
        ok || continue  # no response or prediction from an incomplete rig
        i = p.development+j
        for h in 1:2
            m = models[h]
            peak = raw = 0.
            for v in 1:2
                d = a.ds[i,v]
                for t in 1:p.samples-h
                    pt = forecast(m.model,d;origin=t)
                    pt.origin == t && pt.target == t+h && pt.status === :ok ||
                        error("forecast failure on $(d.id), horizon $h, origin $t")
                    yhat = only(pt.values)
                    expected = raw_value(m.beta,d,t)
                    checkclose(yhat,expected)
                    peak = max(peak,abs(yhat-d.y[1,pt.target]))
                    raw = max(raw,abs(expected-d.y[1,t+h]))
                end
            end
            checkclose(peak,raw)
            scores[j,h],reference[j,h] = peak,raw
        end
    end
    (;complete,scores,reference)
end

function verify_bands(p,a,bands,scores)
    for (h,b) in enumerate(bands)
        isnothing(b) && continue
        b.rank == p.rank && b.score_units == string.(p.development+1:fresh(p)-1) &&
            b.scores == scores[1:end-1,h] &&
            only(b.widths) == b.radius == sort(b.scores)[p.rank] ||
            error("calibration unit or width mismatch")
        i = fresh(p)
        a.complete[i] || continue
        visits = a.ds[i,:]
        s = assess_unit(b,visits;unit=i)
        hit = true
        for d in visits, t in 1:p.samples-h
            q = run_interval(b,d;unit=i,origin=t)
            q.status === :ok && q.target==t+h || error("failed fresh interval")
            hit &= only(q.lower) <= d.y[1,t+h] <= only(q.upper)
        end
        s.score == scores[end,h] && !s.failed && hit == s.covered == (s.score<=b.radius) ||
            error("fresh unit assessment mismatch")
    end
end

# The last score row belongs to the single fresh rig. Incomplete rows
# retain their original positions. Only their status is observable.
function decide(p,scores,complete,method,policy)
    method in METHODS && policy in POLICIES || throw(ArgumentError("unknown procedure"))
    size(scores) == (p.calibration+1,2) && length(complete)==size(scores,1) ||
        throw(DimensionMismatch("original rig roster required"))
    all(x -> x>=0,scores) || throw(ArgumentError("expected nonnegative scores"))
    cal = Float64.(scores[1:end-1,:])
    lost = .!complete[1:end-1]
    cal[lost,:] .= Inf
    k = method === :bonferroni ? p.adjusted : p.rank
    widths = if method === :joint
        w = partialsort!(vec(maximum(cal;dims=2)),k)
        (w,w)
    else
        ntuple(h -> partialsort!(cal[:,h],k),2)
    end
    issued = all(isfinite,widths) && (policy === :padded || !any(lost))
    failed = complete[end] && !all(isfinite,scores[end,:])
    hits = ntuple(h -> issued && complete[end] && scores[end,h] <= widths[h],2)
    (;method,policy,issued,incomplete=!complete[end],lost=count(lost),failed,
      hits,hit=all(hits),widths=issued ? widths : (Inf,Inf))
end

# An independent decision check uses counts, including at ties, rather
# than a sorted index. Each calibration rig enters exactly once.
function verify_decision(p,r,raw,complete)
    n = p.calibration
    k = ceil(Int,(n+1)*(r.method===:bonferroni ? 1-(1-p.level)/2 : p.level))
    columns = ntuple(2) do h
        [!complete[i] ? Inf : r.method===:joint ? max(raw[i,1],raw[i,2]) : raw[i,h]
         for i in 1:n]
    end
    issued = (r.policy===:padded || all(complete[1:n])) &&
             all(x -> count(isfinite,x)>=k,columns)
    r.issued==issued && r.incomplete==!complete[end] && r.lost==count(!,complete[1:n]) &&
        r.failed==(complete[end] && any(!isfinite,raw[end,:])) || error("outage mismatch")
    for h in 1:2
        x = columns[h]
        if issued
            expected = minimum(w for w in x if count(z->z<=w,x)>=k)
            checkclose(r.widths[h],expected)
        else
            isinf(r.widths[h]) || error("withheld width must be infinite")
        end
        ok = issued && complete[end] && count(z->z<raw[end,h],x)<k
        # Both sides calculate the scores in their own way. If score and width agree but for rounding, either answer is right.
        tie = issued && complete[end] && isapprox(raw[end,h],r.widths[h];rtol=1e-12)
        r.hits[h] == ok || tie || error("horizon hit mismatch")
    end
    r.hit == (r.hits[1] && r.hits[2]) || error("joint hit mismatch")
    nothing
end

function evaluate(p,a,models;bands=nothing)
    grid = score_units(p,a,models)
    !isnothing(bands) && verify_bands(p,a,bands,grid.scores)
    results = [begin
        r = decide(p,grid.scores,grid.complete,method,policy)
        verify_decision(p,r,grid.reference,grid.complete)
        r
    end for method in METHODS, policy in POLICIES]
    for j in eachindex(METHODS)
        s,b = results[j,1],results[j,2]
        !s.issued || (b.issued && s.hits==b.hits && s.widths==b.widths) ||
            error("issuance or hit nesting failed")
    end
    results
end

function panel(p,input,cut)
    clean = inventory(p,input.rows)
    all(clean.complete) || throw(ArgumentError("latent simulation roster incomplete"))
    fit = freeze(p,clean)
    arms = map(MASKS) do name
        if name === :clean
            evaluate(p,clean,fit.models;bands=fit.bands)
        else
            flags = getproperty(input,name)
            rows = truncate_visits(p,input.rows,flags,cut)
            a = inventory(p,rows)
            for (j,flag) in enumerate(flags)
                i = j+p.development
                a.status[i,1] === :complete && a.status[i,2] === (flag ? :short : :complete) &&
                    length(a.ds[i,2]) == (flag ? cut : p.samples) || error("mask misaligned")
            end
            evaluate(p,a,fit.models)
        end
    end
    (;winners=map(m->m.winner,fit.models),arms)
end

function estimate(x)
    n = length(x)
    n==0 && return (;n,mean=missing,se=missing)
    avg = sum(x)/n
    se = n==1 ? missing : sqrt(sum(v -> (v-avg)^2,x)/(n*(n-1)))
    (;n,mean=avg,se)
end

function describe(rs)
    sent = filter(r->r.issued,rs)
    (;attempted=length(rs),issued=length(sent),withheld=length(rs)-length(sent),
      missing_calibration=sum(r->r.lost,rs),incomplete=count(r->r.incomplete,rs),
      issued_incomplete=count(r->r.incomplete,sent),failed=count(r->r.failed,rs),
      horizon_hits=ntuple(h -> count(r->r.hits[h],rs),2),
      hits=count(r->r.hit,rs),issuance=estimate([r.issued for r in rs]),
      operational=estimate([r.hit for r in rs]),among_issued=estimate([r.hit for r in sent]),
      horizon=ntuple(h -> estimate([r.hits[h] for r in rs]),2),
      halfwidth=ntuple(h -> estimate([r.widths[h] for r in sent]),2))
end

function contrast(left,right,field)
    length(left)==length(right) || throw(DimensionMismatch("pair every attempted panel"))
    d = [getproperty(a,field)-getproperty(b,field) for (a,b) in zip(left,right)]
    (;gain=count(==(1),d),loss=count(==(-1),d),change=estimate(d))
end

function summarize(rows)
    isempty(rows) && throw(ArgumentError("no panels"))
    choices = ntuple(h -> count(r->r.winners[h]===:affine,rows),2)
    arms = Dict((a,m,s)=>[r.arms[i][j,k] for r in rows] for (i,a) in enumerate(MASKS)
                for (j,m) in enumerate(METHODS) for (k,s) in enumerate(POLICIES))
    summaries = [(;mask=a,method=m,policy=s,describe(arms[(a,m,s)])...)
                 for a in MASKS for m in METHODS for s in POLICIES]
    paired = NamedTuple[]
    for a in MASKS, m in METHODS, s in POLICIES
        key = (a,m,s)
        for ref in ((:clean,m,s),(a,:joint,s),(a,m,:strict))
            ref == key && continue
            left,right = arms[key],arms[ref]
            push!(paired,(;key,ref,issuance=contrast(left,right,:issued),
                          hits=contrast(left,right,:hit)))
        end
    end
    (;panels=length(rows),affine=choices,quadratic=length(rows).-choices,summaries,paired)
end

function issue_probability(mask,method,policy)
    mask === :clean && return 1.
    q = 0.95
    padded = policy===:padded && method!==:bonferroni
    q^19 + (padded ? 19*(1-q)*q^18 : 0.)
end

within(x,p) = abs(x.mean-p) <= 4sqrt(p*(1-p)/PANELS)

function checks(report)
    report.panels == PANELS || throw(ArgumentError("assessment requires the full panel count"))
    expected = [(a,m,s) for a in MASKS for m in METHODS for s in POLICIES]
    [(r.mask,r.method,r.policy) for r in report.summaries] == expected ||
        throw(ArgumentError("incomplete or misordered procedure table"))
    failures = String[]
    for r in report.summaries
        label = (r.mask,r.method,r.policy)
        r.attempted == r.issued+r.withheld == r.operational.n == r.issuance.n == PANELS &&
            r.among_issued.n == r.issued && r.hits <= r.issued-r.issued_incomplete &&
            all(h -> h.n==PANELS,r.horizon) && all(w -> w.n==r.issued,r.halfwidth) ||
            error("invalid panel denominator for $label")
        issuance = issue_probability(label...)
        within(r.issuance,issuance) || push!(failures,"issuance $label")
        if r.mask===:clean && r.policy===:strict
            r.method===:joint && !within(r.operational,0.9) && push!(failures,"joint coverage")
            if r.method===:separate
                for h in 1:2
                    within(r.horizon[h],0.9) || push!(failures,"marginal coverage $h")
                end
            end
        end
    end
    failures
end

# Deterministic short development fixture, with no simulation or seed.
function fixture()
    plan = Plan(3,4,10,3//5)
    drivers = [-1.,0.25,0.5,-0.75,1.,0.,0.75,-0.5,-0.25]
    rows = [begin
        u = [circshift(drivers,i+2v);0.]
        y = zeros(plan.samples)
        for t in 1:plan.samples-1
            y[t+1] = 0.5*y[t] + 0.6*u[t] + 0.125*u[t]^2
        end
        i>3 && (y[end] += 0.01*(2i+v))
        row(i,v,y,u)
    end for i in 1:fresh(plan) for v in 1:2]
    input = (;rows,independent=Bool[1,0,0,0,1],informative=Bool[0,1,1,0,0])
    plan,input
end

function selfcheck()
    p,data = fixture()
    r = panel(p,data,5)
    r.winners[1]===:quadratic || error("development recovery failed")
    all(x->x.issued,r.arms[1]) || error("clean fixture failed")
    all(x->x.incomplete && !x.hit,r.arms[2]) || error("incomplete fixture failed")
    all(x->!x.issued,r.arms[3]) || error("loss fixture failed")
    nothing
end

const CSV_HEADER = "panel,winner1,winner2,mask,method,policy,issued,incomplete,hit1,hit2,hit,width1,width2,lost,failed"

# Reserve the destination before the first draw. Exclusive creation also
# closes the race between a path check and opening a file for writing.
function with_csv(f,path)
    ispath(path) && throw(ArgumentError("choose a new CSV path"))
    fs = Base.Filesystem
    io = fs.open(path,fs.JL_O_WRONLY | fs.JL_O_CREAT | fs.JL_O_EXCL,0o600)
    try
        write(io,CSV_HEADER*"\n")
        f(io)
    finally
        close(io)
    end
end

function write_panel(io,j,result)
    length(result.winners)==2 && all(w -> w in (:affine,:quadratic),result.winners) &&
        length(result.arms)==length(MASKS) &&
        all(a -> size(a)==(length(METHODS),length(POLICIES)),result.arms) ||
        throw(ArgumentError("incomplete panel results"))
    buf = IOBuffer()
    for (i,mask) in enumerate(MASKS), (m,method) in enumerate(METHODS), (s,policy) in enumerate(POLICIES)
        r = result.arms[i][m,s]
        r.method === method && r.policy === policy && r.hit==all(r.hits) &&
            ((!r.issued || r.incomplete) ? !any(r.hits) : true) &&
            (r.issued ? all(w->isfinite(w) && w>=0,r.widths) : r.widths==(Inf,Inf)) ||
            throw(ArgumentError("inconsistent decision in panel $j"))
        join(buf,(j,result.winners...,mask,method,policy,Int(r.issued),Int(r.incomplete),
                  Int(r.hits[1]),Int(r.hits[2]),Int(r.hit),r.widths...,r.lost,Int(r.failed)),',')
        write(buf,'\n')
    end
    bytes = take!(buf)
    write(io,bytes) == length(bytes) || error("incomplete panel write")
    nothing
end

# Registration belongs to the coordinator. No seed, panel-count or preview
# override exists on the command line. The development path never reads a seed.
function registration(protocol)
    entries = filter(x->startswith(x,"Assessment seed = "),split(protocol,'\n'))
    length(entries)==1 || throw(ArgumentError("expected one assessment registration"))
    m = match(r"^Assessment seed = ([0-9a-f]{64})$",strip(only(entries)))
    isnothing(m) && throw(ArgumentError("assessment seed is unregistered"))
    only(m.captures)
end

function assess(path)
    seed = registration(read(joinpath(@__DIR__,"..","docs","partial_visits.md"),String))
    selfcheck()
    plan = Plan(6,19,48,9//10)
    rows = with_csv(path) do io
        map(1:PANELS) do j
            try
                source(i,v,t) = uniforms("partial-visits/v1/$seed/$j/$i/$v/$t")
                result = panel(plan,generate(plan,source),24)
                write_panel(io,j,result)
                result
            catch
                println(stderr,"Assessment stopped at panel $j. Retain the seed, CSV and failure.")
                rethrow()
            end
        end
    end
    report = summarize(rows)
    println((;report.panels,report.affine,report.quadratic))
    foreach(println,report.summaries)
    foreach(println,report.paired)
    failures = checks(report)
    isempty(failures) || error("assessment checks failed: $(join(failures,", "))")
    println("Partial visits assessment checks passed")
end

function result_path(args)
    isempty(args) && return nothing
    length(args)==2 && args[1]=="--assess" && !isempty(strip(args[2])) &&
        !startswith(args[2],"-") || throw(ArgumentError("expected no arguments or --assess OUTPUT.csv"))
    args[2]
end

function main(args)
    path = result_path(args)
    isnothing(path) || return assess(path)
    selfcheck()
    println("Partial visits development fixture passed. No assessment drawn.")
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    PartialVisits.main(ARGS)
end
