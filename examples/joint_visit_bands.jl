# Deterministic worked example. No file or device input.
module JointVisitBands
using NonlinearIdentification
include("visit_roster.jl")
const Plan = VisitRoster.Plan
const LEADS = (1,3)
const OUTPUTS = ("pressure","flow")
const UNITS = ("kPa","L/min")
const LAYOUT = (outputs=OUTPUTS,units=UNITS,inputs=("drive","inlet"),input_units=("V","kPa"))
const SCALES = ((1.,0.2),(2.,0.4))   # per lead, in the two original output units
const HISTORY = 2
const LEVEL = 3//4
const LIMIT = 150.
const TS = 0.25
const AGE = 0.375

# A dense logger grid is required. Keep missing entries at their true ticks.
# Packet rows, in measurement order, need not arrive in that order.
function identify(plan,role,r)
    id = VisitRoster.label(r.id)
    pos = findfirst(s -> s.id == id,plan.slots)
    isnothing(pos) && throw(ArgumentError("unknown acquisition $id"))
    s = plan.slots[pos]
    s.role === role && r.role === role && s.unit == VisitRoster.label(r.unit) &&
        r.visit isa Integer && !(r.visit isa Bool) && r.visit == s.visit ||
        throw(ArgumentError("role, rig or visit mismatch for $id"))
    s
end

function inputs(plan,s,r;live=false)
    isequal(r.layout,LAYOUT) && r.period == plan.period == TS ||
        throw(ArgumentError("expected the pump channels, units and period"))
    n = length(r.time)
    1 <= n <= plan.samples && length(r.drive)==n && size(r.dispatch)==(length(LEADS),n) ||
        throw(ArgumentError("expected one drive value and a dispatch log per scheduled tick"))
    r.time isa Vector{Float64} && r.drive isa AbstractVector{<:Union{Missing,Float64}} &&
        r.dispatch isa AbstractMatrix{<:Union{Missing,Bool}} ||
        throw(ArgumentError("use Float64 measurements and Boolean dispatch flags or missing"))
    all(i -> r.time[i] == s.start+(i-1)*TS,1:n) ||
        throw(ArgumentError("keep the original visit grid, including interrupted ticks"))
    q = r.packets
    VisitRoster.label(q.id) == s.id && q.tick isa Vector{Int} && all(i -> 1 <= i <= n,q.tick) &&
        q.value isa AbstractVector{<:Union{Missing,Float64}} && q.ready isa Vector{Float64} ||
        throw(ArgumentError("expected inlet packets from this visit"))
    live && any(>(last(r.time)),q.ready) && throw(ArgumentError("supply only delivered packets"))
    inlet = align_input(r.time,r.time[q.tick],q.value;received_at=q.ready,max_age=AGE)
    (;n,r.time,r.drive,r.dispatch,inlet)
end

# On a flagged retrospective log an absent packet may have reached
# the live forecaster. An omitted tick can change the input only if it
# could still be fresh and is newer than the latest recorded delivery.
function uncertain_inlet(a,q)
    logged = falses(a.n)
    logged[q.tick] .= true
    unknown = falses(a.n)
    gap = 0
    for i in 1:a.n
        logged[i] || (gap = i)
        j = a.inlet.source[i]
        latest = ismissing(j) ? 0 : q.tick[j]
        unknown[i] = (gap > latest && a.time[i]-a.time[gap] <= AGE) ||
                     (a.inlet.status[i] === :invalid && ismissing(q.value[j]))
    end
    unknown
end

function inventory(plan,role,rows)
    records = Dict{String,NamedTuple}()
    for r in rows
        s = identify(plan,role,r)
        haskey(records,s.id) && throw(ArgumentError("duplicate visit $(s.id)"))
        a = inputs(plan,s,r)
        r.partial isa Bool && r.y isa AbstractMatrix{<:Union{Missing,Float64}} &&
            size(r.y)==(length(OUTPUTS),a.n) || throw(ArgumentError("invalid output log"))
        unknown_inlet = r.partial ? uncertain_inlet(a,r.packets) : nothing
        records[s.id] = (;a...,r.partial,r.y,unknown_inlet)
    end
    slots = filter(s -> s.role === role,plan.slots)
    [(unit=slots[i].unit,visits=Tuple((slot=s,log=get(records,s.id,nothing))
         for s in slots[i:i+1])) for i in 1:2:length(slots)]
end

present(x) = !ismissing(x) && isfinite(x)
function training_record(v)
    a = v.log
    U = permutedims(hcat(a.drive,a.inlet.values))
    Experiment(Float64.(a.y),Float64.(U),TS;id=v.slot.id,timestamps=a.time,
               ynames=OUTPUTS,yunits=UNITS,unames=LAYOUT.inputs,uunits=LAYOUT.input_units)
end

candidates() = (level=NARX([constant()]),
                driven=NARX([constant(),U(1,1),U(2,1),U(1,2)]))

"""Choose models on whole development rigs. Keep the returned selections read-only."""
function develop(plan::Plan,rows)
    units = inventory(plan,:development,rows)
    visits = [v for u in units for v in u.visits]
    for v in visits
        a = v.log
        !isnothing(a) && !a.partial && a.n==plan.samples && all(present,a.y) &&
            all(present,a.drive) && all(present,a.inlet.values) &&
            all(k -> all(isequal(true),view(a.dispatch,k,HISTORY:a.n-LEADS[k])),eachindex(LEADS)) ||
            throw(ArgumentError("incomplete development visit $(v.slot.id)"))
    end
    data = training_record.(visits)
    groups = [v.slot.unit for v in visits]
    selections = map(eachindex(LEADS)) do k
        f = compare_direct(candidates(),data;groups,horizon=LEADS[k],warmup=HISTORY,
                           scales=collect(SCALES[k]),preprocess=:standardize,limit=LIMIT)
        !isnothing(f.model) && f.model.warmup==HISTORY ||
            throw(ArgumentError("no usable development fit at lead $(LEADS[k])"))
        f
    end
    (;plan,selections=Tuple(selections))
end

# The score is the *first* nonnegative Float64 radius whose displayed
# inclusive interval accepts this reading. This definition handles rounding
# of both endpoints. It never uses an internal package calibration object.
bounds(x,s,r) = (x-r*s,x+r*s)
function required(x,y,s)
    x == y && return 0.
    lo,hi = UInt64(0),reinterpret(UInt64,Inf)
    while hi-lo>1
        mid = (lo+hi)>>1
        l,u = bounds(x,s,reinterpret(Float64,mid))
        if l <= y <= u
            hi = mid
        else
            lo = mid
        end
    end
    reinterpret(Float64,hi)
end

# Same decision for calibration, live service and audit. Only the two
# input columns available at the origin are supplied. No response is read.
function point(dev,a,k,o)
    stop(status,reason) = (;status,reason,values=nothing)
    (isnothing(a) || o>a.n) && return stop(:unknown,:no_log)
    flag = a.dispatch[k,o]
    ismissing(flag) && return stop(:unknown,:dispatch_unknown)
    flag || return stop(:failed,:suppressed)
    window = o-HISTORY+1:o
    partial = hasproperty(a,:partial) && a.partial
    uncertain = false
    for i in window
        if partial && ismissing(a.drive[i])
            uncertain = true
        else
            present(a.drive[i]) || return stop(:failed,:drive_unavailable)
        end
        if partial && a.unknown_inlet[i]
            uncertain = true
        else
            a.inlet.status[i] === :ok || return stop(:failed,a.inlet.status[i])
        end
    end
    uncertain && return stop(:unknown,:input_log_incomplete)
    U = permutedims(hcat(a.drive[window],a.inlet.values[window]))
    f = dev.selections[k]
    p = forecast(f.model,zeros(2,0),Float64.(U);output_age=HISTORY,limit=f.limit)
    p.status === :ok || return stop(:failed,p.reason)
    (;status=:ok,reason=:ok,p.values)
end

function cells(dev,s,a,k,o,radius)
    p = point(dev,a,k,o)
    h = LEADS[k]
    map(eachindex(OUTPUTS)) do j
        x = isnothing(p.values) ? missing : p.values[j]
        l,u = ismissing(x) || isnothing(radius) ? (missing,missing) :
              bounds(x,SCALES[k][j],radius)
        (;s.unit,s.visit,s.id,origin=o,horizon=h,target=o+h,output=OUTPUTS[j],
          units=UNITS[j],p.status,p.reason,center=x,lower=l,upper=u)
    end
end

"""Emit every still scheduled lead at the last tick of a delivered input prefix."""
function live(fit,r)
    fit.issued || throw(ArgumentError("no finite joint band"))
    p = fit.dev.plan
    s = identify(p,:assessment,r)
    a = inputs(p,s,r;live=true)
    HISTORY <= a.n < p.samples || throw(ArgumentError("no scheduled forecast here"))
    [c for k in eachindex(LEADS) if a.n+LEADS[k] <= p.samples
       for c in cells(fit.dev,s,a,k,a.n,fit.radius)]
end

function score_unit(dev,u,radius=nothing)
    rows = NamedTuple[]
    partial = false
    for v in u.visits
        a = v.log
        partial |= !isnothing(a) && a.partial
        for k in eachindex(LEADS), o in HISTORY:dev.plan.samples-LEADS[k]
            for (j,c) in enumerate(cells(dev,v.slot,a,k,o,radius))
                y = isnothing(a) || c.target>a.n ? missing : a.y[j,c.target]
                truth = present(y) ? y : missing
                measured = c.status === :ok && !ismissing(truth)
                cost = measured ? required(c.center,truth,SCALES[k][j]) : missing
                hit = measured && !isnothing(radius) ? c.lower <= truth <= c.upper : missing
                push!(rows,(;c...,truth,cost,hit))
            end
        end
    end
    # Dispatch status is shared across outputs. Count it once per call.
    calls = view(rows,1:length(OUTPUTS):length(rows))
    service = (;planned=length(calls),ok=count(c -> c.status === :ok,calls),
                failed=count(c -> c.status === :failed,calls),
                unknown=count(c -> c.status === :unknown,calls))
    failed = service.failed>0
    censored = partial || service.unknown>0 || any(c -> ismissing(c.truth),rows)
    witnessed = maximum((c.cost for c in rows if !ismissing(c.cost));init=0.)
    lower = failed ? Inf : witnessed
    upper = censored ? Inf : lower
    missed = any(c -> c.hit === false,rows)
    (;u.unit,rows,service,partial,failed,censored,witnessed,lower,upper,missed)
end

"""Rank upper scores over the fixed rig roster. Keep the lower rank for diagnosis only."""
function calibrate(dev,rows)
    units = [score_unit(dev,u) for u in inventory(dev.plan,:calibration,rows)]
    k = ceil(Int,(length(units)+1)*LEVEL)
    lo = sort(getproperty.(units,:lower))[k]
    r = sort(getproperty.(units,:upper))[k]
    widths = map(s -> r .* s,SCALES)
    issued = all(w -> all(v -> isfinite(LIMIT+v),w),widths)
    reason = !isfinite(r) ? :insufficient_finite_rigs : !issued ? :width_overflow : :ok
    (;dev,units,rank=k,lower_rank=lo,radius=r,issued,reason,widths=issued ? widths : nothing)
end

"""A known failure or miss settles the joint event even if another cell is censored."""
function assess(fit,rows)
    units = inventory(fit.dev.plan,:assessment,rows)
    results = map(units) do u
        if !fit.issued
            return (;u.unit,status=:withheld,audit=nothing)
        end
        a = score_unit(fit.dev,u,fit.radius)
        status = a.failed ? :failed : a.missed ? :miss : a.censored ? :unknown : :covered
        (;u.unit,status,audit=a)
    end
    countof(s) = count(x -> x.status===s,results)
    n = length(units)
    covered,unknown = countof(:covered),countof(:unknown)
    summary = (;planned=n,covered,unknown,miss=countof(:miss),failed=countof(:failed),
                withheld=countof(:withheld),
                any_censoring=fit.issued ? count(x -> x.audit.censored,results) : missing,
                any_observed_miss=fit.issued ? count(x -> x.audit.missed,results) : missing,
                verified_fraction=covered//n,
                possible_fraction=(covered+unknown)//n)
    (;results,summary)
end

# The fixture is a deterministic arithmetic check. Its role labels only
# exercise the data flow. The records provide no evidence about performance.
function schedule()
    units = [(;role,unit,ids=("$unit-1","$unit-2"),starts=(0.,4.))
             for (role,prefix,n) in ((:development,"D",3),(:calibration,"C",7),(:assessment,"A",8))
             for unit in ["$prefix$i" for i in 1:n]]
    Plan(units;samples=10,period=TS)
end

function sample(p,s)
    n = p.samples
    tick = collect(1:n)
    time = s.start .+ TS .* (tick .- 1)
    base = s.unit=="D1" ? 2. : s.unit=="D3" ? 4. : 3.
    drive_at(i) = base+(isodd(i) ? 1. : -1.)
    drive = drive_at.(tick)
    inlet = fill(s.visit==1 ? 94. : 98.,n)
    packets = (;s.id,tick,ready=copy(time),value=inlet)
    dispatch = Matrix{Union{Missing,Bool}}(trues(length(LEADS),n))
    lastvisit = s.visit==2
    lastvisit && s.unit=="C7" && (drive[n-3] += 8.)
    y = Matrix{Union{Missing,Float64}}(undef,2,n)
    for t in tick
        a = t>1 ? drive[t-1] : drive_at(t-1)
        b = t>2 ? drive[t-2] : drive_at(t-2)
        z = inlet[1]-96
        y[1,t] = 60 + 2a + b + z/2
        y[2,t] = 1 + a/4 - b/8 + z/16
    end
    if lastvisit
        for i in 1:4
            s.unit=="C$i" && (y[1,end] += i/2)
        end
        s.unit=="C5" && (y[2,end] += 0.625)
        s.unit=="C6" && (y[1,3] += 6.)    # only lead one targets tick three
        s.unit=="A1" && (y[1,end] += 1.)
        s.unit in ("A2","A3") && (y[2,end] += 2.)
        s.unit=="A3" && (dispatch[1,end-1] = false)
        s.unit in ("A4","A5") && (y[2,end] = missing)
        s.unit=="A5" && (y[1,end] += 9.)
        s.unit=="A6" && (drive[end-1] = 100.)
        s.unit=="A8" && (packets.ready[6:7] .+= 0.75)
    end
    (;s.role,s.unit,s.visit,s.id,period=TS,layout=LAYOUT,time,drive,packets,dispatch,y,partial=false)
end

function fixture()
    plan = schedule()
    batch(role) = [sample(plan,s) for s in plan.slots if s.role===role && s.unit!="A7"]
    (;plan,development=batch(:development),calibration=batch(:calibration),held=batch(:assessment))
end

# Replay only packets actually delivered by the clock tick. The live
# interface needs no outcome, future dispatch flag or final partial flag.
function delivered(r,o)
    q = r.packets
    j = findall(<=(r.time[o]),q.ready)
    packets = (;q.id,tick=q.tick[j],ready=q.ready[j],value=q.value[j])
    (;r.role,r.unit,r.visit,r.id,r.period,r.layout,time=r.time[1:o],drive=r.drive[1:o],
      packets,dispatch=r.dispatch[:,1:o])
end

function example()
    x = fixture()
    dev = develop(x.plan,x.development)
    fit = calibrate(dev,x.calibration)
    now = live(fit,delivered(first(x.held),4))
    report = assess(fit,x.held)
    (;fit,now,report)
end

if abspath(PROGRAM_FILE) == @__FILE__
    let result = example()
        println("One rig must pass every call across both visits, leads and outputs.")
        println("Rig maxima in roster order ",[round(u.upper;sigdigits=6) for u in result.fit.units])
        println("Rank ",result.fit.rank," of ",length(result.fit.units),
                " from smallest, joint radius ",round(result.fit.radius;sigdigits=6))
        println("Live prefix at tick 4, rounded for display only")
        for c in result.now
            if c.status === :ok
                x,l,u = round.((c.center,c.lower,c.upper);sigdigits=6)
                println("  Lead ",c.horizon," to tick ",c.target,"  ",c.output,"  ",x,
                        " [",l,", ",u,"] ",c.units)
            else
                println("  Lead ",c.horizon,"  ",c.output,"  ",c.reason)
            end
        end
        println("Fabricated outcomes by planned rig")
        for r in result.report.results
            println("  ",r.unit,"  ",r.status,r.audit.censored ? "  (censored)" : "")
        end
        t = result.report.summary
        println("Verified ",t.covered," of ",t.planned,", unresolved ",t.unknown,
                ". These counts demonstrate the accounting only.")
    end
end
end # module
