# A deterministic acquisition checklist, not a resampling or coverage study.
module VisitRoster
using NonlinearIdentification

const ROLES = (:development,:calibration,:assessment)
const LAYOUT = (output="response",input="drive",yunit="V",uunit="mA",availability=:measured)
const HORIZON = 2
const LEVEL = 3//4
const LIMIT = 20.0

function label(x)
    x isa AbstractString && !isempty(strip(x)) ||
        throw(ArgumentError("expected a nonempty string identifier"))
    String(strip(x))
end

function seconds(x)
    x isa Real && !(x isa Bool) && isfinite(Float64(x)) && Float64(x) == x ||
        throw(ArgumentError("supply exactly representable, rebased seconds"))
    Float64(x)
end

# One row per planned independent unit, in the order to use for fitting.
# Store only immutable copies. Neither role nor expected length is inferred
# from the observations that eventually arrive.
struct Plan
    slots::Tuple
    samples::Int
    period::Float64
    function Plan(units; samples, period)
        units isa Union{AbstractVector,Tuple} || throw(ArgumentError("supply unit rows"))
        samples isa Integer && !(samples isa Bool) && 5 <= samples <= typemax(Int) ||
            throw(ArgumentError("plan at least five samples per visit"))
        n,dt = Int(samples),seconds(period)
        dt > 0 && dt/2 > 0 || throw(ArgumentError("invalid period"))
        slots = NamedTuple[]
        ids,seen = Set{String}(),Set{String}()
        for row in units
            row isa NamedTuple && all(k -> haskey(row,k),(:role,:unit,:ids,:starts)) ||
                throw(ArgumentError("expected a unit row with role, unit, ids and starts"))
            row.role isa Symbol && row.role in ROLES || throw(ArgumentError("unknown role"))
            unit = label(row.unit)
            unit in seen && throw(ArgumentError("duplicate or overlapping unit $unit"))
            push!(seen,unit)
            all(v -> v isa Union{AbstractVector,Tuple} && length(v)==2,(row.ids,row.starts)) ||
                throw(ArgumentError("plan exactly two acquisitions per unit"))
            last_time = -Inf
            for (visit,(key,t)) in enumerate(zip(row.ids,row.starts))
                id,start = label(key),seconds(t)
                id in ids && throw(ArgumentError("duplicate acquisition $id"))
                push!(ids,id)
                start > last_time || throw(ArgumentError("overlapping or reversed visits"))
                for i in 1:n
                    now = start+(i-1)*dt
                    isfinite(now) && now > last_time && (i==1 || abs((now-last_time)-dt) < dt/2) ||
                        throw(ArgumentError("unresolvable visit grid, rebase time"))
                    last_time = now
                end
                push!(slots,(;role=row.role,unit,visit,id,start))
            end
        end
        for (role,minimum_units) in zip(ROLES,(2,3,1))
            count(s -> s.role === role,slots) >= 2*minimum_units ||
                throw(ArgumentError("too few $role units for this protocol"))
        end
        new(Tuple(slots),n,dt)
    end
end

function identity_check(slots,row)
    fields = (:role,:unit,:visit,:id,:period,:layout,:partial,:time,:ticks,:runs,:y,:u)
    row isa NamedTuple && all(k -> haskey(row,k),fields) ||
        throw(ArgumentError("missing visit identity, acquisition metadata or raw columns"))
    id = label(row.id)
    pos = findfirst(s -> s.id == id,slots)
    isnothing(pos) && throw(ArgumentError("unknown acquisition or wrong role for $id"))
    s = slots[pos]
    row.role === s.role && label(row.unit)==s.unit &&
        row.visit isa Integer && !(row.visit isa Bool) && row.visit==s.visit ||
        throw(ArgumentError("role, unit or visit disagrees with acquisition $id"))
    s
end

# Check a raw delivery before constructing a usable Experiment. split_gaps
# exposes the positions and kinds of faults. No fragment becomes a visit.
function inspect_visit(p,s,row; prefix=false)
    row.partial isa Bool || throw(ArgumentError("partial must be explicit"))
    columns = (row.y,row.u,row.time,row.ticks,row.runs)
    all(x -> x isa AbstractVector,columns) || throw(ArgumentError("supply raw vectors"))
    Base.require_one_based_indexing(columns...)
    issues = Symbol[]
    row.partial && push!(issues,:partial)
    isequal(row.layout,LAYOUT) || push!(issues,:layout)
    seconds(row.period) == p.period || push!(issues,:period)
    n = length(row.time)
    n < p.samples && push!(issues,:short)
    n > p.samples && push!(issues,:overlong)
    n == 0 && push!(issues,:empty)
    all(x -> length(x)==n,columns) || push!(issues,:ragged)
    record = nothing
    dropped,breaks = (),()
    if n > 0 && !(:ragged in issues)
        all(i -> row.ticks[i] isa Integer && !(row.ticks[i] isa Bool) &&
            row.ticks[i] == i,1:n) || push!(issues,:counter)
        runs = label.(row.runs)
        all(==(s.id),runs) || push!(issues,:source)
        # Exact rebased grids only. A regular but shifted prefix is invalid.
        all(i -> row.time[i] isa Real && !(row.time[i] isa Bool) &&
            row.time[i] == s.start+(i-1)*p.period,1:n) || push!(issues,:grid)
        for column in (row.y,row.u)
            all(x -> ismissing(x) || x isa Union{Float32,Float64},column) ||
                throw(ArgumentError("expected floating measurements or missing"))
        end
        parts = split_gaps(row.y,row.u,p.period;timestamps=row.time,runs,id=s.id)
        dropped,breaks = Tuple(parts.dropped),Tuple(parts.breaks)
        append!(issues,(x.reason for x in dropped))
        append!(issues,(x.reason for x in breaks))
        if isempty(issues) || (prefix && issues == [:short])
            parts.ranges == [1:n] || error("inconsistent gap audit")
            record = Experiment(Float64.(row.y),Float64.(row.u),p.period;
                id=s.id,timestamps=row.time,ynames=[LAYOUT.output],unames=[LAYOUT.input],
                yunits=[LAYOUT.yunit],uunits=[LAYOUT.uunit],availability=LAYOUT.availability)
        end
    end
    (;slot=s,observed=n,issues=Tuple(unique(issues)),dropped,breaks,record)
end

"""Match by acquisition ID, then cross-check role, unit and visit. Return every planned slot."""
function audit(p::Plan,role,rows)
    role isa Symbol && role in ROLES || throw(ArgumentError("unknown role"))
    slots = filter(s -> s.role === role,p.slots)
    observed = Dict{String,NamedTuple}()
    for row in rows
        s = identity_check(slots,row)
        haskey(observed,s.id) && throw(ArgumentError("duplicate delivery $(s.id)"))
        observed[s.id] = inspect_visit(p,s,row)
    end
    visits = [get(observed,s.id,(slot=s,observed=0,issues=(:absent,),dropped=(),
                                  breaks=(),record=nothing)) for s in slots]
    units = [(unit=visits[i].slot.unit,visits=(visits[i],visits[i+1]),
              complete=isempty(visits[i].issues) && isempty(visits[i+1].issues))
             for i in 1:2:length(visits)]
    (;role,units,complete=all(u -> u.complete,units))
end

candidates() = (mean=NARX([constant()]),driven=NARX([constant(),U(1)]))
options() = (horizon=HORIZON,preprocess=:standardize,scales=[1.0],limit=LIMIT)

function inputs(a)
    a.complete || throw(ArgumentError("incomplete $(a.role) roster"))
    records = Experiment{Float64}[v.record for u in a.units for v in u.visits]
    groups = String[u.unit for u in a.units for _ in u.visits]
    (;records,groups)
end

# calibrate_runs publicly accepts candidates and training records, not a
# prefitted selection. Compare the deterministic refit to the earlier one.
function signature(selection)
    m = selection.model
    z = m.scaling
    (;selection.chosen,losses=Tuple(x.loss for x in selection.summary),
      coefficients=Tuple(only(m.model.equations).coefficients),
      scaling=(only(z.ycenter),only(z.yscale),only(z.ucenter),only(z.uscale)))
end

"""Select using development units only. Keep the returned snapshot read-only."""
function develop(p::Plan,rows)
    a = audit(p,:development,rows)
    failed(why) = (;plan=p,audit=a,status=why,selection=nothing,frozen=nothing)
    a.complete || return failed(:incomplete_development)
    train = inputs(a)
    selection = compare_direct(candidates(),train.records;groups=train.groups,options()...)
    isnothing(selection.model) && return failed(:no_fit)
    (;plan=p,audit=a,status=:selected,selection,frozen=signature(selection))
end

"""Withhold on any incomplete calibration unit. Never rank the survivors alone."""
function calibrate(dev,rows)
    p = dev.plan
    a = audit(p,:calibration,rows)
    withheld(why,detail=nothing) = (;plan=p,audit=a,status=why,detail,band=nothing)
    dev.status === :selected || return withheld(dev.status)
    a.complete || return withheld(:incomplete_calibration)
    train,cal = inputs(dev.audit),inputs(a)
    band = try
        calibrate_runs(candidates(),train.records,cal.records;level=LEVEL,visits=2,
                       training_units=train.groups,calibration_units=cal.groups,options()...)
    catch err
        err isa Union{ArgumentError,EstimationError} || rethrow()
        return withheld(:calibration_error,sprint(showerror,err))
    end
    isequal(dev.frozen,signature(band.selection)) ||
        error("development refit changed after selection")
    (;plan=p,audit=a,status=:issued,detail=nothing,band)
end

"""Use only the acquisition prefix delivered so far. A device partial flag is a fault."""
function live(fit,row)
    isnothing(fit.band) && throw(ArgumentError("no finite band was issued"))
    p = fit.plan
    s = identity_check(filter(x -> x.role === :assessment,p.slots),row)
    v = inspect_visit(p,s,row;prefix=true)
    v.issues == (:short,) && 1 <= v.observed <= p.samples-HORIZON ||
        throw(ArgumentError("expected an intact live prefix with a scheduled target"))
    run_interval(fit.band,v.record;unit=s.unit)
end

function score_unit(fit,u)
    if !u.complete || isnothing(fit.band)
        status = !u.complete ? :incomplete : :withheld
        return (;u.unit,status,score=missing,covered=missing)
    end
    ds = Experiment{Float64}[v.record for v in u.visits]
    r = assess_unit(fit.band,ds;unit=u.unit)
    status = r.failed ? :failed : r.covered ? :covered : :miss
    (;u.unit,status,score=r.score,covered=r.covered)
end

"""Report one outcome per planned assessment unit, including absent units."""
function assess(fit,rows)
    a = audit(fit.plan,:assessment,rows)
    results = [score_unit(fit,u) for u in a.units]
    tally(status) = count(r -> r.status === status,results)
    planned = length(results)
    covered,misses,failed = tally(:covered),tally(:miss),tally(:failed)
    incomplete,withheld = tally(:incomplete),tally(:withheld)
    scored = covered+misses+failed
    scored+incomplete+withheld == planned || error("inconsistent assessment accounting")
    summary = (;planned,covered,misses,failed,incomplete,withheld,scored,
                verified_fraction=covered//planned,
                among_scored=iszero(scored) ? missing : covered//scored)
    (;fit.status,audit=a,results,summary)
end

# Small exact-grid fixture. The three roles are separate batches, and the
# schedule exists even when a batch or a whole unit never arrives.
function schedule()
    [(;role,unit,ids=("$unit-first","$unit-second"),starts=(0.,4.))
     for (role,units) in ((:development,("D1","D2","D3")),
                          (:calibration,("C1","C2","C3")),
                          (:assessment,("A1","A2","A3","A4","A5"))) for unit in units]
end

function example_row(p,s,offset=0.)
    ticks = collect(1:p.samples)
    time = s.start .+ (ticks .- 1) .* p.period
    u = [isodd(i) ? -1. : 1. for i in ticks]
    y = [0.;0.;2 .* u[1:end-2] .+ offset]
    (;s.role,s.unit,s.visit,s.id,p.period,layout=LAYOUT,partial=false,
      ticks,time,runs=fill(s.id,p.samples),y,u)
end

function first_samples(row,n)
    merge(row,(;ticks=row.ticks[1:n],time=row.time[1:n],runs=row.runs[1:n],
                y=row.y[1:n],u=row.u[1:n]))
end

function fixture()
    plan = Plan(schedule();samples=8,period=0.25)
    development = [example_row(plan,s) for s in plan.slots if s.role === :development]
    offsets = Dict("C1"=>0.5,"C2"=>1.0,"C3"=>1.5)
    calibration = [example_row(plan,s,s.visit==2 ? offsets[s.unit] : 0.)
                   for s in plan.slots if s.role === :calibration]
    assessment = [example_row(plan,s) for s in plan.slots
                  if s.role === :assessment && s.unit != "A4"]
    for (i,r) in enumerate(assessment)
        r.visit == 2 || continue
        r.unit == "A1" && (r.y[end] += 1.)
        r.unit == "A2" && (r.y[end] += 2.)
        r.unit == "A3" && (assessment[i] = first_samples(r,5))
        r.unit == "A5" && (r.u[end-HORIZON] = 15.) # late prediction exceeds LIMIT
    end
    (;plan,development,calibration,assessment)
end

function example()
    data = fixture()
    dev = develop(data.plan,data.development)
    fit = calibrate(dev,data.calibration)
    point = live(fit,first_samples(first(data.assessment),3))
    report = assess(fit,data.assessment)
    (;dev,fit,point,report)
end

if abspath(PROGRAM_FILE) == @__FILE__
    let result = example()
        println("Selected ",result.dev.frozen.chosen," at horizon ",HORIZON)
        println("Calibration rank ",result.fit.band.rank," on ",result.fit.band.score_units)
        println("First live target ",result.point.target)
        foreach(println,result.report.results)
        println(result.report.summary)
    end
end
end # module
