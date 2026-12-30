# Experimental split calibration with one score per physical unit.
if !isdefined(@__MODULE__, :RunBands)
    include("run_bands.jl")
end

module UnitBands
using NonlinearIdentification
using ..RunBands
include("pilot_roster.jl")

# Normalize identifiers before checking overlap. Labels must represent the
# physical sampling unit, even if the logger assigned a fresh ID each visit.
function label(id)
    id isa AbstractString && !isempty(strip(id)) ||
        throw(ArgumentError("unit and acquisition IDs must be nonempty strings"))
    String(strip(id))
end

function unpack(unit)
    unit isa Pair || throw(ArgumentError("expected unit ID => vector of runs"))
    id,runs = unit
    runs isa AbstractVector && !isempty(runs) && all(d -> d isa Experiment,runs) ||
        throw(ArgumentError("supply a nonempty vector of experiments per unit"))
    label(id) => runs
end

function check_runs(units)
    allunique(first.(units)) || throw(ArgumentError("repeated physical unit"))
    ids = [label(d.id) for (_,runs) in units for d in runs]
    allunique(ids) || throw(ArgumentError("repeated acquisition ID"))
    ids
end

function check_shape(runs,m,n)
    length(runs) == m && all(d -> length(d) == n,runs) ||
        throw(ArgumentError("match acquisition count and run length across units"))
end

"""
    calibrate(candidates, training, calibration; horizon, level=9//10, ...)

Pass two vectors of unit ID => acquisitions. Select by holding out one
entire training unit at a time. Rank one maximum score per calibration
unit, spanning all acquisitions, outputs and eligible targets. Fix the
acquisition protocol in advance. Unit labels cannot prove exchangeability.
"""
function calibrate(candidates,training,calibration;kwargs...)
    cal = [unpack(u) for u in calibration]
    isempty(cal) && throw(ArgumentError("no calibration units"))
    template = last(first(cal))
    m,n = length(template),length(first(template))
    for (_,runs) in cal
        check_shape(runs,m,n)
    end
    plan = [id => [d.id for d in runs] for (id,runs) in cal]
    result = calibrate_planned(candidates,training,plan,cal;samples=n,kwargs...)
    isnothing(result.band) && throw(ArgumentError("no finite band at this rank"))
    result.band
end

function planned_unit(unit)
    unit isa Pair || throw(ArgumentError("expected unit ID => vector of acquisition IDs"))
    id,visits = unit
    visits isa AbstractVector && !isempty(visits) ||
        throw(ArgumentError("plan at least one acquisition per unit"))
    label(id) => [label(v) for v in visits]
end

"""
    calibrate_planned(candidates, training, roster, observed; samples, horizon, ...)

Declare calibration units and their acquisition IDs before collecting data.
Supply observed units as in `calibrate`, omitting absent visits and wholly
absent units. Order is immaterial. Reserve even the IDs of missing visits.
An incomplete unit and a failed prediction both receive infinite upper
scores, with separate statuses in `visits`. Never rerank on complete cases.
Pass a feasible `pilot=plan_roster(...)` to lock the unit count and
rank. The caller must enforce disjoint pilot data and the stated outage
grouping. A later forecast failure still counts against issuance.
On abstention `band` is nothing. Coverage conditional on issuance can
be below the nominal level when loss depends on the latent error.
"""
function calibrate_planned(candidates,training,roster,observed;samples,horizon,
                           level=nothing,pilot=nothing,preprocess=:none,margin=0,scales=nothing,limit=Inf)
    samples isa Integer && !(samples isa Bool) && samples > 0 ||
        throw(ArgumentError("expected a positive planned run length"))
    if !isnothing(pilot)
        pilot.feasible || throw(ArgumentError("pilot found no feasible roster"))
        isnothing(level) || level == pilot.level || throw(ArgumentError("level differs from pilot"))
        level = pilot.level
    elseif isnothing(level)
        level = 9//10
    end
    0 < level < 1 || throw(ArgumentError("invalid level"))
    train = [unpack(u) for u in training]
    length(train) >= 2 || throw(ArgumentError("need at least two training units"))
    plan = [planned_unit(u) for u in roster]
    isempty(plan) && throw(ArgumentError("no calibration units"))
    if !isnothing(pilot)
        length(plan) == pilot.units && ceil(Int,(length(plan)+1)*level) == pilot.rank ||
            throw(ArgumentError("roster size or rank differs from pilot"))
    end
    m,n = length(last(first(plan))),Int(samples)
    all(p -> length(last(p)) == m,plan) ||
        throw(ArgumentError("unequal planned acquisition counts"))
    calibration_ids = first.(plan)
    unit_ids = vcat(first.(train),calibration_ids)
    allunique(unit_ids) || throw(ArgumentError("repeated physical unit"))
    ids = vcat(check_runs(train),[v for (_,vs) in plan for v in vs])
    allunique(ids) || throw(ArgumentError("reused planned or training acquisition ID"))

    cal = [unpack(u) for u in observed]
    check_runs(cal)
    expected = Dict(plan)
    by_id = Dict{String,Experiment}()
    for (id,runs) in cal
        haskey(expected,id) || throw(ArgumentError("unplanned unit"))
        for d in runs
            key = label(d.id)
            key in expected[id] || throw(ArgumentError("visit not scheduled on this unit"))
            length(d) == n || throw(ArgumentError("observed length differs from plan"))
            by_id[key] = d
        end
    end

    data = [d for (_,runs) in train for d in runs]
    groups = [id for (id,runs) in train for _ in runs]
    selection = compare_direct(candidates,data;groups,horizon,preprocess,margin,scales,limit)
    isnothing(selection.model) && throw(ArgumentError("no successful training fit"))
    n >= selection.model.warmup + selection.horizon ||
        throw(ArgumentError("no eligible planned target"))

    run_scores = fill(Inf,m,length(plan))
    visits = NamedTuple{(:unit,:acquisition,:status,:score),
                        Tuple{String,String,Symbol,Union{Missing,Float64}}}[]
    for (i,(id,keys)) in enumerate(plan), (j,key) in enumerate(keys)
        if haskey(by_id,key)
            score = RunBands.score(selection,by_id[key])
            run_scores[j,i] = score
            status = isfinite(score) ? :ok : :failed
            push!(visits,(unit=id,acquisition=key,status=status,score=score))
        else
            push!(visits,(unit=id,acquisition=key,status=:missing,score=missing))
        end
    end
    scores = vec(maximum(run_scores;dims=1))
    rank = ceil(Int,(length(plan)+1)*level)
    radius = rank > length(plan) ? Inf : sort(scores)[rank]
    widths = radius .* selection.scales
    issued = all(isfinite,widths)
    reason = rank > length(plan) ? :insufficient_units :
             !isfinite(radius) ? :insufficient_finite_scores :
             !issued ? :width_overflow : :ok
    band = issued ? (;selection,level,rank,run_scores,scores,radius,widths,ids,n,m,
                       unit_ids,calibration_ids) : nothing
    (;issued,reason,band,visits,calibration_ids,scores,rank,level,pilot)
end

function fresh(b,unit)
    id,runs = unpack(unit)
    id in b.unit_ids && throw(ArgumentError("unit already used"))
    ids = check_runs([id=>runs])
    any(in(b.ids),ids) && throw(ArgumentError("acquisition already used"))
    check_shape(runs,b.m,b.n)
    id,runs
end

"""Count any failed acquisition as a miss for the entire fresh unit."""
function assess(b,unit)
    id,runs = fresh(b,unit)
    scores = [RunBands.score(b.selection,d) for d in runs]
    s = maximum(scores)
    (;id,scores,score=s,covered=s <= b.radius,failed=!isfinite(s))
end

"""Bounds for one origin in one member of a fresh unit's planned set."""
function interval(b,unit;acquisition,origin)
    _,runs = fresh(b,unit)
    RunBands.interval(b,runs[acquisition];origin)
end
end
