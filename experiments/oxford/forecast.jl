"""Prospective logger-clock predictions. No file or network access."""
module CellForecast
using NonlinearIdentification

const LEADS = (1,5)
const METHODS = (:hold,:secant,:profile,:affine,:quadratic)

function grid_record(id, time, current, voltage, step; training::Bool)
    n = length(time)
    n == length(current) == length(step) || throw(DimensionMismatch("logger columns"))
    all(isfinite,time) && abs(first(time)) <= 1e-6 && all(x -> 0 < x <= 0.2,diff(time)) ||
        throw(ArgumentError("clock"))
    j = findfirst(==(17),step)
    !isnothing(j) && all(==(16),step[1:j-1]) && all(==(17),step[j:end]) ||
        throw(ArgumentError("step sequence"))
    45 <= time[j] <= 65 && 29 <= time[end]-time[j] <= 31 || throw(ArgumentError("pulse clock"))
    all(x -> abs(x) <= 120,current) && all(x -> abs(x+68) <= 2,current[j:end]) ||
        throw(ArgumentError("current sign or scale"))
    # The reader must remove the training pulse response before transfer.
    stop = training ? j-1 : n
    length(voltage) == stop || throw(DimensionMismatch("response boundary"))
    all(y -> 0 < y < 6,voltage) || throw(ArgumentError("voltage scale"))
    ticks = [k/5 for k in 1:ceil(Int,5*time[end]) if
             k/5 <= time[end] && (!training || k/5 < time[j])]
    a = align_input(ticks,time,current;received_at=time,max_age=0.2)
    all(==(:ok),a.status) || throw(ArgumentError("stale current"))
    source = Int.(a.source)
    all(i -> i <= stop, source) || error("response leakage")
    source == searchsortedlast.(Ref(time),ticks) || error("clock disagreement")
    d = Experiment(voltage[source], Float64.(a.values), 0.2; id,
                   timestamps=ticks, atol=1e-12, unames=["current"], uunits=["A"],
                   ynames=["voltage"], yunits=["V"], availability=:measured)
    (;d, source, times=time[source], age=Float64.(a.age), pulse=step[source].==17, training)
end

function estimate(records)
    !isempty(records) && all(r -> r.training && !any(r.pulse), records) ||
        throw(ArgumentError("training drives only"))
    ds = getproperty.(records,:d)
    length(unique(d.id for d in ds)) == length(ds) || throw(ArgumentError("duplicate training ID"))
    base = Term[constant(),Y(1),Y(2),Y(6),U(1),U(2),U(6)]
    extra = Term[U(1)^2,U(1)*Y(1),U(1)*U(2)]
    models = Dict((h,name) => fitdirect(NARX(terms),ds;horizon=h)
                  for h in LEADS for (name,terms) in ((:affine,base),(:quadratic,[base;extra])))
    for model in values(models)
        eq = only(model.model.equations)
        eq.rank == length(eq.terms) || error("rank loss")
        all(isfinite,eq.coefficients) || error("invalid coefficients")
    end
    n = minimum(length,ds)
    profile = [sum(d.y[1,k] for d in ds)/length(ds) for k in 1:n]
    (;models, profile, ids=getproperty.(ds,:id))
end

function trajectories(fit,r; report=false)
    d = r.d
    !r.training && !(d.id in fit.ids) || throw(ArgumentError("independent test record required"))
    y = vec(d.y)
    ref(k) = fit.profile[min(k,end)]
    targets = 11:length(d)
    out = Dict{Tuple{Int,Symbol},Vector{Float64}}()
    for h in LEADS
        origins = targets .- h
        out[h,:hold] = y[origins]
        out[h,:secant] = [y[o]+h*(y[o]-y[o-5])/5 for o in origins]
        out[h,:profile] = [y[k-h]+(ref(k)-ref(k-h)) for k in targets]
        for name in (:affine,:quadratic)
            p = predict(fit.models[h,name],d)
            out[h,name] = [p.valid[k] ? p.values[1,k] : NaN for k in targets]
        end
    end
    out[0,:hold] = fill(y[6],length(targets))
    failures = Dict{Symbol,Union{Nothing,Int}}(:hold=>nothing)
    causes = Dict(:hold=>:none)
    baseline = [y[6]+(ref(k)-ref(6)) for k in 7:length(d)]
    bad = findfirst(x -> !(0 < x < 6),baseline)
    failures[:profile] = isnothing(bad) ? nothing : 6+bad
    causes[:profile] = isnothing(bad) ? :none : isfinite(baseline[bad]) ? :outside : :nonfinite
    if !isnothing(bad)
        baseline[bad+1:end] .= NaN
    end
    out[0,:profile] = baseline[5:end]
    for name in (:affine,:quadratic)
        m = fit.models[1,name].model
        m.warmup == 6 || error("unexpected initialization")
        p = simulate(m,d.u;history=prefix(d,6))
        failed = findfirst(k -> !p.valid[k] || !(0 < p.values[1,k] < 6),7:length(d))
        failures[name] = isnothing(failed) ? nothing : 6+failed
        boundary = isnothing(failed) ? length(d)+1 : 6+failed
        causes[name] = isnothing(failed) ? :none :
                       p.valid[boundary] && isfinite(p.values[1,boundary]) ? :outside : :nonfinite
        out[0,name] = [k <= boundary && p.valid[k] ? p.values[1,k] : NaN for k in targets]
    end
    report ? (;paths=out,replay_first=failures, replay_cause=causes) : out
end
end
