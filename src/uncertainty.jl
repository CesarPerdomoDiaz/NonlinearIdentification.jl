# Relabel repeated draws without mutating or joining the original trajectories.
_replica(d,i) = Experiment(d.y,d.u,d.Ts,string(i),d.ynames,d.unames,d.yunits,d.uunits,
                           d.availability,d.timestamps,d.atol,d.origin)

"""
    selection_stability(candidates, trials; horizon, groups=nothing, draws=200,
                        seed=123, probe=nothing, level=0.9, kwargs...)

Resample independent groups of whole trials with replacement. Rerun grouped
[`compare_direct`](@ref), including any preprocessing, selection and final
refit, on each draw. Repeated copies share a validation fold to prevent
leakage and retain their multiplicity in its weight. Default groups are
trial IDs. Provide one group label per trial in a finite sequence. Without
labels, [`split_gaps`](@ref) fragments that share a source raise a warning.
Trial IDs, including the probe ID, must be distinct after trimming outer
whitespace. Never split serially dependent observations into independent rows.

Returns the fields `original`, `summary`, `replicates`, `spread`, `draws`,
`accepted`, `seed`, `level` and `group_order`. `original` is the comparison on
the supplied trials, `accepted` counts the draws with a chosen candidate and
`group_order` lists the group labels that the drawn indices refer to.
`summary` gives the frequency of each successful choice over **all** draws, with the candidate as `name` and its count as `selected`.
`replicates` records the group indices drawn, the probe forecasts as `values` and any rejection or failure.
For each draw, `selected_warnings` records estimator warnings across the
chosen candidate's folds. `refit_warnings` records warnings on the pooled
refit. Empty vectors can also mean there was no selection or no returned
model. Check `status` alongside them. A retained support still counts in
the original denominator, even after a numerical stop.
An optional separate `probe` record supplies one fixed history. `spread`
contains central empirical quantiles of successful forecasts, conditional
on acceptance. An entry has the fields `output`, `unit`, `n`, `lower`,
`median` and `upper`. These diagnose sensitivity of the estimated mean to the
training sample. They are neither calibrated confidence intervals after
selection nor prediction intervals for future measurements.
"""
function selection_stability(candidates::NamedTuple,trials;horizon,groups=nothing,
                             draws::Integer=200,seed::Integer=123,probe=nothing,
                             level::Real=0.9,kwargs...)
    _check_draws(draws,seed,2)
    tail = _bootstrap_tail(level)
    ds = _records(trials)
    ids = [strip(d.id) for d in ds]
    allunique(ids) || throw(ArgumentError("trial IDs must remain unique after trimming whitespace"))
    labels = isnothing(groups) ? [d.id for d in ds] :
             collect(_fold_sequence(groups,"group labels",(d.id for d in ds)))
    partitions = _fold_indices(ds,:grouped,isnothing(groups) ? nothing : labels,nothing)
    n = length(partitions)
    original = compare_direct(candidates,ds;horizon,groups=labels,split=:grouped,kwargs...)
    if !isnothing(probe)
        probe isa Experiment || throw(ArgumentError("expected an Experiment probe"))
        _checklayout(first(ds),probe)
        strip(probe.id) in ids && throw(ArgumentError("use a distinct probe trial"))
        _warn_fragments(intersect(_lineage(probe),_all_sources(ds)),
            "The probe must be independent of the trials, or its spread says nothing about a new run.")
        length(probe) >= original.warmup || throw(ArgumentError("probe history too short"))
    end
    rng = Random.Xoshiro(seed)
    replicates = map(1:Int(draws)) do draw
        sample = rand(rng,1:n,n)
        distinct = unique(sample)
        chosen,status,values = nothing,:insufficient_groups,Float64[]
        selected_warnings,refit_warnings = Symbol[],Symbol[]
        if length(distinct)>1
            copies = [count(==(j),sample) for j in distinct]
            members = [(j,i) for j in sample for i in partitions[j].validation]
            data = [_replica(ds[i],k) for (k,(_,i)) in enumerate(members)]
            r = _compare_direct(candidates,data,copies;horizon,groups=first.(members),
                                split=:grouped,kwargs...,scales=original.scales)
            if !isnothing(r.chosen)
                selected_warnings = r.history[r.chosen].estimator_warnings
                refit_warnings = r.refit_warnings
            end
            if isnothing(r.model)
                status = isnothing(r.refit_failure) ? :rejected : :refit_failed
            else
                chosen,status = r.chosen,:ok
                if !isnothing(probe)
                    pt = forecast(r.model,probe;limit=r.limit)
                    status = pt.status == :ok ? :ok : :probe_failed
                    status == :ok && (values = Float64.(pt.values))
                end
            end
        end
        (;draw,sample,chosen,status,values,selected_warnings,refit_warnings)
    end
    summary = map(collect(keys(candidates))) do name
        selected = count(r -> r.chosen === name,replicates)
        (;name,selected,frequency=selected/draws)
    end
    accepted = count(r -> !isnothing(r.chosen),replicates)
    valid = filter(r -> !isempty(r.values),replicates)
    spread = if !isnothing(probe) && length(valid) >= 2
        map(eachindex(probe.ynames)) do j
            v = sort([r.values[j] for r in valid])
            (;output=probe.ynames[j],unit=probe.yunits[j],n=length(v),
              lower=_empirical_quantile(v,tail),median=_empirical_quantile(v,0.5),
              upper=_empirical_quantile(v,1-tail))
        end
    end
    Report(:selection_stability, (; original,summary,replicates,spread,draws,accepted,seed,level,group_order=unique(labels)))
end
