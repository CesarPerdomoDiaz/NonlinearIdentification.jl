# Relabel repeated draws without mutating or joining the original trajectories.
_replica(d, i) = Experiment(
    d.y, d.u, d.Ts, string(i), d.ynames, d.unames, d.yunits, d.uunits,
    d.availability, d.timestamps, d.atol, d.origin
)

"""
    selection_stability(candidates, records; horizon, groups=nothing, draws=200, seed=123, probe=nothing, level=0.9, kwargs...)

Would other recordings have led to the same choice? This repeats [`compare_direct`](@ref) on `draws` sets of recordings, drawn with replacement, and counts the winners.

# Keywords
- `groups`: one label for each recording. Recordings with the same label are drawn together.
- `probe`: a recording for which every chosen model makes a forecast. Their spread shows how much the forecast depends on the training data. It is no prediction interval.
- `level` is the central share for that spread, `seed` fixes the draws, and all other keywords go to [`compare_direct`](@ref).

# Result
The fields `original`, `summary`, `replicates`, `spread`, `draws`, `accepted`, `seed`, `level` and `group_order`. `summary` has the `name` of each candidate, how often it was `selected` and its `frequency`. `accepted`
counts the draws that led to a choice. `spread` has the fields `output`, `unit`, `n`, `lower`, `median` and `upper`. `replicates` holds every draw with its `status`, `values`, `selected_warnings` and `refit_warnings`.
"""
function selection_stability(
        candidates::NamedTuple, records; horizon, groups = nothing,
        draws::Integer = 200, seed::Integer = 123, probe = nothing,
        level::Real = 0.9, kwargs...
    )
    _check_draws(draws, seed, 2)
    tail = _bootstrap_tail(level)
    ds = _records(records)
    ids = [strip(d.id) for d in ds]
    allunique(ids) || throw(ArgumentError("record IDs must remain unique after trimming whitespace"))
    labels = isnothing(groups) ? [d.id for d in ds] :
        collect(_fold_sequence(groups, "group labels", (d.id for d in ds)))
    partitions = _fold_indices(ds, :grouped, isnothing(groups) ? nothing : labels, nothing)
    n = length(partitions)
    original = compare_direct(candidates, ds; horizon, groups = labels, split = :grouped, kwargs...)
    if !isnothing(probe)
        probe isa Experiment || throw(ArgumentError("expected an Experiment probe"))
        _checklayout(first(ds), probe)
        strip(probe.id) in ids && throw(ArgumentError("use a distinct probe record"))
        _warn_fragments(
            intersect(_lineage(probe), _all_sources(ds)),
            "The probe must be independent of the records, or its spread says nothing about a new run."
        )
        length(probe) >= original.warmup || throw(ArgumentError("probe history too short"))
    end
    rng = Random.Xoshiro(seed)
    replicates = map(1:Int(draws)) do draw
        sample = rand(rng, 1:n, n)
        distinct = unique(sample)
        chosen, status, values = nothing, :insufficient_groups, Float64[]
        selected_warnings, refit_warnings = Symbol[], Symbol[]
        if length(distinct) > 1
            copies = [count(==(j), sample) for j in distinct]
            members = [(j, i) for j in sample for i in partitions[j].validation]
            data = [_replica(ds[i], k) for (k, (_, i)) in enumerate(members)]
            r = _compare_direct(
                candidates, data, copies; horizon, groups = first.(members),
                split = :grouped, kwargs..., scales = original.scales
            )
            if !isnothing(r.chosen)
                selected_warnings = r.history[r.chosen].estimator_warnings
                refit_warnings = r.refit_warnings
            end
            if isnothing(r.model)
                status = isnothing(r.refit_failure) ? :rejected : :refit_failed
            else
                chosen, status = r.chosen, :ok
                if !isnothing(probe)
                    pt = forecast(r.model, probe; limit = r.limit)
                    status = pt.status == :ok ? :ok : :probe_failed
                    status == :ok && (values = Float64.(pt.values))
                end
            end
        end
        (; draw, sample, chosen, status, values, selected_warnings, refit_warnings)
    end
    summary = map(collect(keys(candidates))) do name
        selected = count(r -> r.chosen === name, replicates)
        (; name, selected, frequency = selected / draws)
    end
    accepted = count(r -> !isnothing(r.chosen), replicates)
    valid = filter(r -> !isempty(r.values), replicates)
    spread = if !isnothing(probe) && length(valid) >= 2
        map(eachindex(probe.ynames)) do j
            v = sort([r.values[j] for r in valid])
            (;
                output = probe.ynames[j], unit = probe.yunits[j], n = length(v),
                lower = _empirical_quantile(v, tail), median = _empirical_quantile(v, 0.5),
                upper = _empirical_quantile(v, 1 - tail),
            )
        end
    end
    return Report(:selection_stability, (; original, summary, replicates, spread, draws, accepted, seed, level, group_order = unique(labels)))
end
