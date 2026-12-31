function _assessment_label(x)
    x isa Union{AbstractString,Symbol,Integer} && !isempty(strip(string(x))) ||
        throw(ArgumentError("expected a nonempty string, symbol or integer group identifier"))
    String(strip(string(x)))
end

# A gap audit stores parallel arrays. Sorting the records without sorting the
# metadata can silently move a reserved run into training. Match the source
# rows encoded by split_gaps before consulting any group label.
function _assessment_ranges(ds,ranges)
    ranges isa AbstractVector || throw(ArgumentError("expected a vector of source ranges"))
    length(ranges) == length(ds) || throw(DimensionMismatch("one source range per fragment required"))
    previous = 0
    for (d,r) in zip(ds,ranges)
        r isa AbstractUnitRange{<:Integer} && first(r) > previous &&
            length(r) == length(d) && endswith(d.id,"[$(first(r))-$(last(r))]") ||
            throw(ArgumentError("fragment $(d.id) does not match the ordered, disjoint split_gaps ranges"))
        previous = last(r)
    end
end

# Check the original assignment even when an explicit grouping would
# otherwise bypass the run labels. Older audits have no such snapshot.
function _assessment_runs(ds,runs,source)
    runs isa Union{AbstractVector,Tuple} && source isa AbstractVector ||
        throw(ArgumentError("keep the split_gaps run metadata intact"))
    length(ds) == length(runs) == length(source) ||
        throw(DimensionMismatch("one source run per fragment required"))
    for (d,g,s) in zip(ds,runs,source)
        s isa NamedTuple && isequal(get(s,:trial,nothing),d.id) &&
            _assessment_label(get(s,:run,nothing)) == _assessment_label(g) ||
            throw(ArgumentError("fragment $(d.id) no longer matches its imported run"))
    end
end

"""
    assess_direct(candidates::NamedTuple, trials; holdout, horizon, groups=nothing,
                  split=:grouped, cutoffs=nothing, preprocess=:standardize, scales=nothing,
                  numerical_stop=:retain, kwargs...)

Reserve complete records before selecting a direct forecast and scoring the
selected model in physical units. By default `holdout` names a trial ID or a
vector or tuple of IDs. To keep runs of a physical unit together, pass one
label per trial in `groups` and name the **groups** to reserve in `holdout`.
Compare labels as strings after trimming surrounding whitespace. Every requested label
must exist. Trial IDs must be unique even within one group.

For interrupted acquisitions pass the complete [`split_gaps`](@ref) result
as `trials`. With `runs` supplied at import, all fragments of a run share
its label by default. Explicit `groups` may pool runs of the same unit but
cannot split a run. Without `runs`, supply one group per retained fragment.
Keep the original fragment IDs, ranges, groups, source runs and row order
from `split_gaps`. Older audits without `source_runs` cannot be checked
for reordered run labels.
Passing only `trials.records` discards the original run labels and raises a
warning if fragments share a source.

[`compare_direct`](@ref) sees only the remaining development trials. Grouped
validation leaves out each development group in turn. Use
`split=:chronological` for one continuous development trial with `cutoffs`
given as a training end index or a strictly increasing vector of such indices.
The default fits fresh channel scaling inside each fold and during the final
development refit. This `preprocess=:standardize` differs from the default
of [`compare_direct`](@ref) and [`fitdirect`](@ref), which use raw channels.
Use `preprocess=:none` for raw regressors. For unlike
output units give `scales` as one positive number per output in channel
order. These fixed divisors affect model selection only. All other
keywords go to `compare_direct`, including `margin`, `max_loss` and `limit`.

Returns the fields `status`, `partition`, `comparison` and `scores`: the
outcome, the trial-to-group assignment with `held_out` for the assessed group, the complete `comparison`
(including `comparison.model`), and per-trial, per-output `scores` from
[`scorecard`](@ref). With `status=:not_selected` or `:refit_failed`, `scores`
is `nothing` and assessment was skipped. A `:forecast_failed` result keeps
all rows including failed ones. `:scored` requires all forecasts to complete
with finite RMSE. A row can have `status=:ok` but infinite RMSE if finite
predictions and measurements overflow during subtraction.
The loss ceiling governs selection only.

With `numerical_stop=:withhold`, a retained FROLS numerical failure in
any fold of the chosen candidate or in its refit returns
`status=:numerical_stop` and `scores=nothing` before predicting on
the holdout. The diagnostic model remains in `comparison`. No alternative
candidate is substituted. The default `:retain` scores the retained
support and preserves the warnings. Neither policy changes the ranking.

Declare groups, candidates, scales and thresholds before assessment. Distinct
identifiers cannot guarantee independent data. Once scored, a holdout used
to change the procedure is development data for subsequent studies.

```julia
using NonlinearIdentification
function trial(i)
    u = sin.((1:100) .* (0.13 + 0.01i))
    Experiment([0.0, 0.0, (3 .+ 2 .* u[1:end-2])...], u, 0.1; id=i, yunits="V")
end
candidates = (memory=NARX([Y(1)]), driven=NARX([constant(), U(1)]))
result = assess_direct(candidates, trial.(1:6); horizon=2,
                       groups=[:A,:A,:B,:B,:C,:C], holdout=:C)
result.comparison.chosen  # :driven
result.scores             # one row each for trials 5 and 6
```
"""
function assess_direct(candidates::NamedTuple, trials; holdout, horizon,
                       groups=nothing, split::Symbol=:grouped,
                       cutoffs=nothing, preprocess=:standardize, scales=nothing,
                       numerical_stop=:retain, kwargs...)
    numerical_stop in (:retain,:withhold) ||
        throw(ArgumentError("choose numerical_stop=:retain or :withhold"))
    audit = trials isa Union{NamedTuple,Report} && hasproperty(trials,:records) && hasproperty(trials,:ranges)
    ds = _records(audit ? trials.records : trials)
    audit && _assessment_ranges(ds,trials.ranges)
    runs = audit ? get(trials,:groups,nothing) : nothing
    audit && hasproperty(trials,:source_runs) && _assessment_runs(ds,runs,trials.source_runs)
    if audit && isnothing(groups)
        isnothing(runs) && throw(ArgumentError("provide groups for the retained fragments or import with runs"))
        groups = runs
    end
    ids = [_assessment_label(d.id) for d in ds]
    allunique(ids) || throw(ArgumentError("trial IDs must be unique after trimming whitespace"))
    labels = if isnothing(groups)
        _warn_fragments(_shared_sources(ds),
            "Without groups the same run can enter development and holdout. Pass the complete split_gaps result or one group label per record.")
        ids
    else
        groups isa Union{AbstractVector,Tuple} ||
            throw(ArgumentError("provide a vector or tuple of group labels"))
        length(groups) == length(ds) || throw(DimensionMismatch("one group per trial required"))
        [_assessment_label(x) for x in groups]
    end
    if !isnothing(runs) && groups !== runs
        length(runs) == length(ds) || throw(DimensionMismatch("one run per fragment required"))
        mapping = Dict{String,String}()
        for (run,label) in zip(runs,labels)
            get!(mapping,_assessment_label(run),label) == label ||
                throw(ArgumentError("fragments of one run cannot belong to different groups"))
        end
    end
    requested = holdout isa Union{AbstractVector,Tuple} ? holdout : (holdout,)
    reserved = [_assessment_label(x) for x in requested]
    !isempty(reserved) && allunique(reserved) && issubset(reserved, labels) ||
        throw(ArgumentError("reserve one or more distinct group identifiers present in the trials"))
    hold = Set(reserved)
    mask = [g in hold for g in labels]
    all(mask) && throw(ArgumentError("holdout leaves no development trials"))
    partition = [(; trial=d.id, group=g, held_out=b) for (d,g,b) in zip(ds,labels,mask)]
    inner = split === :grouped ? labels[.!mask] : nothing
    comparison = compare_direct(candidates, ds[.!mask]; horizon, groups=inner,
                                split, cutoffs, preprocess, scales, kwargs...)
    if isnothing(comparison.model)
        status = isnothing(comparison.chosen) ? :not_selected : :refit_failed
        return Report(:assess_direct, (; status, partition, comparison, scores=nothing))
    end
    if numerical_stop === :withhold
        selected = comparison.history[comparison.chosen]
        if :numerical_failure in selected.estimator_warnings ||
           :numerical_failure in comparison.refit_warnings
            return Report(:assess_direct, (; status=:numerical_stop, partition, comparison, scores=nothing))
        end
    end
    scores = scorecard(comparison.chosen => comparison.model, ds[mask]; limit=comparison.limit)
    status = all(r -> r.status === :ok && isfinite(r.rmse), scores) ? :scored : :forecast_failed
    Report(:assess_direct, (; status, partition, comparison, scores))
end
