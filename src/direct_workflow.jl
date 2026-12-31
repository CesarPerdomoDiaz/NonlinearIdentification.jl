function _assessment_label(x)
    x isa Union{AbstractString, Symbol, Integer} && !isempty(strip(string(x))) ||
        throw(ArgumentError("expected a nonempty string, symbol or integer group identifier"))
    return String(strip(string(x)))
end

# A gap audit stores parallel arrays. Sorting the records without sorting the
# metadata can silently move a reserved run into training. Match the source
# rows encoded by split_gaps before consulting any group label.
function _assessment_ranges(ds, ranges)
    ranges isa AbstractVector || throw(ArgumentError("expected a vector of source ranges"))
    length(ranges) == length(ds) || throw(DimensionMismatch("one source range per fragment required"))
    previous = 0
    for (d, r) in zip(ds, ranges)
        r isa AbstractUnitRange{<:Integer} && first(r) > previous &&
            length(r) == length(d) && endswith(d.id, "[$(first(r))-$(last(r))]") ||
            throw(ArgumentError("fragment $(d.id) does not match the ordered, disjoint split_gaps ranges"))
        previous = last(r)
    end
    return
end

# Check the original assignment even when an explicit grouping would
# otherwise bypass the run labels. Older audits have no such snapshot.
function _assessment_runs(ds, runs, source)
    runs isa Union{AbstractVector, Tuple} && source isa AbstractVector ||
        throw(ArgumentError("keep the split_gaps run metadata intact"))
    length(ds) == length(runs) == length(source) ||
        throw(DimensionMismatch("one source run per fragment required"))
    for (d, g, s) in zip(ds, runs, source)
        s isa NamedTuple && isequal(get(s, :record, nothing), d.id) &&
            _assessment_label(get(s, :run, nothing)) == _assessment_label(g) ||
            throw(ArgumentError("fragment $(d.id) no longer matches its imported run"))
    end
    return
end

"""
    assess_direct(candidates::NamedTuple, records; holdout, horizon, groups=nothing,
                  split=:grouped, cutoffs=nothing, preprocess=:standardize,
                  scales=nothing, numerical_stop=:retain, kwargs...)

Choose a direct model with [`compare_direct`](@ref) and test it on recordings that took no part in the choice. `records` can be a vector of recordings or the complete result of
[`split_gaps`](@ref), which brings the labels of its runs along.

# Keywords
- `holdout`: the group, or several, to keep for the test. `groups`: one label for each recording, by default its `id`.
- `preprocess=:standardize` is the default here, while [`compare_direct`](@ref) and [`fitdirect`](@ref) use `preprocess=:none`. Terms and coefficients then belong to channels with their mean subtracted, so the square of an input is
  no longer the square of its physical value. Offer `constant()`, `U(1)` and `U(1)^2` together, or use `preprocess=:none`.
- `numerical_stop=:withhold` refuses a model whose selection ended early for numerical reasons.
- `split`, `cutoffs`, `scales` and all other keywords go to [`compare_direct`](@ref).

# Result
- `status`: `:scored`, or why there is no score: `:not_selected`, `:refit_failed`, `:numerical_stop`. With `:forecast_failed` a forecast broke off, and its row says so.
- `scores`: the [`scorecard`](@ref) of the held-out recordings, or `nothing`.
- `comparison`: the complete [`compare_direct`](@ref) result with the model in `comparison.model`.
- `partition`: for each record its `group` and whether it was `held_out`.

A test counts once. If you change anything after you have seen the scores, the held-out recordings have become training data.

```julia
candidates = (memory=NARX([Y(1)]), driven=NARX([constant(), U(1)]))
result = assess_direct(candidates, runs; horizon=2, groups=["A", "A", "B", "B", "C"], holdout="C")
```
"""
function assess_direct(
        candidates::NamedTuple, records; holdout, horizon,
        groups = nothing, split::Symbol = :grouped,
        cutoffs = nothing, preprocess = :standardize, scales = nothing,
        numerical_stop = :retain, kwargs...
    )
    numerical_stop in (:retain, :withhold) ||
        throw(ArgumentError("choose numerical_stop=:retain or :withhold"))
    audit = records isa Union{NamedTuple, Report} && hasproperty(records, :records) && hasproperty(records, :ranges)
    ds = _records(audit ? records.records : records)
    audit && _assessment_ranges(ds, records.ranges)
    runs = audit ? get(records, :groups, nothing) : nothing
    audit && hasproperty(records, :source_runs) && _assessment_runs(ds, runs, records.source_runs)
    if audit && isnothing(groups)
        isnothing(runs) && throw(ArgumentError("provide groups for the retained fragments or import with runs"))
        groups = runs
    end
    ids = [_assessment_label(d.id) for d in ds]
    allunique(ids) || throw(ArgumentError("record IDs must be unique after trimming whitespace"))
    labels = if isnothing(groups)
        _warn_fragments(
            _shared_sources(ds),
            "Without groups the same run can enter development and holdout. Pass the complete split_gaps result or one group label per record."
        )
        ids
    else
        groups isa Union{AbstractVector, Tuple} ||
            throw(ArgumentError("provide a vector or tuple of group labels"))
        length(groups) == length(ds) || throw(DimensionMismatch("one group per record required"))
        [_assessment_label(x) for x in groups]
    end
    if !isnothing(runs) && groups !== runs
        length(runs) == length(ds) || throw(DimensionMismatch("one run per fragment required"))
        mapping = Dict{String, String}()
        for (run, label) in zip(runs, labels)
            get!(mapping, _assessment_label(run), label) == label ||
                throw(ArgumentError("fragments of one run cannot belong to different groups"))
        end
    end
    requested = holdout isa Union{AbstractVector, Tuple} ? holdout : (holdout,)
    reserved = [_assessment_label(x) for x in requested]
    !isempty(reserved) && allunique(reserved) && issubset(reserved, labels) ||
        throw(ArgumentError("reserve one or more distinct group identifiers present in the records"))
    hold = Set(reserved)
    mask = [g in hold for g in labels]
    all(mask) && throw(ArgumentError("holdout leaves no development records"))
    partition = [(; record = d.id, group = g, held_out = b) for (d, g, b) in zip(ds, labels, mask)]
    inner = split === :grouped ? labels[.!mask] : nothing
    comparison = compare_direct(
        candidates, ds[.!mask]; horizon, groups = inner,
        split, cutoffs, preprocess, scales, kwargs...
    )
    if isnothing(comparison.model)
        status = isnothing(comparison.chosen) ? :not_selected : :refit_failed
        return Report(:assess_direct, (; status, partition, comparison, scores = nothing))
    end
    if numerical_stop === :withhold
        selected = comparison.history[comparison.chosen]
        if :numerical_failure in selected.estimator_warnings ||
                :numerical_failure in comparison.refit_warnings
            return Report(:assess_direct, (; status = :numerical_stop, partition, comparison, scores = nothing))
        end
    end
    scores = scorecard(comparison.chosen => comparison.model, ds[mask]; limit = comparison.limit)
    status = all(r -> r.status === :ok && isfinite(r.rmse), scores) ? :scored : :forecast_failed
    return Report(:assess_direct, (; status, partition, comparison, scores))
end
