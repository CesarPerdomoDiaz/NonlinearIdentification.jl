"""Independent Oxford trajectory arithmetic. No fitting, parsing, file access or model calls."""
module OxfordScoring

export score_run, score_panel, write_panel

const ROLLING = (:hold, :secant, :profile, :affine, :quadratic)
const REPLAY = (:hold, :profile, :affine, :quadratic)
const PHASES = (:drive, :transition, :sustained, :pulse, :all)
const PATHS = [(h, m) for h in (1, 5, 0) for m in (h == 0 ? REPLAY : ROLLING)]
const START = 11
const ALL_OFFSETS = -1
offsets(h) = ALL_OFFSETS:(h - 1)  # replay only has the aggregate

function prepare(entry)
    (; cell, run, r) = entry
    bundled = hasproperty(entry, :report)
    if bundled
        (hasproperty(entry, :paths) || hasproperty(entry, :replay_first)) &&
            throw(ArgumentError("provide either a report or separate trajectory fields"))
        report = entry.report
        report isa NamedTuple && hasproperty(report, :paths) && hasproperty(report, :replay_first) ||
            throw(ArgumentError("expected a trajectories report"))
    else
        report = entry
    end
    paths = report.paths
    first_bad = get(report, :replay_first, nothing)
    paths isa AbstractDict && first_bad isa AbstractDict ||
        throw(ArgumentError("expected trajectory and replay dictionaries"))
    Set(keys(first_bad)) == Set(REPLAY) ||
        throw(ArgumentError("report must include all four replay boundaries"))
    cell isa Integer && cell in 3:5 && run isa Integer && !(run isa Bool) && run in 1:5 ||
        throw(ArgumentError("explicit held-cell and repetition numbers required"))
    r.training === false || throw(ArgumentError("training records are ineligible"))
    id = "ID$(Int(cell))_$(Int(run))"
    r.d.id isa AbstractString && r.d.id == id ||
        throw(ArgumentError("record id does not match the held cell and repetition"))
    size(r.d.y, 1) == 1 || throw(DimensionMismatch("one voltage channel required"))
    y = vec(r.d.y)
    n = length(y)
    n >= START && all(a -> length(a) == n, (r.pulse, r.times, r.age, r.source)) ||
        throw(DimensionMismatch("tick metadata"))
    all(v -> 0 < v < 6, y) || throw(ArgumentError("invalid measured voltage"))
    eltype(r.pulse) <: Bool && issorted(r.pulse) && !r.pulse[6] && last(r.pulse) ||
        throw(ArgumentError("need a drive followed by one pulse"))
    all(isfinite, r.times) && issorted(r.times) && issorted(r.source) &&
        all(a -> 0 <= a <= 0.2, r.age) || throw(ArgumentError("invalid tick metadata"))
    Set(keys(paths)) == Set(PATHS) || throw(ArgumentError("incorrect trajectory keys"))
    for key in PATHS
        v = paths[key]
        v isa AbstractVector{<:Real} && axes(v, 1) == Base.OneTo(n-10) ||
            throw(DimensionMismatch("trajectories must cover exactly ticks 11:N"))
    end
    for m in REPLAY
        check_stop(first_bad[m], m, paths[0,m], n)
    end
    (; cell=Int(cell), run=Int(run), id, n, y, pulse=r.pulse, times=r.times, age=r.age,
       paths, first_bad)
end

# Verify the absolute stop before grouping. Ticks 7–10 precede every scored vector.
invalid(v) = !(0 < v < 6)
function check_stop(supplied, m, values, n)
    index = findfirst(invalid, values)
    if isnothing(supplied)
        isnothing(index) || throw(ArgumentError("unexpected replay failure"))
        return
    end
    supplied isa Integer && 7 <= supplied <= n || throw(ArgumentError("invalid replay failure tick"))
    m === :hold && throw(ArgumentError("anchor hold cannot have a replay stop"))
    index == max(START, supplied)-10 || throw(ArgumentError("inconsistent replay failure tick"))
    all(isnan, view(values, max(1,supplied-9):length(values))) ||
        throw(ArgumentError("reported replay stop requires a masked suffix"))
end

# Keep errors only until the pooled statistics for this group are computed.
mutable struct Bucket
    errors::Vector{Float64}
    nonfinite::Int
    outside::Int
    stopped::Int
    dtmin::Float64
    dtmax::Float64
    amin::Float64
    amax::Float64
end
Bucket() = Bucket(Float64[], 0, 0, 0, Inf, -Inf, Inf, -Inf)

function add!(b, code, error, dt, age)
    if code === :ok
        push!(b.errors, error)
    elseif code === :nonfinite
        b.nonfinite += 1
    elseif code === :outside
        b.outside += 1
    else
        b.stopped += 1
    end
    b.dtmin = min(b.dtmin, dt)
    b.dtmax = max(b.dtmax, dt)
    b.amin = min(b.amin, age)
    b.amax = max(b.amax, age)
end

# Type 7 at p=99/100. The zero-based position is exactly (n-1)*99/100.
function p99_absolute(errors)
    a = sort!(abs.(errors))
    j, rem = divrem(99 * (length(a)-1), 100)
    iszero(rem) ? a[j+1] : a[j+1] + (rem/100) * (a[j+2] - a[j+1])
end

function finish(b, h)
    e = b.errors
    valid = length(e)
    failed = b.nonfinite + b.outside + b.stopped
    n = valid + failed
    penalty = iszero(n) ? missing : Inf
    ok = n > 0 && failed == 0
    (; n, valid, failed, nonfinite=b.nonfinite, outside=b.outside, stopped=b.stopped,
       rmse=ok ? sqrt(sum(abs2, e) / n) : penalty,
       bias=ok ? sum(e) / n : missing,
       p99=ok ? p99_absolute(e) : penalty,
       maxabs=ok ? maximum(abs, e) : penalty,
       valid_min=isempty(e) ? missing : minimum(e),
       valid_max=isempty(e) ? missing : maximum(e),
       valid_minabs=isempty(e) ? missing : minimum(abs, e),
       valid_maxabs=isempty(e) ? missing : maximum(abs, e),
       age_min=n == 0 ? missing : b.amin, age_max=n == 0 ? missing : b.amax,
       lead_min=n == 0 || h == 0 ? missing : b.dtmin,
       lead_max=n == 0 || h == 0 ? missing : b.dtmax)
end

function accumulate_path!(bins, failures, d, h, method)
    values = d.paths[h, method]
    boundary = h == 0 ? d.first_bad[method] : nothing
    stop = isnothing(boundary) ? d.n+1 : Int(boundary)
    evidence = h > 0 ? :rolling : isnothing(boundary) ? :complete : :exact
    first_scored = last_scored = nothing
    first_code = :none
    nonfinite_ticks, outside_ticks = Int[], Int[]
    stopped_from = nothing
    failed = 0
    for k in START:d.n
        # The replay phase uses the recursive one-tick edge for all four paths.
        o = k - (h == 0 ? 1 : h)
        offset = h == 0 ? ALL_OFFSETS : mod(o-6, h)
        phase = !d.pulse[k] ? :drive : !d.pulse[o] ? :transition : :sustained
        phases = phase === :drive ? (:drive, :all) : (phase, :pulse, :all)
        v = values[k-10]
        code = k > stop ? :stopped : !isfinite(v) ? :nonfinite : invalid(v) ? :outside : :ok
        err = code === :ok ? Float64(v) - Float64(d.y[k]) : 0.0
        if code !== :ok
            code === :nonfinite && push!(nonfinite_ticks, k)
            code === :outside && push!(outside_ticks, k)
            code === :stopped && isnothing(stopped_from) && (stopped_from = k)
            if isnothing(first_scored)
                first_scored, first_code = k, code
            end
            last_scored = k
            failed += 1
        end
        dt = d.times[k] - d.times[o]
        for ph in phases
            add!(bins[ph, ALL_OFFSETS], code, err, dt, d.age[k])
            h > 0 && add!(bins[ph, offset], code, err, dt, d.age[k])
        end
    end
    if !isnothing(failures)
        first_failure = h > 0 ? first_scored : evidence === :exact ? stop : nothing
        push!(failures, (; d.cell, d.run, d.id, h, method, evidence, first_failure,
                           first_scored, last_scored, first_code, failed,
                           nonfinite_ticks, outside_ticks, stopped_from))
    end
end

function group!(rows, failures, timing, group, scope, cell, run)
    push!(timing, (; scope, cell, run, ticks=sum(d.n for d in group),
                     age_min=minimum(minimum(d.age) for d in group),
                     age_max=maximum(maximum(d.age) for d in group)))
    for (h, method) in PATHS
        bins = Dict((phase, offset) => Bucket() for phase in PHASES for offset in offsets(h))
        for d in group
            accumulate_path!(bins, scope === :run ? failures : nothing, d, h, method)
        end
        for phase in PHASES, offset in offsets(h)
            stats = finish(bins[phase, offset], h)
            push!(rows, (; scope, cell, run, h, method, phase, offset, stats...))
        end
    end
end

function decide(rows)
    primary = Dict((a.cell, a.method) => a for a in rows if a.scope === :cell &&
                   a.h == 5 && a.phase === :pulse && a.offset == ALL_OFFSETS)
    comparisons = NamedTuple[]
    for cell in 3:5, method in (:hold, :secant, :profile, :affine)
        q, b = primary[cell, :quadratic], primary[cell, method]
        complete = q.n == b.n && q.n > 0 && q.failed == b.failed == 0
        rmse_win = complete && q.rmse < b.rmse
        tail_ok = complete && q.p99 <= b.p99
        push!(comparisons, (; cell, method, complete, rmse_win, tail_ok, win=rmse_win && tail_ok))
    end
    cells = map(3:5) do cell
        checks = filter(c -> c.cell == cell, comparisons)
        rolling = filter(a -> a.scope === :cell && a.cell == cell && a.h > 0 &&
                             a.phase === :all && a.offset == ALL_OFFSETS, rows)
        missed = sum(a.failed for a in rolling)
        outside = sum(a.outside for a in rolling)
        primary_pass = all(c -> c.win, checks)
        (; cell, n=primary[cell, :quadratic].n, complete=all(c -> c.complete, checks),
           primary_pass, missed, outside, pass=primary_pass && missed == 0)
    end
    primary_complete = all(c -> c.complete, cells)
    primary_pass = all(c -> c.primary_pass, cells)
    missed = sum(c.missed for c in cells)
    outside = sum(c.outside for c in cells)
    pass = primary_pass && missed == 0
    status = missed > 0 ? :rolling_miss : pass ? :pass : :no_win
    (; status, pass, primary_complete, primary_pass, missed, outside, cells, comparisons)
end

function summarize(records, panel)
    rows, failures, timing = NamedTuple[], NamedTuple[], NamedTuple[]
    for d in records
        group!(rows, failures, timing, (d,), :run, d.cell, d.run)
    end
    if panel
        for cell in 3:5
            group!(rows, failures, timing, filter(d -> d.cell == cell, records), :cell, cell, 0)
        end
        group!(rows, failures, timing, records, :pooled, 0, 0)
    end
    (; rows, timing, failures, replay_complete=true, decision=panel ? decide(rows) : nothing)
end

"""Score the named tuple from trajectories(fit, r; report=true). No decision."""
function score_run(r, report::NamedTuple; cell, run)
    summarize([prepare((; cell, run, r, report))], false)
end

"""Separate paths require the complete replay_first dictionary."""
function score_run(r, paths::AbstractDict; cell, run, replay_first=nothing)
    summarize([prepare((; cell, run, r, paths, replay_first))], false)
end

"""
    score_panel(entries)

Require one entry per (cell, run) in 3:5 × 1:5. Each entry supplies cell, run,
r and report = trajectories(fit,r; report=true), or separate paths and replay_first.
Returns only aggregate tables, failure locations and the numerical forecast gate.
"""
function score_panel(entries)
    records = [prepare(x) for x in entries]
    length(records) == 15 && allunique((d.cell, d.run) for d in records) &&
        allunique(d.id for d in records) || throw(ArgumentError("need 15 distinct held runs"))
    sort!(records; by=d -> (d.cell, d.run))
    summarize(records, true)
end

const TSV_FIELDS = (
    :scope, :cell, :run, :id, :h, :method, :phase, :offset,
    :n, :valid, :failed, :nonfinite, :outside, :stopped,
    :rmse, :bias, :p99, :maxabs, :valid_min, :valid_max, :valid_minabs, :valid_maxabs,
    :age_min, :age_max, :lead_min, :lead_max, :ticks, :tick_age_min, :tick_age_max,
    :evidence, :first_failure, :first_scored, :last_scored, :first_code,
    :nonfinite_ticks, :outside_ticks, :stopped_from,
    :comparison_complete, :rmse_win, :tail_ok, :win,
    :cell_missed, :cell_pass, :panel_missed, :panel_pass, :panel_status)

function tsv_line(io, fields)
    length(fields) == length(TSV_FIELDS) || error("TSV width mismatch")
    for (i, v) in enumerate(fields)
        i == 1 || print(io, '\t')
        (isnothing(v) || ismissing(v)) && continue
        print(io, v isa Bool ? Int(v) : v)
    end
    print(io, '\n')
end

"""
    write_panel(io, panel)

Emit a scored panel as one TSV table. Use blank for an inapplicable field,
0/1 for Boolean flags, Inf for infinite loss and commas within tick lists.
"""
function write_panel(io::IO, panel)
    gate = panel.decision
    isnothing(gate) && throw(ArgumentError("write_panel requires a complete scored panel"))
    timing = Dict((a.cell, a.run) => a for a in panel.timing)
    paths = Dict((a.cell, a.run, a.h, a.method) => a for a in panel.failures)
    cells = Dict(a.cell => a for a in gate.cells)
    comparisons = Dict((a.cell, a.method) => a for a in gate.comparisons)
    tsv_line(io, TSV_FIELDS)
    for a in panel.rows
        t = timing[a.cell, a.run]
        f = a.scope === :run ? paths[a.cell, a.run, a.h, a.method] : nothing
        id = isnothing(f) ? nothing : f.id
        path_fields = if !isnothing(f) && a.phase === :all && a.offset == ALL_OFFSETS
            (f.evidence, f.first_failure, f.first_scored, f.last_scored, f.first_code,
             join(f.nonfinite_ticks, ","), join(f.outside_ticks, ","), f.stopped_from)
        else
            ntuple(_ -> nothing, 8)
        end
        comparison_fields = if a.scope === :cell && a.h == 5 && a.phase === :pulse &&
                               a.offset == ALL_OFFSETS && a.method !== :quadratic
            c = comparisons[a.cell, a.method]
            (c.complete, c.rmse_win, c.tail_ok, c.win)
        else
            ntuple(_ -> nothing, 4)
        end
        cell_fields = a.scope === :cell ? (cells[a.cell].missed, cells[a.cell].pass) :
                                         (nothing, nothing)
        tsv_line(io, (a.scope, a.cell, a.run, id, a.h, a.method, a.phase, a.offset,
                      a.n, a.valid, a.failed, a.nonfinite, a.outside, a.stopped,
                      a.rmse, a.bias, a.p99, a.maxabs, a.valid_min, a.valid_max,
                      a.valid_minabs, a.valid_maxabs, a.age_min, a.age_max, a.lead_min,
                      a.lead_max, t.ticks, t.age_min, t.age_max, path_fields...,
                      comparison_fields..., cell_fields..., gate.missed, gate.pass, gate.status))
    end
    nothing
end

end # module
