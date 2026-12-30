# Run from the package root with julia --project=. examples/issued_forecasts.jl
module IssuedForecasts
using NonlinearIdentification
using LinearAlgebra: norm

# One input, one output, consecutive ticks, no resets. Inputs are the
# values available at each decision, never backfilled after a late packet.
function issue(m::DirectModel, y, input; age=0, limit=Inf)
    age isa Integer && !(age isa Bool) && 0 <= age < length(input) ||
        throw(ArgumentError("invalid common measurement delay"))
    length(y) == length(input) || throw(DimensionMismatch("one row per tick"))
    length(y) >= m.warmup + m.horizon || throw(ArgumentError("no eligible target"))
    map(m.warmup:length(input)-m.horizon) do o
        available = max(0,o-age)
        point = forecast(m, view(y,1:available), view(input,1:o);
                         output_age=o-available, limit)
        (; point.origin, point.target, point.status, point.reason,
           prediction=only(point.values))
    end
end

# Reconcile the complete roster before reading any target. The issued
# error summary is conditional on availability. A failure invalidates it.
function reconcile(m, rows, y)
    expected = m.warmup:length(y)-m.horizon
    length(rows) == length(expected) && !isempty(rows) ||
        throw(ArgumentError("incomplete decision roster"))
    for (o,row) in zip(expected,rows)
        row.origin == o && row.target == o + m.horizon ||
            throw(ArgumentError("misaligned decision"))
        row.status in (:ok,:unavailable,:diverged) &&
            (row.status === :ok) == isfinite(row.prediction) ||
            throw(ArgumentError("inconsistent decision status"))
    end
    issued = filter(r -> r.status === :ok,rows)
    unavailable = [r.target for r in rows if r.status === :unavailable]
    failed = [r.target for r in rows if r.status === :diverged]
    errors = [Float64(r.prediction) - Float64(y[r.target]) for r in issued]
    rmse = !isempty(failed) || !all(isfinite,errors) ? Inf :
           isempty(errors) ? missing : norm(errors)/sqrt(length(errors))
    (; planned=length(rows), issued=length(issued), unavailable, failed, rmse)
end

function demo()
    u = [1.,2.,-1.,3.,2.,-2.,4.,0.,1.,-1.,2.,0.]
    clean = [0.;0.;2u[1:end-2]]
    training = Experiment(clean,u,0.25;id="development")
    m = fitdirect(NARX([U(1)]),training;horizon=2)
    y = copy(clean)
    y[7] += 12
    t = collect(0.:0.25:2.75)
    receipt = copy(t)
    receipt[7] += 0.375
    input = align_input(t,t,u;received_at=receipt,max_age=0.125).values
    rows = issue(m,y,input)
    summary = reconcile(m,rows,y)
    # A legitimate but different question asks for within-fragment scores.
    pieces = split_gaps(y,input,0.25;timestamps=t,min_samples=3,id="check")
    fragments = scorecard(m,pieces.records)
    (; m, y, input, rows, summary, fragments)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    result = IssuedForecasts.demo()
    foreach(println,result.rows)
    println(result.summary)
    println("Targets within uninterrupted fragments: ",sum(r.n for r in result.fragments))
end
