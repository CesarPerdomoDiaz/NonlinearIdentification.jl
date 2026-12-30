# Run from the project root. Only previously exercised software fixtures are used.
if !isdefined(@__MODULE__, :FeedbackAssignment)
    include("feedback_assignment.jl")
end

module ClosedLoopWorkflow
using NonlinearIdentification, LinearAlgebra
import ..FeedbackAssignment as Fixture

# Fixed structural equation, deliberate omission, and instrument dictionary.
# All three discard exactly three targets at the start of EACH record.
const PLANT = NARX([Y(1), U(1), U(1)^2]; warmup=3)
const LINEAR = NARX([Y(1), U(1)]; warmup=3)
const IV = [U(1,2), U(2,2), U(3,2), U(1,2)^2, constant()]
const ZSPEC = NARX(IV; warmup=3)
const RTOL = 1e-10  # roundoff guard on these Float64 examples, no statistical meaning

function check_logs(logs, held, horizon)
    logs isa AbstractVector && !isempty(logs) || throw(ArgumentError("supply ordered logs"))
    horizon isa Integer && horizon >= 2 || throw(ArgumentError("horizon must be at least two"))
    owners = Dict{String,String}()
    d0 = first(logs).record
    for (; controller, run, record) in logs
        d = record
        all(s -> s isa String && !isempty(s) && strip(s) == s, (controller, run, d.id)) ||
            throw(ArgumentError("use nonempty, trimmed string identifiers"))
        get!(owners, run, controller) == controller ||
            throw(ArgumentError("run $run crosses controllers"))
        d isa Experiment{Float64} && length(d.ynames) == 1 &&
            d.unames == ["applied","reference"] && d.availability == [:measured,:measured] ||
            throw(ArgumentError("expected Float64 output and measured [applied, reference]"))
        d.Ts == d0.Ts && d.ynames == d0.ynames && d.yunits == d0.yunits &&
            d.uunits == d0.uunits || throw(ArgumentError("inconsistent clock, names or units"))
        length(d) - PLANT.warmup >= horizon || throw(ArgumentError("short record $(d.id)"))
    end
    allunique([x.record.id for x in logs]) || throw(ArgumentError("duplicate record ID"))
    groups = unique(x.controller for x in logs)
    held isa String && held in groups && length(groups) >= 3 ||
        throw(ArgumentError("name one outer controller and supply at least two others"))
end

function estimate(records; min_strength=0.)
    x = design_report(PLANT, records; rtol=RTOL)
    z = design_report(ZSPEC, records; rtol=RTOL)
    # This workflow requires all declared columns and residual degrees of freedom.
    x.full_rank && z.full_rank && z.rank < z.nrows ||
        throw(EstimationError(:unidentified, "inspect X and Z ranks and saturation"))
    using_iv(s) = fitiv(s, records; instruments=IV, rtol=RTOL, min_strength)
    iv, short = using_iv(PLANT), using_iv(LINEAR)
    iv.instrument_rank == z.nterms ||
        throw(EstimationError(:unidentified, "peak-scaled instrument rank lost"))
    ls = fit(PLANT, records, LeastSquares())
    linear = fit(LINEAR, records, LeastSquares())
    only(ls.equations).rank == x.nterms && only(linear.equations).rank == 2 ||
        throw(EstimationError(:unidentified, "raw LS rank lost, check engineering units"))
    models = (; ls, iv=iv.model, linear_ls=linear, linear_iv=short.model)
    (; models, x, z, iv, short)
end

function matrices(records)
    x, z = designmatrix(PLANT, records), designmatrix(ZSPEC, records)
    x.rows == z.rows || error("different regressor and instrument rows")
    x.X, z.X
end

# Train all columns jointly without a normal matrix. The constant in Z fits a mean.
function first_stage(records)
    X, Z = matrices(records)
    sx, sz = maximum(abs, X; dims=1), maximum(abs, Z; dims=1)
    all(>(0), sx) && all(>(0), sz) || throw(EstimationError(:unidentified, "zero column"))
    X ./= sx
    F = svd(Z ./ sz)
    length(F.S) == size(Z,2) && last(F.S) > RTOL * first(F.S) ||
        throw(EstimationError(:unidentified, "first stage is rank deficient"))
    (; sx, sz, center=sum(X; dims=1) ./ size(X,1), slopes=F \ X)
end

# The denominator measures error relative to a frozen training-mean prediction.
# Minimize R² over combinations v by maximizing ||E*v|| / ||B*v|| via thin SVD.
function relevance(stage, record)
    X, Z = matrices(record)
    X ./= stage.sx
    B = X .- stage.center
    E = X - (Z ./ stage.sz) * stage.slopes
    all(isfinite, B) && all(isfinite, E) || throw(EstimationError(:overflow, "rescale logs"))
    base = norm.(eachcol(B))
    by_term = [iszero(b) ? missing : 1 - (norm(e)/b)^2 for (b,e) in zip(base,eachcol(E))]
    F = svd(B)
    full = length(F.S) == size(B,2) && last(F.S) > RTOL * first(F.S)
    worst = full ? 1 - opnorm((E * F.V) ./ transpose(F.S))^2 : missing
    (; trial=record.id, n=size(X,1), by_term, worst)
end

function fold(training, validation, horizon, limit, min_strength)
    train = [x.record for x in training]
    test = [x.record for x in validation]
    result = estimate(train; min_strength)
    stage = first_stage(train)
    strength = [relevance(stage, d) for d in test]
    # Rolling predictions share origins. Free simulation starts once, so compare
    # it to rolling predictions in a second table with identical target samples.
    hs = (1, horizon)
    origins = scorecard(result.models, test; horizons=hs, align=:origins, simulation=false, limit)
    targets = scorecard(result.models, test; horizons=hs, align=:targets, simulation=true, limit)
    (; controller=first(validation).controller, train_ids=[d.id for d in train],
       test_ids=[d.id for d in test], runs=Dict(x.record.id => x.run for x in validation),
       result, strength, origins, targets)
end

# Select only a predictive LS dictionary. A bad path cannot disappear in a mean.
function prediction_loss(f, name)
    rows = filter(s -> s.model == name && s.horizon == 1, f.origins)
    all(s -> s.status == :ok && s.nfinite == s.n, rows) || return Inf
    # Pool fragments by target count within a run, then weight runs equally.
    losses = map(sort(unique(values(f.runs)))) do run
        parts = filter(s -> f.runs[s.trial] == run, rows)
        sum(s.n * s.rmse^2 for s in parts) / sum(s.n for s in parts)
    end
    sum(losses) / length(losses)
end

"""Nested controller holdout. Each log has string controller and run IDs and a record."""
function assess(logs; held, horizon=8, limit=Inf, min_strength=0.)
    check_logs(logs, held, horizon)
    dev = filter(x -> x.controller != held, logs)
    inner = map(unique(x.controller for x in dev)) do group
        fold(filter(x -> x.controller != group, dev), filter(x -> x.controller == group, dev),
             horizon, limit, min_strength)
    end
    loss(name) = sum(f -> prediction_loss(f, name), inner) / length(inner)
    mse = (linear_ls=loss("linear_ls"), ls=loss("ls"))
    selected = !any(isfinite, mse) ? nothing : mse.linear_ls <= mse.ls ? :linear_ls : :ls
    # The outer trial values enter only after the predictive choice is frozen.
    outer = fold(dev, filter(x -> x.controller == held, logs), horizon, limit, min_strength)
    (; inner, mse, selected, outer)
end

# Existing latency fixtures. Disjoint panel indices prevent paired noise or
# references crossing folds. Controller versions differ only in reference routing.
function example_logs()
    state = Ref(UInt64(20270119))
    map(1:8) do i
        a, b = ((0,0), (12,12), (12,0), (0,12))[cld(i,2)]
        data = Fixture.trial(state; schedule=:both, pilot_delay=a, suffix_delay=b)
        d = data.d
        # The delivery schedule is known externally here. Only the assigned log
        # is shifted. A physical measurement must stay on the original clock.
        r = map(1:length(d)) do k
            lag = k <= 60 ? a : b
            k > lag ? data.logged[k-lag] : 0.
        end
        record = Experiment(d.y, permutedims(hcat(d.u[1,:], r)), d.Ts;
                            id="panel-$i", unames=["applied","reference"])
        (; controller="delay-$a-$b", run=record.id, record)
    end
end

# Replay only the first clean/contaminated pair from feedback_assignment_test.jl.
function negative_control()
    paired(c) = Fixture.trial(Ref(UInt64(20270105)); contamination=c).d
    clean, bad = paired(0.), paired(2.)
    @assert clean.y == bad.y && clean.u[1,:] == bad.u[1,:]
    (; clean=estimate(clean), contaminated=estimate(bad))
end

function demo(io=stdout)
    report = assess(example_logs(); held="delay-0-12")
    println(io, "Inner one-step MSE ", report.mse, "  predictive choice ", report.selected)
    for f in [report.inner; report.outer]
        a = f.result
        println(io, (controller=f.controller, train=f.train_ids, held=f.test_ids,
                     rank_X=a.x.rank, rank_Z=a.z.rank, n=a.x.nrows,
                     condition_X=a.x.condition, condition_Z=a.z.condition,
                     condition_LS=only(a.models.ls.equations).condition,
                     cosines=a.iv.canonical_cosines, min_cosine=a.iv.strength,
                     projected=a.iv.projected_condition))
        foreach(row -> println(io, row), f.strength)
    end
    for (name, model) in pairs(report.outer.result.models)
        println(io, name, "  ", only(model.equations).coefficients)
    end
    println(io, "align | run | model | path | horizon | future inputs | RMSE | p95 | ",
            "finite | total | status | first failure | warnings")
    for table in (:origins, :targets), s in getproperty(report.outer, table)
        println(io, join((table, s.trial, s.model, s.evaluation, s.horizon, s.input_leads,
                          s.rmse, s.p95, s.nfinite, s.n, s.status, s.first_invalid,
                          s.warnings), " | "))
    end
    for (log, a) in pairs(negative_control())
        println(io, (log=log, strength=a.iv.strength, iv=only(a.iv.model.equations).coefficients))
    end
    report
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ClosedLoopWorkflow.demo()
end
