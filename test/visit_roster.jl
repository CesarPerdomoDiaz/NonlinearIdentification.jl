module VisitRosterTests
using Test, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","visit_roster.jl"))
const R = VisitRoster

plan(rows; samples=8, period=0.25) = R.Plan(rows;samples,period)
function rows_with_first(;kwargs...)
    rows = R.schedule()
    [merge(first(rows),(;kwargs...)),rows[2:end]...]
end
function inspected(p,row)
    a = R.audit(p,:assessment,[row])
    first(a.units).visits[1]
end
function subset(r,keep)
    merge(r,(;ticks=r.ticks[keep],time=r.time[keep],runs=r.runs[keep],
             u=r.u[keep],y=r.y[keep]))
end

@testset "Scheduled visits and independent units" begin
    data = R.fixture()
    p,train,cal,fresh = data.plan,data.development,data.calibration,data.assessment
    r = first(fresh)
    @testset "External schedule and identity errors" begin
        @test length(p.slots) == 22
        @test_throws ArgumentError plan([(unit="D1",)])
        @test_throws ArgumentError plan(rows_with_first(role=:unassigned))
        @test_throws ArgumentError plan(rows_with_first(unit=" "))
        @test_throws ArgumentError plan(rows_with_first(unit=" D2 "))
        @test_throws ArgumentError plan(rows_with_first(unit=" A1 "))
        @test_throws ArgumentError plan(rows_with_first(ids=("D1-first"," D1-first ")))
        @test_throws ArgumentError plan(rows_with_first(ids=("D1-first"," C1-first ")))
        @test_throws ArgumentError plan(rows_with_first(ids=("single",)))
        @test_throws ArgumentError plan(rows_with_first(starts=(0.,1.75)))
        @test_throws ArgumentError plan(rows_with_first(starts=(2.0^55,2.0^56)))
        @test_throws ArgumentError plan(rows_with_first(starts=(0.,Inf)))
        @test_throws ArgumentError plan(R.schedule();samples=4)
        @test_throws ArgumentError plan(R.schedule();period=0.)
        @test_throws ArgumentError plan(R.schedule()[3:end])
        @test_throws ArgumentError plan(R.schedule()[[1:5;7:11]])
        @test_throws ArgumentError plan(R.schedule()[1:6])
        ids = ["X","Y"]
        declared = plan(rows_with_first(ids=ids))
        ids[1] = "changed"
        @test first(declared.slots).id == "X"
        for bad in ((unit="unknown",),(unit="A2",),(role=:calibration,),(visit=2,),
                    (visit=true,),(id="unlisted",),(id="A2-first",),(partial=1,))
            @test_throws ArgumentError R.audit(p,:assessment,[merge(r,bad)])
        end
        @test_throws ArgumentError R.audit(p,:development,[r])
        @test_throws ArgumentError R.audit(p,:assessment,[Base.structdiff(r,(partial=false,))])
        @test_throws ArgumentError R.audit(p,:assessment,[r,merge(r,(id=" A1-first ",))])
        @test_throws ArgumentError R.audit(p,:assessment,[fresh;fresh])
        @test_throws ArgumentError R.audit(p,:invalid,[])
        @test isempty(inspected(p,merge(r,(unit=" A1 ",id=" A1-first "))).issues)
    end

    @testset "Acquisition integrity before filtering or fitting" begin
        @test isempty(inspected(p,r).issues)
        for (changes,issue) in (((period=.125,),:period),
                               ((layout=merge(r.layout,(yunit="mV",)),),:layout),
                               ((layout=merge(r.layout,(availability=:scheduled,)),),:layout),
                               ((partial=true,),:partial),
                               ((time=r.time .+ .25,),:grid),
                               ((ticks=[1,2,3,1,2,3,4,5],),:counter),
                               ((runs=fill("external",8),),:source),
                               ((u=r.u[1:7],),:ragged))
            v = inspected(p,merge(r,changes))
            @test issue in v.issues
            @test isnothing(v.record)
        end
        @test :empty in inspected(p,R.first_samples(r,0)).issues
        short = inspected(p,R.first_samples(r,4))
        @test short.issues == (:short,) && isnothing(short.record)
        @test :overlong in inspected(p,subset(r,[1:8;8])).issues
        v = inspected(p,subset(r,[1:3;5:8]))
        @test all(in(v.issues),(:short,:grid,:counter,:irregular_step))
        @test only(v.breaks) == (index=4,reason=:irregular_step)
        @test isnothing(v.record)
        # A reset and a source boundary must interrupt the visit even
        # when neither channel has lost any samples.
        v = inspected(p,merge(r,(time=repeat(r.time[1:4],2),)))
        @test only(v.breaks) == (index=5,reason=:clock_reset)
        v = inspected(p,merge(r,(runs=[r.runs[1:3];fill("new-run",5)],)))
        @test only(v.breaks) == (index=4,reason=:run_change)
        @test :source in v.issues && isnothing(v.record)
        for (column,bad,reason) in ((:u,NaN,:invalid_signal),(:y,Inf,:invalid_signal),
                                    (:y,missing,:invalid_signal),(:time,missing,:invalid_time))
            values = Union{Float64,Missing}[getproperty(r,column)...]
            values[4] = bad
            v = inspected(p,merge(r,NamedTuple{(column,)}((values,))))
            @test only(v.dropped) == (index=4,reason=reason)
            @test reason in v.issues && isnothing(v.record)
        end
    end

    dev = R.develop(p,train)
    fit = R.calibrate(dev,cal)
    report = R.assess(fit,fresh)
    @testset "Whole-unit folds and hand-checked scores" begin
        @test dev.status === :selected && dev.frozen.chosen === :driven
        @test dev.frozen.scaling[1] ≈ 0. atol=1e-14
        @test dev.frozen.scaling[2] ≈ sqrt(3)
        @test dev.frozen.scaling[3:4] == (0.,1.)
        @test [f.validation_ids for f in dev.selection.history.driven.folds] ==
              [["D$i-first","D$i-second"] for i in 1:3]
        @test fit.status === :issued && fit.band.visits == 2
        @test fit.band.training_units == repeat(["D1","D2","D3"];inner=2)
        @test fit.band.calibration_units == repeat(["C1","C2","C3"];inner=2)
        @test fit.band.score_units == ["C1","C2","C3"]
        @test fit.band.rank == 3 && fit.band.level == 3//4
        @test fit.band.scores ≈ [.5,1.,1.5]
        @test fit.band.radius ≈ 1.5
        @test [x.unit for x in report.results] == ["A$i" for i in 1:5]
        @test [x.status for x in report.results] == [:covered,:miss,:incomplete,:incomplete,:failed]
        @test report.results[1].score ≈ 1.
        @test report.results[2].score ≈ 2.
        @test all(x -> ismissing(x.score) && ismissing(x.covered),report.results[3:4])
        @test isinf(report.results[5].score) && !report.results[5].covered
        @test report.audit.units[3].visits[2].issues == (:short,)
        @test all(v -> v.issues == (:absent,),report.audit.units[4].visits)
        @test report.summary == (planned=5,covered=1,misses=1,failed=1,incomplete=2,
                                 withheld=0,scored=3,verified_fraction=1//5,among_scored=1//3)
        @test isequal(R.assess(fit,reverse(fresh)).results,report.results)
        @test R.develop(p,reverse(train)).frozen == dev.frozen
        @test R.calibrate(dev,reverse(cal)).band.scores == fit.band.scores
    end

    @testset "Frozen roles and prediction prefixes" begin
        train_copy = deepcopy(train)
        selected = R.develop(p,train_copy)
        train_copy[1].y[end] += 1e4
        @test R.calibrate(selected,cal).band.scores == fit.band.scores
        # Accidental edits to an internal stage snapshot must not silently issue a band.
        selected.audit.units[1].visits[1].record.y[4] += .25
        @test_throws ErrorException R.calibrate(selected,cal)
        # A perturbation to a held response can change the radius, never
        # the development-only losses, choice, scaling or coefficients.
        changed = deepcopy(cal)
        changed[end].y[end] += 10.
        perturbed = R.calibrate(dev,changed)
        @test perturbed.band.radius ≈ 11.5
        @test R.signature(perturbed.band.selection) == R.signature(fit.band.selection) == dev.frozen
        @test fit.band.radius ≈ 1.5
        old = copy(fit.band.scores)
        row = R.first_samples(r,3)
        pred = R.live(fit,row)
        @test pred.target == 5 && pred.status === :ok
        @test only(pred.values) ≈ -2.
        @test only(pred.lower) ≈ -3.5 && only(pred.upper) ≈ -.5
        for bad in (merge(row,(partial=true,)),merge(row,(time=row.time .+ 1.,)),
                    merge(row,(unit="A2",)),R.first_samples(train[1],3),
                    R.first_samples(r,0),R.first_samples(r,7))
            @test_throws ArgumentError R.live(fit,bad)
        end
        future = deepcopy(fresh)
        future[1].y[5] += 30.
        future[1].u[end] -= 40.
        @test R.live(fit,R.first_samples(first(future),3)) == pred
        @test R.assess(fit,future).results[1].status == :miss
        @test R.assess(fit,future).summary.verified_fraction == 0
        @test fit.band.scores == old && R.signature(fit.band.selection) == dev.frozen
        future[1].time[end] = -1.
        future[1].u[end] = NaN
        @test R.live(fit,R.first_samples(first(future),3)) == pred
        @test R.assess(fit,future).results[1].status == :incomplete
        @test R.assess(fit,future).results[2] == report.results[2]
        @test R.assess(fit,[row,fresh[2]]).results[1].status === :incomplete
        @test R.assess(fit,[row,fresh[2]]).summary.planned == 5
    end

    @testset "Erasure, truncation and withholding" begin
        for absent in (train[3:end],train[2:end],train[1:0],R.first_samples.(train,5))
            d = R.develop(p,absent)
            @test d.status === :incomplete_development
            @test isnothing(d.selection) && isnothing(d.frozen)
            @test R.calibrate(d,cal).status === :incomplete_development
        end
        flagged = copy(cal)
        flagged[2] = merge(flagged[2],(partial=true,))
        fault = deepcopy(cal)
        fault[2].u[5] = NaN
        for bad in (cal[2:end],cal[3:end],cal[1:0],R.first_samples.(cal,6),flagged,fault)
            stopped = R.calibrate(dev,bad)
            @test stopped.status === :incomplete_calibration && isnothing(stopped.band)
            @test length(stopped.audit.units) == 3
            @test_throws ArgumentError R.live(stopped,R.first_samples(r,3))
            result = R.assess(stopped,fresh)
            @test result.summary.withheld == 3 && result.summary.incomplete == 2
            @test result.summary.verified_fraction == 0 && result.summary.scored == 0
            @test ismissing(result.summary.among_scored)
            @test all(x -> ismissing(x.score) && ismissing(x.covered),result.results)
        end
        for bad in (fresh[1:0],R.first_samples.(fresh,5))
            result = R.assess(fit,bad)
            @test result.summary.incomplete == result.summary.planned == 5
            @test ismissing(result.summary.among_scored)
            @test result.summary.verified_fraction == 0
        end
        unavailable = deepcopy(cal)
        unavailable[1].u[end-2] = 15.
        blocked = R.calibrate(dev,unavailable)
        @test blocked.status === :calibration_error && isnothing(blocked.band)
        @test occursin("finite widths",blocked.detail)
        @test R.assess(blocked,fresh).summary.scored == 0
        @test_throws ArgumentError R.develop(p,[train;first(cal)])
        @test_throws ArgumentError R.calibrate(dev,[cal;first(fresh)])
        @test_throws ArgumentError R.assess(fit,[fresh;first(train)])
    end
end
end # module
