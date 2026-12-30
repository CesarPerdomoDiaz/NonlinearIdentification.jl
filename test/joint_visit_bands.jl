module JointVisitBandTests
using Test, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","joint_visit_bands.jl"))
const J = JointVisitBands

at(rows,id) = only(r for r in rows if r.id==id)
rig(items,key) = only(r for r in items if r.unit==key)
function replace_row(rows,r)
    [v.id==r.id ? r : v for v in rows]
end
function observations(rows)
    [Experiment(Float64.(r.y),permutedims(hcat(r.drive,r.packets.value)),0.25;
                id=r.id,timestamps=r.time,ynames=("pressure","flow"),yunits=("kPa","L/min"),
                unames=("drive","inlet"),uunits=("V","kPa")) for r in rows]
end
function marginal(x,h,scales)
    calibrate_runs(J.candidates(),observations(x.development),observations(x.calibration);
        horizon=h,level=3//4,training_units=getproperty.(x.development,:unit),
        calibration_units=getproperty.(x.calibration,:unit),visits=2,warmup=2,
        scales,preprocess=:standardize,limit=150.)
end

# Independent fixture equations. The two-period development signals have
# the same values at lags separated by two. Never use fitted coefficients
# to compute a reference prediction or an order statistic.
function exact_pair(r,o)
    a,b = r.drive[o],r.drive[o-1]
    z = r.packets.value[o]-96
    (60+2a+b+z/2,1+a/4-b/8+z/16)
end

function reference(r)
    scores = Float64[]
    for h in (1,3)
        peak = 0.
        for o in 2:10-h
            yhat = exact_pair(r,o)
            for j in 1:2
                scale = (j==1 ? 1. : 0.2)*(h==1 ? 1 : 2)
                peak = max(peak,abs(yhat[j]-r.y[j,o+h])/scale)
            end
        end
        push!(scores,peak)
    end
    scores
end
by_count(x,k) = minimum(t for t in x if count(<=(t),x)>=k)

function verify_endpoints(c)
    j = c.output=="pressure" ? 1 : 2
    s = (j==1 ? 1. : 0.2)*(c.horizon==1 ? 1 : 2)
    contains(r) = c.center-r*s <= c.truth <= c.center+r*s
    contains(c.cost) && (c.cost==0. || !contains(prevfloat(c.cost)))
end

function snapshot(dev)
    [(r.chosen,getproperty.(r.summary,:loss),copy(r.model.scaling.ycenter),
      copy(r.model.scaling.yscale),copy(r.model.scaling.ucenter),copy(r.model.scaling.uscale),
      [copy(eq.coefficients) for eq in r.model.model.equations]) for r in dev.selections]
end

@testset "One scheduled rig event over leads, visits and output channels" begin
    x = J.fixture()
    dev = J.develop(x.plan,reverse(x.development))
    initial = snapshot(dev)
    fit = J.calibrate(dev,reverse(x.calibration))
    report = J.assess(fit,reverse(x.held))
    result(id) = rig(report.results,id)

    @testset "Disjoint development and two incompatible marginal ranks" begin
        for f in dev.selections
            @test f.chosen === :driven
            @test f.model.warmup==2 && !isnothing(f.model.scaling)
            @test [fold.validation_ids for fold in f.history.driven.folds] ==
                  [["D$i-1","D$i-2"] for i in 1:3]
            @test all(fold -> length(fold.train_ids)==4 &&
                      isdisjoint(fold.train_ids,fold.validation_ids),f.history.driven.folds)
        end
        short,long = marginal(x,1,[1.,0.2]),marginal(x,3,[2.,0.4])
        @test short.score_units == long.score_units == ["C$i" for i in 1:7]
        @test short.rank == long.rank == 6
        @test short.radius ≈ 3.125
        @test long.radius ≈ 1.5625
        @test count((short.scores .<= short.radius) .& (long.scores .<= long.radius)) == 5
        # Even the larger of the two radii misses the joint order statistic.
        @test max(short.radius,long.radius) < fit.radius
        @test count(max.(short.scores,long.scores) .<= max(short.radius,long.radius)) == 5
        @test fit.issued && fit.reason===:ok
        @test getproperty.(fit.units,:unit) == short.score_units
        @test fit.rank == findfirst(k -> 4k>=3*(length(fit.units)+1),1:length(fit.units))
        expected = [maximum(max.(reference(at(x.calibration,"C$i-1")),
                                 reference(at(x.calibration,"C$i-2")))) for i in 1:7]
        @test expected == [0.5,1.,1.5,2.,3.125,6.,8.]
        @test getproperty.(fit.units,:upper) ≈ expected atol=1e-12
        @test fit.radius ≈ by_count(expected,fit.rank) atol=1e-12
        @test fit.radius == fit.lower_rank == by_count(getproperty.(fit.units,:upper),6)
        @test collect(fit.widths[1]) ≈ [6.,1.2]
        @test collect(fit.widths[2]) ≈ [12.,2.4]
        for u in fit.units
            @test length(u.rows)==56 && u.service==(planned=28,ok=28,failed=0,unknown=0)
            @test all(verify_endpoints,u.rows)
            @test all(c -> isapprox(c.center,exact_pair(at(x.calibration,c.id),c.origin)[
                      c.output=="pressure" ? 1 : 2];atol=2e-13),u.rows)
        end
        # Pressure at target three belongs only to the short lead.
        witness = rig(fit.units,"C6")
        @test only(filter(c -> c.cost==witness.upper,witness.rows)).target == 3
        @test all(c -> c.target==c.origin+c.horizon,witness.rows)
        @test count(c -> c.origin==9 && c.horizon==1,witness.rows)==4
        @test count(c -> c.origin==7 && c.horizon==3,witness.rows)==4
    end

    @testset "A delivered prefix reproduces every forecast and every failure" begin
        for r in x.held
            audit = result(r.unit).audit
            for o in 2:9
                delivery = J.delivered(r,o)
                @test !haskey(delivery,:y) && !haskey(delivery,:partial)
                decisions = J.live(fit,delivery)
                saved = [c for c in audit.rows if c.id==r.id && c.origin==o]
                @test length(saved)==length(decisions)==(o<=7 ? 4 : 2)
                @test all(isequal(NamedTuple{keys(p)}(c),p) for (p,c) in zip(decisions,saved))
            end
        end
        r = at(x.held,"A1-1")
        points = J.live(fit,J.delivered(r,4))
        @test getproperty.(points,:units)==["kPa","L/min","kPa","L/min"]
        @test getproperty.(points,:center) ≈ [67.,0.875,67.,0.875]
        @test getproperty.(points,:lower) ≈ [61.,-0.325,55.,-1.525]
        @test getproperty.(points,:upper) ≈ [73.,2.075,79.,3.275]
        # A caller needs just the delivered inputs and the decision gate.
        grid = [0.,0.25,0.5,0.75]
        packets = (id="A1-1",tick=[1,2,3,4],ready=grid,value=fill(94.,4))
        packet = (;id="A1-1",role=:assessment,unit="A1",visit=1,period=0.25,
                   layout=J.LAYOUT,time=grid,drive=[4.,2.,4.,2.],packets,dispatch=trues(2,4))
        @test isequal(J.live(fit,packet),points)
        changed = deepcopy(r)
        changed.y .= missing
        changed.drive[5:end] .= 200.
        changed.dispatch[:,5:end] .= false
        changed.packets.value[5:end] .= 1e5
        @test isequal(J.live(fit,J.delivered(changed,4)),points)
        out = J.assess(fit,replace_row(x.held,changed))
        old = result("A1").audit.rows
        new = rig(out.results,"A1").audit.rows
        @test all(i -> isequal(old[i].center,new[i].center) &&
                       isequal(old[i].lower,new[i].lower),
                  findall(c -> c.id==r.id && c.origin<=4,old))
        # Late reading at tick 3 never displaces a newer packet.
        late = deepcopy(r)
        late.packets.ready[3] += 0.75
        late.packets.value[3] = 1e6
        @test all(o -> isequal(J.live(fit,J.delivered(late,o)),
                              J.live(fit,J.delivered(r,o))),2:9)
        early = J.delivered(r,3)
        forged = deepcopy(early)
        forged.packets.ready[end] += 0.25
        @test_throws ArgumentError J.live(fit,forged)
        @test_throws ArgumentError J.live(fit,J.delivered(r,1))
        @test_throws ArgumentError J.live(fit,J.delivered(r,10))
        @test_throws ArgumentError J.live(fit,J.delivered(first(x.calibration),3))
    end

    @testset "Never relabel a skipped origin or erased channel as a hit" begin
        @test getproperty.(report.results,:status)==
            [:covered,:miss,:failed,:unknown,:miss,:failed,:unknown,:failed]
        @test report.summary == (planned=8,covered=1,unknown=2,miss=2,failed=3,withheld=0,
                                  any_censoring=3,any_observed_miss=2,
                                  verified_fraction=1//8,possible_fraction=3//8)
        @test all(r -> length(r.audit.rows)==56,report.results)
        @test all(c -> c.hit===true,result("A1").audit.rows)
        miss = only(filter(c -> c.hit===false,result("A2").audit.rows))
        @test (miss.visit,miss.output,miss.horizon,miss.origin,miss.target)==(2,"flow",1,9,10)
        lost = result("A3").audit
        @test lost.failed && !lost.censored && lost.lower==lost.upper==Inf
        @test lost.service==(planned=28,ok=27,failed=1,unknown=0)
        @test all(c -> c.hit===true || c.reason===:suppressed,lost.rows)
        @test all(c -> ismissing(c.lower) && ismissing(c.hit),filter(c -> c.status===:failed,lost.rows))
        @test result("A4").audit.censored && !result("A4").audit.failed
        @test result("A5").audit.censored && result("A5").audit.missed
        # A complete-case fragmenter discards the entire final row.
        r = at(x.held,"A5-2")
        split = split_gaps(r.y,permutedims(hcat(r.drive,r.packets.value)),0.25;timestamps=r.time)
        @test split.ranges==[1:9] && only(split.dropped).index==10
        @test any(c -> c.output=="pressure" && c.target==10 && c.hit===false,
                  result("A5").audit.rows)
        @test any(c -> c.reason===:limit_exceeded,result("A6").audit.rows)
        @test result("A7").audit.service.unknown==28
        @test any(c -> c.reason===:stale,result("A8").audit.rows)
        @test any(c -> c.visit==2 && c.origin==9 && c.status===:ok,result("A8").audit.rows)
    end

    @testset "Censoring, a known failure and a global abstention" begin
        one = filter(r -> r.unit!="C1",x.calibration)
        padded = J.calibrate(dev,one)
        @test padded.issued && padded.rank==6 && length(padded.units)==7
        @test padded.lower_rank ≈ 6.
        @test padded.radius ≈ 8.
        @test rig(padded.units,"C1").upper==Inf && rig(padded.units,"C1").lower==0
        # A single missing output never removes another observed target.
        c = deepcopy(at(x.calibration,"C1-2"))
        c.y[2,end]=missing
        some = J.calibrate(dev,replace_row(x.calibration,c))
        @test some.radius == padded.radius
        @test rig(some.units,"C1").lower ≈ 0.5
        @test rig(some.units,"C1").upper==Inf
        c.dispatch[1,9] = false
        fail = J.calibrate(dev,replace_row(x.calibration,c))
        @test rig(fail.units,"C1").lower==Inf
        @test rig(fail.units,"C1").failed && rig(fail.units,"C1").censored
        @test fail.radius==padded.radius
        c.dispatch[1,9] = missing
        opaque = J.calibrate(dev,replace_row(x.calibration,c))
        @test rig(opaque.units,"C1").service.unknown==1
        @test !rig(opaque.units,"C1").failed && rig(opaque.units,"C1").upper==Inf
        # A finite normalized rank can still overflow a different
        # channel's physical width. Withhold the entire package.
        extreme = deepcopy(x.calibration)
        for id in ("C1-1","C2-1")
            at(extreme,id).y[1,3]=floatmax(Float64)
        end
        large = J.calibrate(dev,extreme)
        @test isfinite(large.radius) && !large.issued && large.reason===:width_overflow
        @test isnothing(large.widths)
        # Even if the prefix is usable, a final completeness flag cannot
        # turn a partial unit into a verified full one.
        a = at(x.held,"A1-2")
        flagged = merge(a,(partial=true,))
        short = merge(J.delivered(a,7),(y=a.y[:,1:7],partial=false))
        for r in (flagged,short)
            q = rig(J.assess(fit,replace_row(x.held,r)).results,"A1")
            @test q.status===:unknown && q.audit.censored && !q.audit.failed
            @test q.audit.upper==Inf && isfinite(q.audit.lower)
            @test length(q.audit.rows)==56
        end
        stop = J.calibrate(dev,filter(r -> r.unit!="C2",one))
        @test !stop.issued && stop.reason===:insufficient_finite_rigs && isinf(stop.radius)
        @test !isnothing(fit.widths) && isnothing(stop.widths)
        @test_throws ArgumentError J.live(stop,J.delivered(a,3))
        withheld = J.assess(stop,x.held)
        @test withheld.summary.withheld==8 && withheld.summary.verified_fraction==0
        @test all(r -> isnothing(r.audit),withheld.results)
        # A missing decision log is not an observed suppression. One
        # invalid drive tick prevents exactly two origins at both leads.
        silent = deepcopy(a)
        silent.dispatch[1,9]=missing
        unknown = rig(J.assess(fit,replace_row(x.held,silent)).results,"A1")
        @test unknown.status===:unknown && unknown.audit.service.unknown==1
        spike = deepcopy(a)
        spike.drive[4]=NaN
        outage = rig(J.assess(fit,replace_row(x.held,spike)).results,"A1")
        @test outage.status===:failed && outage.audit.service.failed==4
        @test all(c -> c.origin in 4:5 && c.reason===:drive_unavailable,
                  filter(c -> c.status===:failed,outage.audit.rows))
        @test snapshot(dev)==initial
        @test fit.radius==J.calibrate(dev,x.calibration).radius
    end

    @testset "Identifier, channel, grid and role checks" begin
        @test_throws ArgumentError J.develop(x.plan,x.development[2:end])
        baddev = deepcopy(x.development)
        foreach(r -> fill!(r.y,300.),baddev)
        @test_throws ArgumentError J.develop(x.plan,baddev)
        @test_throws ArgumentError J.calibrate(dev,[x.calibration;first(x.calibration)])
        @test_throws ArgumentError J.calibrate(dev,[x.calibration;first(x.held)])
        @test_throws ArgumentError J.assess(fit,[x.held;first(x.development)])
        r = at(x.held,"A1-1")
        for bad in ((unit="A2",),(visit=2,),(id="unknown",),(period=0.5,),
                    (time=r.time .+ 0.25,),(layout=merge(r.layout,(units=("Pa","L/min"),)),),
                    (packets=merge(r.packets,(id="A2-1",)),))
            @test_throws ArgumentError J.assess(fit,[merge(r,bad)])
        end
        broken = deepcopy(r)
        broken.time[6:end] .+= 0.25
        @test_throws ArgumentError J.assess(fit,replace_row(x.held,broken))
        @test_throws ArgumentError J.assess(fit,[x.held;merge(r,(id=" A1-1 ",))])
    end

    @testset "Inclusive boundary and conditioning on issuance" begin
        for (v,y,s) in ((67.,73.,1.),(1.,nextfloat(1.),0.2),(1.,1.,0.4),
                        (0.,nextfloat(0.),2.),(1.,-1.,0.2))
            r = J.required(v,y,s)
            @test v-r*s <= y <= v+r*s
            @test r==0 ? v==y : !(v-prevfloat(r)*s <= y <= v+prevfloat(r)*s)
        end
        # Exact enumeration of a fixed eight-element list. No sampling.
        # The largest two scores have censored calibration logs.
        latent = collect(0.:7.)
        upper = [latent[1:6];Inf;Inf]
        events = map(1:8) do i
            others = filter(!=(i),1:8)
            threshold = by_count(upper[others],6)
            (issued=isfinite(threshold),miss=latent[i]>threshold)
        end
        @test count(r -> r.issued,events)==2
        @test count(r -> r.issued && r.miss,events)==2
        @test count(r -> r.issued && !r.miss,events)==0
    end
    @testset "Choosing the narrower band after calibration" begin
        # Three calibration rigs and one future rig read 1 to 5. The rules predict 0 and 6.
        fixed = [0,0]
        chosen = 0
        for x in Iterators.product(1:5,1:5,1:5,1:5)
            r = (maximum(x[1:3]),maximum(6 .-x[1:3]))
            covered = (x[4] <= r[1],6-x[4] <= r[2])
            fixed .+= covered
            chosen += r[1] <= r[2] ? covered[1] : covered[2]
        end
        @test fixed == [525,525]
        @test chosen == 453
    end
end
end # module
