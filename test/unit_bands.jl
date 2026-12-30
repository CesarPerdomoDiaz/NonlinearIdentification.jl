using NonlinearIdentification, Test
include(joinpath(@__DIR__,"..","examples","repeated_acquisitions.jl"))

@testset "Unit-level calibration and overlap checks" begin
    visit(i,j,y=0.;n=5) = Experiment(fill(Float64(y),n),1.;id="$i-$j")
    pair(i,v) = "u$i"=>[visit(i,1,v/2),visit(i,2,v)]
    train = [pair(i,0.) for i in 1:3]
    cal = [pair(i+3,i) for i in 1:9]
    fitunits(c;tr=train) = UnitBands.calibrate((flat=NARX([constant()]),),tr,c;
                                               horizon=2,preprocess=:standardize)
    b = fitunits(cal)
    @test b.rank == 9 && b.m == 2 && b.n == 5
    @test b.scores == collect(1.:9.)
    @test b.run_scores[1,:] == (1:9)./2
    @test b.widths == [9.] && b.calibration_ids == first.(cal)
    folds = b.selection.history.flat.folds
    @test length(folds) == 3
    for (i,f) in enumerate(folds)
        @test f.validation_ids == ["$i-1","$i-2"]
        @test isempty(intersect(f.validation_ids,f.train_ids))
    end
    @test UnitBands.assess(b,pair(13,9)).covered
    @test !UnitBands.assess(b,pair(13,10)).covered
    @test UnitBands.interval(b,pair(13,10);acquisition=2,origin=3).upper == [9.]
    @test fitunits(reverse(cal)).radius == b.radius
    changed = deepcopy(cal)
    last(first(changed))[2].y[1,end] = 1000.
    alt = fitunits(changed)
    @test alt.radius == 1000 && equation(alt.selection.model) == equation(b.selection.model)
    @test_throws ArgumentError fitunits(cal[1:8])
    @test_throws ArgumentError fitunits([cal[1:8];"u1"=>last(cal[9])])
    @test_throws ArgumentError fitunits([cal[1:8];"alias"=>last(first(train))])
    @test_throws ArgumentError fitunits([cal[1:8];"u12"=>[visit(12,1)]])
    @test_throws ArgumentError fitunits([cal[1:8];"u12"=>[visit(12,1),visit(12,2;n=6)]])
    @test_throws ArgumentError fitunits(cal;tr=[train[1]])
    @test_throws ArgumentError UnitBands.assess(b," u1 "=>last(pair(13,1)))
    @test_throws ArgumentError UnitBands.assess(b,"alias"=>last(first(cal)))
    @test_throws ArgumentError UnitBands.assess(b,"u13"=>[visit(13,1),visit(13,1)])
    @test_throws ArgumentError UnitBands.assess(b,"u13"=>[visit(13,1)])
    @test_throws ArgumentError UnitBands.assess(b,"u13"=>[visit(13,1),visit(13,2;n=4)])

    # Failure in one member invalidates its unit, without dropping other units.
    gainrun(i,j,x) = Experiment([0.,1.,1.],[x,1.,1.],1.;id="$i-$j")
    gainpair(i,x) = "u$i"=>[gainrun(i,1,1.),gainrun(i,2,x)]
    g = UnitBands.calibrate((gain=NARX([U(1)]),),[gainpair(i,1.) for i in 1:2],
                            [gainpair(i,i==3 ? 10. : 1.) for i in 3:12];
                            horizon=1,limit=2.,level=4//5)
    @test isinf(g.scores[1]) && isfinite(g.radius)
    failed = UnitBands.assess(g,gainpair(13,10.))
    @test failed.failed && !failed.covered && isfinite(first(failed.scores))
end

@testset "Repeated acquisitions against exact ranks and NumPy" begin
    @test RepeatedAcquisitions.exact() == (342,326)
    r = RepeatedAcquisitions.study()
    @info "Repeated acquisitions" r
    @test r.quadratic == 140
    @test r.hits == [460 501 461 461;352 462 347 360]
    @test r.widths ≈ [1.17254521,1.24549306,1.16701506,1.18180771] atol=1e-8
    @test r.checksum == 0x3a1de41606709012
end

@testset "Planned units, absent acquisitions and selective abstention" begin
    constant_run(id,v=0.;n=5) = Experiment(fill(Float64(v),n),1.;id)
    train = ["tr$i"=>[constant_run("fit$i")] for i in 1:3]
    options = (flat=NARX([constant()]),)
    plan = ["unit$i"=>["a$i","b$i"] for i in 1:29]
    observed = ["unit$i"=>[constant_run("a$i",i),constant_run("b$i",i/2)] for i in 1:29]
    planned(p,o) = UnitBands.calibrate_planned(options,train,p,o;samples=5,horizon=2)
    full = planned(plan,observed)
    direct = UnitBands.calibrate(options,train,observed;horizon=2)
    @test full.issued && full.reason == :ok && full.rank == 27
    @test full.band.radius == direct.radius == 27.
    @test full.scores == direct.scores == collect(1.:29.)
    reversed = planned(plan,[id=>reverse(ds) for (id,ds) in reverse(observed)])
    @test reversed.visits == full.visits
    @test reversed.band.run_scores == direct.run_scores

    # Reserve the absent unit and both of its IDs, including with whitespace.
    single = planned(plan[1:19],observed[1:18])
    @test single.issued && single.rank == 18 && single.band.radius == 18.
    @test count(isinf,single.scores) == 1
    @test count(v->v.status==:missing && ismissing(v.score),single.visits) == 2
    @test_throws ArgumentError UnitBands.assess(single.band,"unit19"=>last(observed[20]))
    @test_throws ArgumentError UnitBands.assess(single.band,
        "new"=>[constant_run(" a19 "),constant_run("new2")])
    two = planned(plan[1:19],observed[1:17])
    @test !two.issued && isnothing(two.band) && two.rank == 18
    @test two.reason == :insufficient_finite_scores && count(isinf,two.scores)==2
    empty_result = planned(plan,Pair[])
    @test !empty_result.issued && all(isinf,empty_result.scores)
    @test planned(plan[1:8],observed[1:8]).reason == :insufficient_units

    # A missing acquisition and a wholly absent unit cost two ranks.
    partial = copy(observed[1:28])
    partial[1] = "unit1"=>[constant_run("b1",0.5)]
    report = planned(plan,partial)
    @test report.issued && report.band.radius == 28.
    @test report.visits[1].status == :missing && ismissing(report.visits[1].score)
    @test report.visits[2].status == :ok && report.visits[2].score == 0.5
    @test report.calibration_ids[findall(isinf,report.scores)] == ["unit1","unit29"]
    @test equation(report.band.selection.model) == equation(direct.selection.model)
    @test_throws ArgumentError planned(plan,[observed[1],observed[1]])
    @test_throws ArgumentError planned(plan,["wrong"=>last(observed[1])])
    @test_throws ArgumentError planned(plan,["unit1"=>last(observed[2])])
    @test_throws ArgumentError planned(plan,["unit1"=>[constant_run("a1",1.;n=4)]])
    @test_throws ArgumentError planned(plan,["unit1"=>[constant_run("a1"),constant_run(" a1")]])
    @test_throws ArgumentError planned([plan[1]," unit1 "=>["x","y"]],Pair[])
    @test_throws ArgumentError planned([plan[1],"z"=>[" a1 ","y"]],Pair[])
    @test_throws ArgumentError planned([plan[1],"z"=>["y"]],Pair[])
    @test_throws ArgumentError planned(["tr1"=>["absent"]],Pair[])
    @test_throws ArgumentError planned(["z"=>["fit1"]],Pair[])
    @test_throws ArgumentError planned(["z"=>[" "]],Pair[])

    # A divergent acquisition remains observable, even on an incomplete unit.
    gainrun(id,x) = Experiment([0.,1.,1.],[x,1.,1.],1.;id)
    g = UnitBands.calibrate_planned((gain=NARX([U(1)]),),
        ["t$i"=>[gainrun("train$i",1.)] for i in 1:2],plan[1:19],
        ["unit$i"=>(i==1 ? [gainrun("a1",10.)] :
                         [gainrun("a$i",1.),gainrun("b$i",1.)]) for i in 1:19];
        horizon=1,samples=3,limit=2.)
    @test g.issued && count(isinf,g.scores) == 1
    @test g.visits[1].status == :failed && isinf(g.visits[1].score)
    @test g.visits[2].status == :missing && ismissing(g.visits[2].score)

    # Rotate the test rank, hiding the two largest calibration scores.
    for n in (19,29)
        counts = zeros(Int,3) # issued, issued hits, complete-case hits
        roster = ["u$i"=>["v$i"] for i in 1:n]
        for test in 1:n+1
            latent = filter(!=(test),1:n+1)
            kept = ["u$i"=>[constant_run("v$i",latent[i])] for i in 1:n-2]
            out = planned(roster,kept)
            fresh = "held"=>[constant_run("fresh",test)]
            if out.issued
                counts[1] += 1
                counts[2] += UnitBands.assess(out.band,fresh).covered
            end
            complete = UnitBands.calibrate(options,train,kept;horizon=2)
            counts[3] += UnitBands.assess(complete,fresh).covered
        end
        @test counts == (n==19 ? [0,0,17] : [30,27,26])
    end
end

@testset "Independent pilot and fixed-rank handoff" begin
    # Compare against a literal integer sum, including both endpoints
    # and the complementary branch of the tail recurrence.
    for p in (0,7,500,980,1000), k in 0:9
        mass,total = UnitBands._outage_mass(9,k,p)
        ref = sum(binomial(9,i)*big(p)^i*big(1000-p)^(9-i) for i in 0:k)
        @test mass == ref && total == big(1000)^9
    end
    # Independent beta-quantile inversion in examples/verify_pilot.py.
    for (x,m,b,upper,n,k,allowed,prob) in
        ((0,200,1,23,45,42,3,0.9802808507809527),
         (0,200,5,23,65,60,1,0.9651291635616123),
         (5,200,1,65,275,250,25,0.9635206132245289),
         (5,200,5,65,1065,965,20,0.961768104732967),
         (50,1000,1,69,370,336,34,0.9625014865808811),
         (50,1000,5,69,1485,1345,28,0.9615240872625088),
         (62,1000,1,83,1780,1612,168,0.960741021633612),
         (53,1000,5,72,1960,1775,37,0.9606427506249873))
        d = UnitBands.plan_roster(x,m;batch=b)
        @test d.feasible && d.upper == upper//1000 && d.level == 181//200
        @test (d.units,d.rank,d.allowed) == (n,k,allowed)
        @test d.issuance ≈ prob atol=2e-14 rtol=0
    end
    for (x,m,b,upper) in ((0,50,1,88),(0,50,5,88),(63,1000,1,84),
                          (54,1000,5,73),(200,200,1,1000))
        d = UnitBands.plan_roster(x,m;batch=b)
        @test !d.feasible && d.upper == upper//1000
        @test isnothing(d.units) && isnothing(d.rank) && isnothing(d.issuance)
    end
    for (x,m,b) in ((0,0,1),(-1,20,1),(21,20,1),(0,20,2),(true,20,1),(1,20.,1))
        @test_throws ArgumentError UnitBands.plan_roster(x,m;batch=b)
    end

    # A pilot plans a roster. Actual acquisition outcomes still decide issuance.
    train = ["tr$i"=>[Experiment(zeros(5),1.;id="fit$i")] for i in 1:3]
    options = (flat=NARX([constant()]),)
    d = UnitBands.plan_roster(0,200;batch=5)
    roster = ["u$i"=>["v$i"] for i in 1:d.units]
    visits = ["u$i"=>[Experiment(fill(Float64(i),5),1.;id="v$i")] for i in 1:d.units]
    calibrate_at(p,r,v;kw...) = UnitBands.calibrate_planned(options,train,r,v;
                                      samples=5,horizon=2,pilot=p,kw...)
    ok = calibrate_at(d,roster,visits[1:60])
    @test ok.issued && ok.pilot === d && ok.rank == d.rank && ok.level == d.level
    @test ok.band.radius == 60. && count(isinf,ok.scores) == 5
    @test UnitBands.assess(ok.band,"held"=>[Experiment(zeros(5),1.;id="held")]).covered
    lost = calibrate_at(d,roster,visits[1:55])
    @test !lost.issued && lost.reason == :insufficient_finite_scores && lost.rank == d.rank
    @test_throws ArgumentError calibrate_at(d,roster[1:60],visits[1:60])
    @test_throws ArgumentError calibrate_at(d,roster,visits;level=9//10)
    @test_throws ArgumentError calibrate_at(UnitBands.plan_roster(0,50),roster,visits)
end
