using NonlinearIdentification, Test

@testset "Whole-run calibration on independent records" begin
    # A perfectly correlated error path contributes one rank, not 62.
    flat = (fixed=NARX([constant()]),)
    path(id,x;n=64) = Experiment(vcat(9e3,-9e3,fill(Float64(x),n-2)),1.;id)
    train = [path(i,0) for i in 1:3]
    records = [path("c$i",i) for i in 1:10]
    calibrate(ds;kw...) = calibrate_runs(flat,train,ds;horizon=2,kw...)
    b = calibrate(records[1:9])
    @test b.scores == collect(1.:9.)
    @test b.rank == 9 && b.widths == [9.]
    @test b.calibration_ids == [d.id for d in records[1:9]]
    @test b.training_ids == ["1","2","3"]
    @test calibrate(reverse(records[1:9]);level=0.9).radius == b.radius
    @test calibrate(records[1:9];level=nextfloat(0.8)).rank == 9
    @test calibrate(records[1:9];level=4//5).rank == 8
    for level in (0,1,NaN,Inf,nextfloat(0.9),:unknown)
        @test_throws ArgumentError calibrate(records[1:9];level)
    end
    @test_throws ArgumentError calibrate(records[1:8])
    @test_throws ArgumentError calibrate([records[1:8];path(" 1 ",2)])
    @test_throws ArgumentError calibrate([records[1:8];path("c2",3)])
    @test_throws ArgumentError calibrate([records[1:8];path("short",2;n=60)])
    @test_throws ArgumentError assess_run(b,first(train))
    @test_throws ArgumentError assess_run(b,path("partial",1;n=50))
    @test_throws ArgumentError run_interval(b,path(" c1 ",1);origin=1)
    @test_throws ArgumentError run_interval(b,last(records);origin=63)
    @test_throws ArgumentError run_interval(b,last(records);origin=true)
    @test run_interval(b,last(records);origin=62).target == 64
    @test assess_run(b,path("tied",9)).covered
    @test !assess_run(b,last(records)).covered
    hits = count(eachindex(records)) do i
        others = [r for (j,r) in enumerate(records) if j != i]
        assess_run(calibrate(others),records[i]).covered
    end
    @test hits == 9

    # Peaks in different channels and at different times share one rank.
    function pair_run(id,x,z)
        Experiment([0. x 0. 0.; 0. 0. 0. z],1.;id,yunits=["V","mm"])
    end
    two = calibrate_runs((both=NARX([[constant()],[constant()]]),),
        [pair_run(i,0.,0.) for i in 1:3],
        [pair_run(3+i,i/2,2*(10-i)) for i in 1:9];
        horizon=1,scales=[0.5,2.],level=4//5)
    @test two.scores == [9.,8.,7.,6.,5.,6.,7.,8.,9.]
    @test two.widths == [4.5,18.]
    @test !assess_run(two,pair_run("last",0.,18.5)).covered

    # Compare against a separately selected standardized direct model.
    function gain(id,x;shock=0.,availability=[:measured])
        u = Float64[x,2,1,-1,0,1]
        y = [0.;u[1:end-1]]
        y[end] += shock
        Experiment(y,u,1.;id,availability)
    end
    dev = [gain(i,1.) for i in 1:3]
    hold = [gain(i,1.;shock=i) for i in 4:12]
    specs = (offset=NARX([constant()]),linear=NARX([constant(),U(1)]))
    opts = (;horizon=1,preprocess=:standardize)
    reference = compare_direct(specs,dev;opts...)
    selected = calibrate_runs(specs,dev,hold;opts...)
    @test selected.selection.chosen == reference.chosen == :linear
    @test equation(selected.selection.model) == equation(reference.model)
    @test selected.selection.model.scaling.ycenter == reference.model.scaling.ycenter
    @test selected.radius ≈ 12.
    fresh = gain(13,1.)
    interval = run_interval(selected,fresh;origin=3)
    @test interval.lower ≈ [-11.]
    @test interval.upper ≈ [13.]
    fresh.u[:,4:end] .= 1000
    fresh.y[:,4:end] .= -1000
    @test run_interval(selected,fresh;origin=3) == interval
    @test run_interval(selected,Experiment(fresh.y[:,1:3],fresh.u[:,1:3],1.;id=13)) == interval
    @test_throws ArgumentError assess_run(selected,gain(14,1.;availability=[:scheduled]))

    # A failed run keeps its rank even when the remaining predictions succeed.
    limited(level) = calibrate_runs((linear=NARX([U(1)]),),dev,
        [gain("bad",100.);hold];horizon=1,level,limit=3.)
    @test_throws ArgumentError limited(9//10)
    issued = limited(4//5)
    @test isinf(first(issued.scores)) && issued.rank == 9
    bad = gain("fresh",100.)
    @test assess_run(issued,bad).failed && !assess_run(issued,bad).covered
    @test isnan(only(run_interval(issued,bad;origin=1).lower))
end

@testset "Grouped calibration ranks whole units" begin
    visit(id,y;n=5) = Experiment(fill(Float64(y),n),1.;id)
    dev = [visit("d$i",0) for i in 1:4]
    tr = [:left,:right,:left,:right]
    flat = (fixed=NARX([constant()]),)
    # Interleave the visits. Their order and location of the larger error vary.
    function panel(units;tie=false)
        [visit("$i-$j",tie ? 3 : (isodd(i+j) ? i/2 : i)) for j in 1:2 for i in units]
    end
    function fitpanel(ds;training_units=tr,calibration_units=repeat(1:4,2),
                      visits=2,level=4//5,kwargs...)
        calibrate_runs(flat,dev,ds;horizon=1,training_units,calibration_units,
                       visits,level,kwargs...)
    end
    cal = panel(1:4)
    b = fitpanel(cal;visits=Int32(2))
    @test b.rank == 4 && b.scores == [1.,2.,3.,4.]
    @test b.training_units == ["left","right","left","right"]
    @test b.calibration_units == repeat(string.(1:4),2)
    @test b.score_units == string.(1:4) && b.visits == 2
    folds = b.selection.history.fixed.folds
    @test length(folds) == 2
    @test [f.validation_ids for f in folds] == [["d1","d3"],["d2","d4"]]
    @test [f.train_ids for f in folds] == [["d2","d4"],["d1","d3"]]
    @test fitpanel(reverse(cal);calibration_units=repeat(4:-1:1,2)).radius == b.radius
    fresh = [visit("new1",4),visit("new2",5)]
    check = assess_unit(b,fresh;unit=" 5 ")
    @test check.unit == "5" && check.ids == ["new1","new2"]
    @test check.scores == [4.,5.] && check.score == 5 && !check.covered && !check.failed
    @test assess_run(b,first(fresh);unit=5).covered
    @test run_interval(b,last(fresh);origin=1,unit=5).lower == [-4.]
    # Enumerate every held-out assignment and every attainable rank.
    # A perfect tie includes every boundary point.
    for k in 1:4, tie in (true,false)
        hits = count(1:5) do held
            others = filter(!=(held),1:5)
            band = fitpanel(panel(others;tie);calibration_units=repeat(others,2),level=k//5)
            @test band.rank == k
            assess_unit(band,panel([held];tie);unit=held).covered
        end
        @test hits == (tie ? 5 : k)
    end
    # Eight visits cannot supply eight independent scores.
    @test_throws ArgumentError fitpanel(cal;level=8//9)
    for labels in (nothing, [" left ",2,3,4,1,2,3,4], [1,2,3,4,1,2,3,3],
                   [1,2,3,4,1,2,3,missing], [1,2,3,4,1,2,3,"  "])
        @test_throws ArgumentError fitpanel(cal;calibration_units=labels)
    end
    @test_throws DimensionMismatch fitpanel(cal;training_units=[:a,:b])
    @test_throws ArgumentError fitpanel(cal;training_units=nothing)
    @test_throws ArgumentError fitpanel(cal;training_units=fill(:left,4))
    @test_throws ArgumentError fitpanel(cal;groups=tr)
    @test_throws ArgumentError fitpanel(cal;split=:chronological)
    for v in (nothing,true,0,-1,1,3,2.)
        @test_throws ArgumentError fitpanel(cal;visits=v)
    end
    for label in (nothing," left ",:right,1," 2 ",missing,false," ")
        @test_throws ArgumentError assess_unit(b,fresh;unit=label)
        @test_throws ArgumentError assess_run(b,first(fresh);unit=label)
        @test_throws ArgumentError run_interval(b,first(fresh);unit=label,origin=1)
    end
    for visits in (fresh[1:1],[fresh;visit("extra",1)],[first(fresh),first(dev)],
                   [first(fresh),first(cal)],[first(fresh),visit(" new1 ",2)],
                   [first(fresh),visit("short",2;n=4)])
        @test_throws ArgumentError assess_unit(b,visits;unit=5)
    end
    single = calibrate_runs(flat,dev,cal;horizon=1,level=4//5,groups=tr)
    @test single.scores == [1.,1.,3.,2.,0.5,2.,1.5,4.]
    @test_throws ArgumentError assess_unit(single,fresh;unit=5)
    @test_throws ArgumentError assess_run(single,first(fresh);unit=5)
    # Failed visits count against their unit. A successful visit of the
    # same unit cannot undo that failure or introduce a second rank.
    drive(id,x) = Experiment([0.,1.,1.],[1.,x,1.],1.;id)
    training = [drive("d$i",1.) for i in 1:4]
    calibration = [drive(i,i==1 ? 10. : 1.) for i in 1:8]
    limited(level) = calibrate_runs((linear=NARX([U(1)]),),training,calibration;
        horizon=1,limit=2.,level,training_units=tr,calibration_units=repeat(1:4,2),visits=2)
    @test_throws ArgumentError limited(4//5)
    issued = limited(3//5)
    @test isinf(first(issued.scores)) && count(isfinite,issued.scores) == 3
    failure = assess_unit(issued,[drive(9,1.),drive(10,10.)];unit=5)
    @test failure.failed && !failure.covered && isinf(failure.score)
    @test isfinite(first(failure.scores)) && isinf(last(failure.scores))
end

include(joinpath(@__DIR__,"..","examples","run_calibration_replay.jl"))
@testset "Balanced calibration replay" begin
    @test_throws ArgumentError CalibrationReplay.replay(0)
    @test_throws ArgumentError CalibrationReplay.replay(true)
    d,_ = CalibrationReplay.sample!(Ref(UInt32(418121)),1)
    @test length(d) == 38 && iszero(d.y[1,1:2]) && iszero(d.u[1,end-1:end])
    panel = CalibrationReplay.replay(1)
    @test panel.hits == [1,0,0]
    @test panel.linear == 0 && panel.quadratic == 1
    @test all(x -> ismissing(x.se),panel.coverage)
    @test [x.mean for x in panel.paired] == [0.,-1.,-1.]
    @test [x.mean for x in panel.halfwidth] ≈
        [0.2880013479177129,0.2880013479177129,0.16443288670488526]
end

@testset "Messages for unequal runs name a remedy that works" begin
    bench(i,n) = (u = sin.((1:n) .* (0.13+0.002i)); Experiment([0.;(1+0.02sin(i)) .* u[1:end-1]],u,0.1;id="run-$i",yunits="bar",unames=:valve))
    specs = (linear=NARX([constant(),U(1)]),)
    train, cal = [bench(i,60) for i in 1:4], [bench(i,60+i) for i in 5:13]
    text = try calibrate_runs(specs,train,cal;horizon=1); "" catch err; sprint(showerror,err) end
    @test occursin("65 to 73 samples",text)
    # Run the very call of the message.
    code = match(r"(Experiment\(d, 1:65\))",text)
    cut = Core.eval(@__MODULE__,Meta.parse("d -> $(code[1])"))
    band = calibrate_runs(specs,train,[Base.invokelatest(cut,d) for d in cal];horizon=1)
    @test band.samples == 65 && band.calibration_ids == ["run-$i[1-65]" for i in 5:13]
    @test_throws r"expected a run of 65 samples as in the calibration, got 80" assess_run(band,bench(20,80))
    @test_throws r"origins from 1 to 64, got a record of 65 and the origin 65" run_interval(band,bench(20,65))
    @test_throws r"8 independent calibration units are too few .* 9 for 9//10" calibrate_runs(specs,train,[bench(i,60) for i in 5:12];horizon=1)
end
