module ForecastContractTests

using Test, NonlinearIdentification

@testset "Issued times survive conversion to the trial clock" begin
    t = Int64(2)^53
    d = Experiment(zeros(5),ones(5),4.; id="clock",timestamps=t .+ [0,4,8,12,16])
    m = Model(NARX([U(1)]),d,[1.])
    fixed(at) = InputPlan(fill(3.,5),4.; id=d.id,issued_at=at)
    issues(at) = InputPlan(NamedTuple[(origin=1,issued_at=at,values=[3.]),
                                    (origin=2,issued_at=d.timestamps[2],values=[4.]),
                                    (origin=3,issued_at=d.timestamps[3],values=[5.])],4.;id=d.id)
    for make in (fixed,issues)
        for at in (t+1, big(t)+1, nextfloat(BigFloat(t)), big(t)+1//big(8),
                   BigFloat("1e-1000"), -(big(10)^400), big(10)^400, NaN, Inf)
            @test_throws ArgumentError make(at)
        end
        for at in (-Inf, -Inf32, t, big(t), BigFloat(t), big(3)//big(8), 0.125f0)
            plan = make(at)
            @test first(plan.issued_at) == at
            @test predict(m,d;horizon=2,plan).values[1,3] == 3.
        end
        @test_throws ArgumentError predict(m,d;horizon=2,plan=make(t+2))
    end
    for o in (true,false,-1,big(typemax(Int))+1)
        @test_throws ArgumentError InputPlan([(origin=o,issued_at=0.,values=[1.])],1.;id="clock")
    end
    @test InputPlan([(origin=0,issued_at=-Inf,values=[1.])],1.;id="clock").index == Dict(0=>1)
    # Conversion may never widen the accepted release window or round
    # a valid upper bound up to the forbidden half-period boundary.
    short = Experiment(zeros(3),ones(3),1.;id="short")
    one = Model(NARX([U(1)]),short,[1.])
    for boundary in (0.25,0.5)
        tol = prevfloat(BigFloat(boundary))
        plan(at) = InputPlan(ones(3),1.;id=short.id,issued_at=at,clock_tolerance=tol)
        @test plan(boundary).clock_tolerance == prevfloat(boundary)
        @test_throws ArgumentError predict(one,short;horizon=2,plan=plan(boundary))
        @test predict(one,short;horizon=2,plan=plan(prevfloat(boundary))).lateness == prevfloat(boundary)
    end
end

@testset "Only consumed future values promote arithmetic" begin
    for x in (1f-25, 2f0, 1f20)
        d = Experiment(zeros(Float32,6),fill(x,6),1.;id="d")
        m = Model(NARX([U(1)^2]),d,Float32[1.])
        unused = InputPlan([missing],1.;id=d.id,issued_at=100.)
        @test eltype(only(unused.blocks)) == Float64
        for (a,b) in ((predict(m,d),predict(m,d;plan=unused)),
                      (forecast(m,d;horizon=1),forecast(m,d,unused;horizon=1)))
            @test a.input_leads == b.input_leads == [0]
            @test eltype(a.values) == eltype(b.values) == Float32
            @test isequal(a.values,b.values) && a.valid == b.valid
            @test a.status == b.status == (x == 1f20 ? :diverged : :ok)
            @test a.first_invalid == b.first_invalid && a.failed_step == b.failed_step
            @test b.mode == :forecast && b.evidence == :plan && iszero(b.lateness)
        end
        a,b = scorecard(m,d;plans=unused,horizons=1,simulation=false)
        @test (a.status,a.nfinite,a.rmse) == (b.status,b.nfinite,b.rmse)
        @test_throws ArgumentError predict(m,d;plan=InputPlan([99.],1.;id="other",issued_at=0.))
    end
    d = Experiment(zeros(Float32,5),ones(Float32,5),1.;id="live")
    m = Model(NARX([U(1)^2]),d,Float32[1.])
    used = InputPlan(fill(1e20,7),1.;id=d.id,issued_at=-Inf)
    for p in (predict(m,d;horizon=2,plan=used), forecast(m,d,used;horizon=2))
        @test p.input_leads == [1] && p.status === :ok
        @test eltype(p.values) === Float64 && p.values[1,end] ≈ 1e40
    end
end

@testset "Channel order survives named metadata" begin
    d = Experiment([1. 2. 3. 4.; 4. 3. 2. 1.], [1. 2. 3. 4.; 4. 5. 6. 7.],1.;
                   id="two",ynames=(:travel,:speed), unames=(:voltage,:flow),
                   yunits=("mm","mm/s"),uunits=("V","L/min"))
    fixed(source) = InputPlan(d.u,d.Ts; id=d.id,issued_at=-Inf,unames=d.unames,uunits=d.uunits,source)
    eachissue(source) = InputPlan([(origin=2,issued_at=1.,values=d.u[:,3:3])],d.Ts;
                                  id=d.id,unames=d.unames,uunits=d.uunits,source)
    for make in (fixed,eachissue)
        @test make(:scheduled).source == [:scheduled,:scheduled]
        for good in ((voltage=:scheduled,flow=:forecast), (:scheduled,:forecast),
                     [:scheduled,:forecast], (v for v in (:scheduled,:forecast)))
            @test make(good).source == [:scheduled,:forecast]
        end
        for bad in ((flow=:forecast,voltage=:scheduled),(voltage=:scheduled,other=:forecast),
                    Set([:scheduled,:forecast]),[:scheduled :forecast],Dict(:flow=>:forecast))
            @test_throws ArgumentError make(bad)
        end
    end
    spec = NARX([U(1)])
    @test_throws ArgumentError Model(spec,d,(speed=[20.],travel=[10.]))
    @test_throws ArgumentError Model(spec,d,(travel=[10.],height=[20.]))
    for b in ((travel=[10.],speed=[20.]), ([10.],[20.]), [[10.],[20.]])
        @test predict(Model(spec,d,b),d).values[:,2] == [10.,20.]
    end
    @test_throws ArgumentError NARX(ylags=(speed=[1],travel=[2]))
    @test_throws ArgumentError NARX(ulags=(flow=[1],voltage=[2]))
    # No record exists when the dictionary is declared. Extract ordered lags.
    by_input = (flow=[1],voltage=[2])
    lags = [by_input[Symbol(name)] for name in d.unames]
    dict = NARX(ylags=Int[],ulags=lags,basis=PolynomialBasis(1;intercept=false))
    m = Model(dict,d,[[1.,1.],[2.,2.]])
    @test [r.max_lead for r in input_requirements(m;horizon=2)] == [0,1]
    @test predict(m,d;horizon=2,plan=eachissue((voltage=:scheduled,flow=:forecast))).values[:,4] == [8.,16.]
end

@testset "Scaling contracts are symmetric and enforced at use" begin
    d = Experiment(1.:10.,1.:10.,1.;id="units",yunits="W",uunits="V")
    good = fit_scaling(d)
    z = apply_scaling(good,d)
    @test undo_scaling(good,z).u ≈ d.u
    m = fitdirect(NARX([constant(),U(1)]),d;horizon=1,preprocess=:standardize)
    for (field,values) in ((:yscale,(-1.,0.,Inf,NaN)),(:uscale,(-Inf,0.,-1.,NaN)),
                           (:ycenter,(Inf,NaN)),(:ucenter,(-Inf,NaN)))
        for v in values
            bad = deepcopy(m)
            getfield(bad.scaling,field)[1] = v
            @test_throws ArgumentError apply_scaling(bad.scaling,d)
            @test_throws ArgumentError undo_scaling(bad.scaling,z)
            @test_throws ArgumentError forecast(bad,d)
            @test_throws ArgumentError forecast(bad,d.y,d.u)
            @test_throws ArgumentError predict(bad,d)
            @test_throws ArgumentError scorecard(bad,d)
        end
    end
    for field in (:yscale,:uscale,:ycenter,:ucenter)
        s = deepcopy(good)
        empty!(getfield(s,field))
        @test_throws ArgumentError apply_scaling(s,d)
    end
    tiny = deepcopy(good)
    tiny.uscale[1] = nextfloat(0.)
    @test_throws EstimationError apply_scaling(tiny,d)
    @test only(forecast(m,d).values) ≈ 11.
end

@testset "Tuning snapshots mutable dictionaries and selectors" begin
    data = [Experiment(collect(0.:11.).^2,1.:12.,1.;id=i) for i in 1:3]
    fn = let scale = Ref(1.0)
        x -> scale[] * x
    end
    term = basis(:gain,fn,U(1)^2)
    spec = NARX([term,U(1)])
    opt = FROLS(max_terms=1,forced=[1],forbidden=[2])
    roster = (physical=(spec,opt),)
    result = tune(roster,data;objective=:prediction)
    @test result.best == 1
    # Change both the outer declaration and a nested product after tuning.
    term.args[1].args[1] = U(9)
    spec.terms[1][1] = constant()
    push!(spec.contemporaneous,1)
    opt.forced[1] = 2
    opt.forbidden[1] = 1
    for (candidate,selector) in (result.chosen,result.history[1].candidate)
        @test candidate.warmup == 1 && isempty(candidate.contemporaneous)
        @test candidate.terms[1][1].f === fn
        @test candidate.terms[1][1].args == [U(1)^2]
        @test selector.forced == [1] && selector.forbidden == [2]
        refit = fit(candidate,data,selector)
        @test only(input_requirements(refit)).lags == [1]
        @test only(metrics(predict(refit,data[1]),data[1])).rmse < 1e-10
    end
    # A caller editing the winner for a new refit cannot rewrite the audit.
    result.chosen[1].terms[1][1].args[1] = U(3)
    empty!(result.chosen[2].forced)
    saved, constraints = result.history[1].candidate
    @test saved.terms[1][1].args == [U(1)^2] && constraints.forced == [1]
    # Iterative estimates carry a nested selector even for a failed fold.
    selector = FROLS(max_terms=1,forced=[1])
    trial = tune([(NARX([U(1),E(1)]),ELS(;selector,maxiter=2))],data;objective=:prediction)
    empty!(selector.forced)
    @test only(trial.history).candidate[2].selector.forced == [1]
end

@testset "Decision clocks preserve issue order and the exact age limit" begin
    y = zeros(5)
    u = ones(5)
    for stamps in ([1//10 + i//2 for i in 0:4],
                   [BigFloat(2)^31 - 2.0^-28 + i/2 for i in 0:4])
        # Rounding the first origin up would let the issue through.
        released = Float64(first(stamps))
        @test first(stamps) < released
        @test_throws ArgumentError Experiment(y,u,0.5;timestamps=stamps)
        @test_throws ArgumentError split_gaps(y,u,0.5;timestamps=stamps)
        @test_throws ArgumentError align_input(stamps,[released],[1.];received_at=[released],max_age=1)
        localtime = stamps .- first(stamps)
        d = Experiment(y,u,0.5;timestamps=localtime)
        @test d.timestamps == (0:4) ./ 2
        m = Model(NARX([U(1)]),d,[1.])
        delay = Rational{BigInt}(released) - Rational{BigInt}(first(stamps))
        plan = InputPlan(u,0.5;id=d.id,issued_at=Float64(delay))
        @test_throws ArgumentError predict(m,d;horizon=2,plan)
    end
    bad = Any[0.,missing,1.,NaN,Inf]
    @test [r.index for r in split_gaps(y,u,0.5;timestamps=bad).dropped] == [2,4,5]
    # Both signs of the clock origin, including a decision across zero.
    for (a,t) in ((prevfloat(0.125),0.375),(-0.375,-prevfloat(0.125)),
                  (-0.25,eps(0.125)/2),(0.125,0.375),(nextfloat(0.0625),0.3125))
        limit = 0.25
        exact = Rational{BigInt}(t) - Rational{BigInt}(a)
        @test t-a == limit
        for bound in (limit, BigFloat(limit)+big(2.0)^(-58), BigFloat(limit)-big(2.0)^(-58))
            packet = align_input([t],[a],[7.];received_at=[t],max_age=bound)
            @test only(packet.age) == limit
            @test only(packet.status) == (exact <= bound ? :ok : :stale)
            @test ismissing(only(packet.values)) == (exact > bound)
        end
        d = Experiment(zeros(3),ones(3),0.75;timestamps=a .+ 0.75 .* (0:2))
        m = Model(NARX([U(1)]),d,[1.])
        opts = (;id=d.id,clock_tolerance=limit)
        for plan in (InputPlan(fill(7.,3),d.Ts;issued_at=t,opts...),
                     InputPlan([(origin=1,issued_at=t,values=[7.])],d.Ts;opts...))
            if exact > limit
                @test_throws ArgumentError predict(m,d;horizon=2,plan)
                @test_throws ArgumentError scorecard(m,d;horizons=2,plans=plan,simulation=false)
            else
                replay,issued = scorecard(m,d;horizons=2,plans=plan,simulation=false)
                @test replay.clock_tolerance == replay.lateness == 0
                @test issued.clock_tolerance == issued.lateness == limit
                @test :late_inputs in issued.warnings && issued.rmse == 7
            end
        end
    end
end

@testset "Two single-run imports cannot trade scores or plans" begin
    fragment(run,x;kw...) = only(split_gaps(fill(x,6),fill(x,6),0.25;
                                           runs=fill(run,6),kw...).records)
    a,b = fragment(:rigA,1.),fragment("rigB",2.)
    @test a.id == "rigA[1-6]" && b.id == "rigB[1-6]"
    @test fragment(:rigA,1.;id=" trial ").id == "trial[1-6]"
    multi = split_gaps(ones(6),nothing,1.;runs=Any[true,true,true,1,1,1])
    @test [d.id for d in multi.records] == ["true[1-3]","1[4-6]"]
    @test [d.id for d in split_gaps(ones(6),nothing,1.;runs=repeat(["A1","B1"];inner=3)).records] == ["A1[1-3]","B1[4-6]"]
    m = Model(NARX([U(1)]),a,[1.])
    plan = InputPlan(a.u,a.Ts;id=a.id,issued_at=-Inf)
    p = predict(m,a;horizon=2,plan)
    @test only(metrics(p,a)).rmse == 0
    @test_throws ArgumentError metrics(p,b)
    @test_throws ArgumentError predict(m,b;horizon=2,plan)
    for id in (nothing,missing,"",1.5)
        @test_throws ArgumentError InputPlan(a.u,a.Ts;id,issued_at=-Inf)
        @test_throws ArgumentError InputPlan([(origin=1,issued_at=0.,values=[1.])],a.Ts;id)
    end
end

@testset "Spreadsheet equipment identifiers stay together" begin
    ds = [Experiment(collect(1.:6.),0.25;id=i) for i in 1:4]
    spec = NARX([constant()])
    cv(labels) = tune([(spec,LeastSquares())],ds;objective=:prediction,groups=labels)
    for groups in (Any[5.0,"5",6.0,"6.0"],Any[5f0,Symbol("5.0"),6,6],
                   Any[1.0,true,2.0,2.0],[-0.0,0.0,1.0,1.0])
        @test_throws ArgumentError cv(groups)
        @test_throws ArgumentError compare_direct((;spec),ds;groups,horizon=1)
    end
    for groups in ([5.,5.,6.,6.],Any[5,5.,6,6.],["5","5","6","6"])
        @test [f.validation for f in cv(groups).folds] == [[1,2],[3,4]]
    end
end

@testset "Multirate inputs through a physical two-step handoff" begin
    grid = (0:47) ./ 8
    fast = (-1:94) ./ 16
    slow = (0:23) ./ 4
    voltage = Float64[mod(7i,17)-8 for i in eachindex(fast)]
    inlet = Union{Float64,Missing}[20+mod(5i,13) for i in eachindex(slow)]
    inlet[14] = missing
    ready = collect(slow .+ 1/32)
    ready[7] += 1/2   # after packet 8, never eligible
    v = align_input(grid,fast,voltage;received_at=fast .+ 1/64,max_age=1/8)
    z = align_input(grid,slow,inlet;received_at=ready,max_age=1/4)
    @test v.source == 1:2:95
    @test z.status[1] == :unavailable && z.source[18] == 9
    @test findall(==(:stale),z.status) == [14,15]
    @test findall(==(:invalid),z.status) == [28,29]
    # Generate targets from the two raw indices independently of align_input.
    y = zeros(2,length(grid))
    for k in 2:length(grid)-2
        x, w = voltage[2k-1], coalesce(inlet[k÷2],0.)
        y[:,k+2] = [110 + 1.5x + 0.25w, 4 - 0.125x + 0.5w]
    end
    u = permutedims(hcat(v.values,z.values))
    function fragments(id)
        split_gaps(y,u,1/8;id,timestamps=grid,ynames=(:pressure,:flow),
                   yunits=("kPa","L/s"),unames=(:drive,:inlet),uunits=("V","kPa"))
    end
    a = fragments("bench-A")
    @test a.ranges == [2:13,16:27,30:48]
    d = last(a.records)
    m = fitdirect(NARX([constant(),U(1,1),U(1,2)]),a.records[1:2];
                  horizon=2,preprocess=:standardize)
    @test all(r -> r.max_lead == 0,input_requirements(m))
    @test m.scaling.ycenter ≈ vec(sum(y[:,[2:13;16:27]];dims=2)) ./ 24
    p = predict(m,d)
    @test p.initialization == 2 && p.yunits == ["kPa","L/s"]
    @test p.values[:,3:end] ≈ y[:,32:48] atol=1e-11 rtol=0
    @test_throws ArgumentError metrics(p,last(fragments("bench-B").records))
    # Both outputs are still in transit. Only the two delivered inputs matter.
    @test forecast(m,zeros(2,0),d.u[:,1:1];output_age=1).values ≈ y[:,32]
    needs_y = fitdirect(NARX([Y(1)]),a.records[1:2];horizon=2)
    @test forecast(needs_y,d;origin=1,output_age=1).status == :unavailable
    mktempdir() do dir
        file = joinpath(dir,"multirate.toml")
        save_model(file,m)
        loaded = load_model(file)
        @test equation(loaded) == equation(m)
        rows = scorecard(loaded,d)
        @test [r.unit for r in rows] == ["kPa","L/s"]
        @test all(r -> r.rmse < 1e-11 && r.n == 17 && r.lateness == r.clock_tolerance == 0,rows)
    end
end

end
