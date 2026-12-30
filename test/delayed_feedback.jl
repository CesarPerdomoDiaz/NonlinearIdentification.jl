using NonlinearIdentification, Test
include(joinpath(@__DIR__,"..","examples","delayed_feedback.jl"))

@testset "Delayed autoregressive closed-loop replay" begin
    r = DelayedFeedback.study()
    @info "Delivered feedback replay" r
    @test r.issued == 1264 && r.abstained == 8848
    @test r.rmse ≈ [0.1954337872174,0.1548442120754,0.1142353372241] atol=1e-10 rtol=0
    @test r.release ≈ [0.1931859609413,0.1132481541207,0.1132481541207] atol=1e-10 rtol=0
    @test r.checksum == 0x952acc13f0e21816
end

include(joinpath(@__DIR__,"..","examples","shared_feedback_qr.jl"))

@testset "Shared delayed feedback" begin
    r = DelayedFeedback.study(;shared=true)
    @info "Shared delivered replay $r"
    prepared = DelayedFeedback.study(;shared=true,prepared=true)
    @test prepared == r
    @info "Prepared replay $prepared"
    @test r.issued == 1264 && r.abstained == 8848
    @test r.rmse ≈ [0.1954337872174,0.1548442120754,0.1142353372241] atol=1e-10 rtol=0
    @test r.release ≈ [0.1931859609413,0.1132481541207,0.1132481541207] atol=1e-10 rtol=0
    @test r.checksum == 0x952acc13f0e21816
    for delta in (1e-6,0.), scaled in (false,true)
        a = SharedFeedbackQR.stress(delta,scaled)
        @info "Shared stress $a"
        @test SharedFeedbackQR.stress(delta,scaled;prepared=true) == a
        @test a.n == 616 && isfinite(a.gap)
        if scaled
            @test a.ranks == (iszero(delta) ? (2,2) : (18,18))
            @test a.mismatches == 0 && a.gap < 1e-10
            # Independent weighted dense fits in examples/verify_shared_feedback_qr.py
            @test a.digest == (iszero(delta) ? 0x25805ce42b0631eb : 0xc7782d2edf329534)
        end
    end
    for shared in (false,true)
        c = SharedFeedbackQR.costs(shared)
        @info "Shared state costs $c"
        @test c.bytes == (shared ? 11872 : 52864)
    end
end

include(joinpath(@__DIR__,"..","examples","feedback_selection.jl"))

@testset "Prepared FROLS paths and independent unit coverage" begin
    # Raw dense reference with explicit refits in feedback_sparse_offset.py.
    for (tiny,shift,expected) in ((false,2,0xf000d577826b8ec1),
                                 (true,2,0xaa7c7d28868fa7af),
                                 (false,0,0xb759696beef89830),
                                 (true,0,0x71d5111cf31cb11e))
        digest = FeedbackSelection.replay(tiny,shift)
        @info "Sparse replay tiny=$tiny shift=$shift digest=$(string(digest;base=16))"
        @test digest == expected
    end

    # Perturb all undelivered outputs and all commands beyond this origin.
    rng = Ref(UInt64(203))
    units = [SharedFeedbackQR.feedback_record(rng,128,0.3) for _ in 1:5]
    models = FeedbackSelection.train(units[1:4],0.)
    @test_throws ArgumentError FeedbackSelection.radii(models,units,0.)
    y,u = last(units)
    for a in 0:7
        m = models[a+1]
        y2,u2 = copy(y),copy(u)
        y2[65:end] .= NaN
        u2[65+a:end] .= NaN
        @test FeedbackSelection.issue(m,y2,u2,64,a) == FeedbackSelection.issue(m,y,u,64,a)
    end

    # Dense reconstruction in verify_feedback_selection.py, with independent
    # training, calibration and test units in every panel.
    r = FeedbackSelection.study()
    @info "Sparse coverage $r"
    @test r.changed == 1004
    @test r.whole == [114,0,117,115]
    @test r.point_all == [32,0,33,29]
    @test r.width ≈ [1.434257140712221,1.434257140712221,4.253619271566644,1.416914688355651] atol=1e-10 rtol=0
    @test r.point_width ≈ [0.8075562555059168,0.8075562555059168,3.698410152038921,0.7969695825526417] atol=1e-10 rtol=0
    @test r.point_coverage ≈ [0.9039713541666666,0.0006510416666667,0.8942057291666671,0.9055989583333333] atol=1e-12 rtol=0
end

include(joinpath(@__DIR__,"..","examples","bounded_feedback_offset.jl"))

@testset "Bounded command errors after selection" begin
    BF = BoundedFeedback
    z = ntuple(_ -> 0.,8)
    opposite = BF.Response(1.,(1.,-1.,0.,0.,0.,0.,0.,0.),z)
    @test BF.forecast_range(opposite,0.5) == (1.,1.)
    @test BF.forecast_range(opposite,0.5;varying=true) == (0.,2.)
    @test BF.limits(1.,1.,-1.,1.) == (-1.,1.25)
    @test_throws ArgumentError BF.forecast_range(opposite,-1.)
    @test_throws ArgumentError BF.forecast_range(opposite,Inf;varying=true)
    # Interior failure at delivery 64, age 7 in shifted panel 124.
    witness = BF.Response(-0.70045754,(0.69378238,0.,0.,0.,0.,0.,0.,0.),
                          (0.17556125,0.,0.,0.,0.,0.,0.,0.))
    grid,continuous = BF.union_scores(witness,0.,2.)
    @test grid <= 0.68158883 < continuous

    y,u = SharedFeedbackQR.first_run()
    d = Experiment(y,u,1.)
    for term in (U(1)*U(2),basis(:sine,sin,U(1)),U(2))
        spec = NARX([constant(),Y(1),term];warmup=8)
        @test_throws ArgumentError BF.command_terms(fitdirect(spec,d;horizon=3),0)
    end
    s = DelayedFeedback.spec(0)
    @test_throws ArgumentError BF.command_terms(fitdirect(s,d;horizon=3,preprocess=:standardize),0)
    m = fitdirect(s,d;horizon=3)
    @test_throws ArgumentError BF.command_terms(m,1)
    terms = BF.command_terms(m,0)
    curve = BF.response(m,terms,y,u,64,0)
    lo,hi = BF.forecast_range(curve,0.5;varying=true)
    for shift in (-0.5,0.,0.5)
        pred = FeedbackSelection.issue(m,y,u .+ shift,64,0)
        @test pred ≈ curve.value+sum(curve.linear)*shift+sum(curve.square)*shift^2 atol=1e-12
        @test lo-1e-12 <= pred <= hi+1e-12
    end

    # Independent NumPy reference in bounded_feedback_offset.py.
    # Rows are B = 0.1, 0.5, 2. Columns are documented in feedback_studies.md.
    cases = (
        (:base,[466 431 467 466 466 467 467; 466 92 468 466 466 468 468; 466 0 463 466 466 463 463],
         [1.440039246546 1.584237491875 1.584237491875;
          1.440039246546 2.167456308343 2.167456308343;
          1.440039246546 4.440276510381 4.440276510381]),
        (:shift,[467 431 464 467 467 464 464; 467 63 466 467 467 466 466; 467 0 464 473 472 464 464],
         [1.425770265034 1.572274990813 1.572274990813;
          1.425770265034 2.200615117839 2.200615117839;
          1.425770265034 6.409777535372 6.409777535372]),
        (:difference,[457 271 460 457 457 437 460; 457 0 467 459 459 383 467; 457 0 463 477 475 249 461],
         [0.358695370169 0.422083551800 0.432366319465;
          0.358695370169 0.787943325248 0.839016418746;
          0.358695370169 3.053545549771 3.260404888969]),
        (:mixed,[457 449 457 457 457 319 457; 457 415 455 457 457 0 455; 457 183 457 457 457 0 453],
         [0.623749937087 0.633375708456 0.749208476941;
          0.623749937087 0.672655285905 1.251702859340;
          0.623749937087 0.833129837525 3.153363284909]))
    for (mode,hits,widths) in cases
        r = BF.study(mode)
        @info "Bounded feedback $mode $r"
        @test r.hits == hits
        @test maximum(abs.(r.widths .- widths)) < 1e-9
        mode === :shift && @test r.misses == [(124,2.)]
    end
end

include(joinpath(@__DIR__,"..","examples","feedback_bias_change.jl"))

@testset "Piecewise constant command errors" begin
    J = JumpFeedback
    BF = BoundedFeedback
    toy = BF.Response(0.,(1.,-1.,1.,0.,0.,0.,0.,0.),ntuple(_ -> 0.,8))
    @test J.jump_range(toy,1.,1) == (-1.,1.)
    @test J.jump_range(toy,1.,2) == (-3.,3.)
    @test_throws ArgumentError J.jump_range(toy,1.,8)
    @test_throws ArgumentError J.jump_range(toy,0.5,-1)
    rng = Ref(UInt64(20261227))
    for _ in 1:32
        draw = () -> FeedbackBands.draw!(rng)
        r = BF.Response(draw(),ntuple(i -> draw(),8),ntuple(i -> draw(),8))
        low,high = fill(Inf,8),fill(-Inf,8)
        for mask in 0:127
            start = 1
            a = b = r.value
            for j in 1:8
                if j == 8 || isodd(mask >> (j-1))
                    u,v = BF.limits(0.,sum(r.linear[start:j]),sum(r.square[start:j]),0.5)
                    a += u
                    b += v
                    start = j+1
                end
            end
            h = count_ones(mask)+1
            low[h],high[h] = min(a,low[h]),max(b,high[h])
        end
        for k in 0:7
            a,b = J.jump_range(r,0.5,k)
            @test max(abs(a-low[k+1]),abs(b-high[k+1])) < 1e-11
        end
        @test collect(last(J.one_change(r,0.5,4))) ≈ collect(J.jump_range(r,0.5,1)) atol=1e-11
    end
    raw = J.replay()
    delta = J.replay(;difference=true)
    @info "Jump replay $raw $delta"
    @test raw.hits == [464 11 0 0; 512 452 285 285; 512 504 463 463; 512 504 463 463]
    @test delta.hits == [469 7 1 1; 512 464 259 30; 512 510 469 190; 512 511 508 467]
    @test raw.width ≈ [0.675428797203,1.120943935761,1.256977480436,1.256977480436] atol=1e-9 rtol=0
    @test delta.width ≈ [0.646036619118,1.119532235693,1.233508805155,1.370952703455] atol=1e-9 rtol=0
end

@testset "Training-only support size" begin
    rng = Ref(UInt64(987))
    ds = [Experiment(BoundedFeedback.simulate(rng,:mixed)...,1.;id=string(i)) for i in 1:40]
    @test_throws ArgumentError JumpFeedback.compare(vcat(ds[1:39],ds[1:1]),0.5)
    fold = JumpFeedback.prepare(ds[6:20])
    @test only(fold.scaling.ucenter) ≈ sum(sum(d.u) for d in ds[6:20])/(15*128) atol=1e-14
    @test only(fold.scaling.ycenter) ≈ sum(sum(d.y) for d in ds[6:20])/(15*128) atol=1e-14
    @test first(fold.plans).state.nrows == 15*118
    r = JumpFeedback.selection()
    @info "Jump selection $r"
    @test r.counts == [0 0 0 32 0; 16 15 1 0 0; 0 0 0 1 31]
    @test r.hits == [27,28,28]
    @test r.width ≈ [1.230833477931,1.171123964101,1.326014582116] atol=1e-9 rtol=0
    @test r.rmse ≈ [0.112256913479,0.186040305957,0.101563473153] atol=1e-9 rtol=0
end

include(joinpath(@__DIR__,"..","examples","jump_budget.jl"))

@testset "Whole-unit accuracy screening and acquisition budgets" begin
    @test JumpBudget.order.((19,20,38,39)) == (18,19,36,36)
    pilot = ones(19,6)
    pilot[:,5] .= 1.10
    pilot[1,5] = 2.
    @test JumpBudget.screen(4,5,pilot) == 4
    pilot[2,5] = 2.
    @test JumpBudget.screen(4,5,pilot) == 5
    @test_throws ArgumentError JumpBudget.screen(4,5,pilot[1:18,:])
    @test_throws ArgumentError JumpBudget.screen(4,5,fill(NaN,19,6))
    @test_throws ArgumentError JumpBudget.freeze(fill((id="reused",),39),0.5)

    # NumPy least-squares reference, one digit per panel per rule.
    function check_budget(r,decisions,hits,violations,width,rmse)
        @test [join(col) for col in eachcol(r.choices)] == decisions
        @test r.hits == hits
        @test r.violations == violations
        @test r.width ≈ width atol=1e-9 rtol=0
        @test r.rmse ≈ rmse atol=1e-9 rtol=0
    end
    check_budget(JumpBudget.study(:guard,20261229),
        ["33333333333333333333333333333333",
         "10011100200013001000110011100001",
         "55555555555555555555555555555553",
         "53553355555555555535355355533553",
         "55555555555555555555555555555555"],
        [30,29,27,28,28],
        [15,29,1,7,0],
        [1.259879707560,1.177599363354,1.338994330696,1.314562324393,1.343295112787],
        [0.110163087262,0.175335324627,0.099510338461,0.103425484028,0.098571831008])
    check_budget(JumpBudget.study(:grid,20261230),
        ["55353355535553553353355555355355",
         "54344344434443543443344444344344",
         "44444444444444444444444444444444",
         "55555555555555555555555555555555",
         "55555555555555555555555555555555"],
        [26,26,26,27,27],
        [8,11,6,0,0],
        [1.304634634949,1.256198968643,1.260887577137,1.333941414790,1.333941414790],
        [0.104097355836,0.107016902625,0.105318185522,0.100596503419,0.100596503419])
    check_budget(JumpBudget.study(:pilot,20261231),
        ["44434434344444544444344444444444",
         "45455555555555555555555545554545",
         "55555555555555555555555555555555",
         "44444444444444444444444444444444"],
        [29,29,29,29],
        [5,1,0,5],
        [1.273434532171,1.328856940793,1.334787836779,1.271863435667],
        [0.102803562507,0.101533774183,0.101388019583,0.103374168591])
    check_budget(JumpBudget.study(:budget,20270101),
        ["55555555555555555455545545555555",
         "55555555555555555455545545555555",
         "43344444444444544444443444554344",
         "44444444444444444444444444444444",
         "55555555555555555555555555555555",
         "44444344434444444343433433444434",
         "44444444444444444444444444444444",
         "55555555555555555555555555555555"],
        [28,28,29,29,30,28,28,29],
        [2,2,6,5,0,10,5,2],
        [1.335056788197,1.335056788197,1.291972253558,1.291666266904,1.357250560970,1.263394276785,1.270517240735,1.332676865063],
        [0.095757350221,0.095757350221,0.099617285667,0.098827337604,0.094783778591,0.103711495314,0.099874711662,0.095721130028])
    check_budget(JumpBudget.study(:budget,20270102;plant=:base),
        ["55555555555555555555555555555555",
         "55555555555555555555555555555555",
         "44554555455445454445454454554454",
         "44444444444444444444444444444444",
         "55555555555555555555555555555555",
         "44444454454444444544444444455454",
         "44444444444444444444444444444444",
         "55555555555555555555555555555555"],
        [29,29,30,31,30,29,29,29],
        [0,0,7,17,0,9,12,0],
        [2.364312547179,2.364312547179,2.326230876464,2.265816482271,2.378666326591,2.271511636545,2.259947037927,2.350793066759],
        [0.202751948069,0.202751948069,0.211855315728,0.223173868914,0.202751948069,0.218086221803,0.220722340696,0.201824378856])
end
