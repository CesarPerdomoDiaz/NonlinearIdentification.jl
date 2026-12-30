using NonlinearIdentification, Test, Random
include(joinpath(@__DIR__,"..","examples","run_bands.jl"))

@testset "Run-level bands after direct selection" begin
    function trial(i,value;length=5)
        y = zeros(2,length)
        y[1,1:2] .= 1000  # Before the first eligible target.
        y[2,end] = 2value
        Experiment(y,1.;id=i,yunits=["V","mm"])
    end
    train = [trial(i,0) for i in 1:3]
    cal = [trial(i+3,i) for i in 1:9]
    choices = (fixed=NARX([[constant()],[constant()]]),)
    fitband(c;kw...) = RunBands.calibrate(choices,train,c;horizon=2,scales=[0.5,2.],kw...)
    b = fitband(cal)
    @test b.rank == 9
    @test !hasproperty(b,:point_radii)
    both = fitband(cal;pointwise=true)
    @test both.scores == b.scores && both.widths == b.widths
    @test both.point_radii == [0.,0.,9.]
    @test RunBands.interval(both,trial("new",5);origin=1).point_upper == [0.,0.]
    @test RunBands.interval(both,trial("new",5);origin=3).point_lower == [-4.5,-18.]
    miss = RunBands.assess(both,trial("new",10))
    @test miss.point_hits == miss.simultaneous_hits == [true,true,false]
    # At rank eight the two peaks occur on different calibration runs.
    disjoint = deepcopy(cal)
    for (i,d) in enumerate(disjoint)
        d.y[2,3] = 2*(10-i)
    end
    alt = fitband(disjoint;pointwise=true,level=0.8)
    @test alt.radius == 9 && alt.point_radii == [8.,0.,8.]
    fresh = RunBands.assess(alt,trial("new",9))
    @test fresh.covered && !all(fresh.point_hits)
    @test b.scores == collect(1:9)
    @test b.widths == [4.5,18.]
    @test RunBands.assess(b,trial("new",9)).covered
    @test !RunBands.assess(b,trial("new",10)).covered
    @test !RunBands.assess(b,trial("new",10)).failed
    @test RunBands.interval(b,trial("new",5);origin=3).lower == [-4.5,-18.]
    @test RunBands.interval(b,trial("new",5);origin=1).target == 3
    @test fitband(reverse(cal);level=0.8).radius == 8
    # With distinct scores, exactly 9 of 10 possible test assignments pass.
    # Ties on the boundary can increase this count.
    for data in (collect(1:10),fill(4,10))
        runs = [trial(i+3,v) for (i,v) in enumerate(data)]
        accepted = count(eachindex(runs)) do i
            band_i = fitband(runs[eachindex(runs) .!= i])
            RunBands.assess(band_i,runs[i]).covered
        end
        @test accepted == (allequal(data) ? 10 : 9)
    end
    @test_throws ArgumentError fitband(cal[1:8])
    @test_throws ArgumentError fitband([cal[1:8];first(train)])
    @test_throws ArgumentError fitband([cal[1:8];first(cal)])
    @test_throws ArgumentError fitband([cal[1:8];trial("short",2;length=4)])
    @test_throws ArgumentError RunBands.assess(b,first(cal))
    @test_throws ArgumentError RunBands.assess(b,first(train))
    @test_throws ArgumentError RunBands.assess(b,trial("long",6;length=6))
    @test_throws ArgumentError RunBands.interval(b,trial("new",1);origin=4)

    rng = MersenneTwister(78)
    samples = [RunBands.unit(rng,i) for i in 1:18]
    options = (linear=NARX([constant(),U(1)]),full=NARX([constant(),U(1),U(1)^2]))
    band(ds) = RunBands.calibrate(options,samples[1:8],ds;horizon=2,preprocess=:standardize)
    a = band(samples[9:17])
    held = deepcopy(samples[9:17])
    first(held).y[1,end] += 1e5
    z = band(held)
    @test z.radius > 1e4 && a.radius < 10
    @test a.selection.chosen == z.selection.chosen
    @test a.selection.model.scaling.ycenter == z.selection.model.scaling.ycenter
    @test equation(a.selection.model) == equation(z.selection.model)
    d = last(samples)
    p = RunBands.interval(a,d;origin=12)
    d.y[:,13:end] .+= 50
    d.u[:,13:end] .-= 10
    @test p == RunBands.interval(a,d;origin=12)

    # Count failed runs as infinite instead of silently removing them.
    one(i,u) = Experiment([0.,1.,1.],[u,1.,1.],1.;id=i)
    points = [one(i,1.) for i in 1:12]
    points[3] = one(3,10.)
    simple(level) = RunBands.calibrate((gain=NARX([U(1)]),),points[1:2],points[3:12];
                                        horizon=1,level,limit=2.)
    c = simple(0.8)
    @test isinf(first(c.scores)) && isfinite(c.radius)
    @test RunBands.assess(c,one(13,10.)).failed
    @test !RunBands.assess(c,one(13,10.)).covered
    @test_throws ArgumentError simple(0.9)
    cmp = RunBands.calibrate((gain=NARX([U(1)]),),points[1:2],points[3:12];
                             horizon=1,level=0.8,limit=2.,pointwise=true)
    failed = RunBands.assess(cmp,one(13,10.))
    @test failed.failed && !any(failed.point_hits) && !any(failed.simultaneous_hits)
end

include(joinpath(@__DIR__,"..","examples","feedback_bands.jl"))

@testset "Saturated feedback and batch deletion against NumPy" begin
    # Regenerate with python examples/verify_feedback_bands.py.
    # Rows are matched/shifted. Columns are simultaneous/pointwise.
    r = FeedbackBands.study()
    @info "Feedback bands" r
    @test r.checksum == 0x826e0394e9e51657
    @test (r.quadratic,r.changes,r.unstable) == (156,329,255)
    @test r.complete == [446 31; 508 3]
    @test r.targets == [22964 20535; 23036 19937]
    @test r.clipped == [3149,2394]
    @test r.widths ≈ [1.16272503,0.46727637] atol=1e-8
    @test r.maxdiff < 1e-10
end
