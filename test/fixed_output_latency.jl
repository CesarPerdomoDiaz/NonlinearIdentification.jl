using Test, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","fixed_output_latency.jl"))

@testset "Fixed feedback latency before selection and calibration" begin
    demo = FixedOutputLatency.demo()
    band,p = demo.band,demo.prediction
    selection = band.selection
    @test selection.chosen === :joint && selection.horizon == 3 && selection.warmup == 1
    @test only(selection.model.model.equations).coefficients ≈ [1.,2.] rtol=64eps(Float64)
    @test length(selection.history.joint.folds) == 2
    for fold in selection.history.joint.folds
        @test fold.validation_ids in (["T1-1","T1-2"],["T2-1","T2-2"])
        @test isdisjoint(fold.train_ids,fold.validation_ids)
        @test Set([fold.train_ids;fold.validation_ids]) == Set(band.training_ids)
        @test all(s -> s.n == 5 && s.nfinite == 5,fold.scores)
    end
    @test (band.samples,band.rank,band.visits) == (8,3,2)
    @test band.score_units == ["C1","C2","C3"]
    @test band.scores ≈ [1.,2.,3.] atol=64eps(Float64)
    @test band.radius ≈ 3. atol=64eps(Float64)
    @test (p.decision,p.target,p.delivered_at) == (5,7,8)
    @test p.interval.origin == 4 && p.interval.horizon == 3
    @test p.interval.status === :ok
    @test [only(p.interval.lower),only(p.interval.values),only(p.interval.upper)] ≈
          [4.,7.,10.] atol=128eps(Float64)

    # Independent reference on the acquisition clock. The physical horizon
    # is two. Target-relative lags 3 and 2 mean y[o-1] and u[o].
    layout = Experiment(zeros(3),zeros(3),.25)
    physical = DirectModel(fitted(NARX([Y(3),U(2)]),layout,[1.,2.]),2)
    y = [1.,2.,-1.,3.,2.,-3.]
    u = [9.,1.,0.,-1.,2.,-1.,0.]
    packet(t) = (;id="fresh-1",unit="fresh",y=y[1:t-1],u=u[1:t])
    for o in 2:6
        log = packet(o)
        d = FixedOutputLatency.received(log,o)
        @test vec(d.y) == y[1:o-1] && vec(d.u) == u[2:o]
        @test last(d.timestamps) == (o-1)*.25
        q = o == 5 ? p : FixedOutputLatency.issue(band,log,o)
        ref = forecast(physical,log.y,log.u;output_age=1)
        @test q.target == ref.target == o+2 && q.delivered_at == o+3
        @test q.interval.status === ref.status === :ok
        @test only(q.interval.values) ≈ y[o-1]+2u[o] atol=128eps(Float64)
        @test q.interval.values ≈ ref.values atol=128eps(Float64)
    end

    # A same-length acquisition log contains an undelivered output. Reject it
    # at the common adapter used by training, calibration and live issuance.
    a = packet(5)
    for wrong in ((;a...,y=y[1:5]),(;a...,y=y[1:3]),(;a...,u=u[1:6]))
        @test_throws DimensionMismatch FixedOutputLatency.received(wrong,5)
    end
    @test_throws ArgumentError FixedOutputLatency.received((;a...,y=[1.,missing,-1.,3.]),5)
    @test_throws ArgumentError FixedOutputLatency.issue(band,packet(7),7)
    @test_throws ArgumentError FixedOutputLatency.issue(band,(;a...,unit="T1"),5)
    @test_throws ArgumentError FixedOutputLatency.issue(band,(;a...,unit="C3"),5)
    @test_throws ArgumentError FixedOutputLatency.issue(band,(;a...,id="C1-1"),5)
    println("Chosen ",selection.chosen,", unit maxima ",band.scores,", tick ",p.decision,
            ", target ",p.target,", receipt ",p.delivered_at,", interval ",
            (only(p.interval.lower),only(p.interval.values),only(p.interval.upper)))
end
