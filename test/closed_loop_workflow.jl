using Test, LinearAlgebra, NonlinearIdentification
include(joinpath(@__DIR__, "..", "examples", "closed_loop_workflow.jl"))

@testset "Closed loop with an assigned reference" begin
    C = ClosedLoopWorkflow
    logs = C.example_logs()
    held = "delay-0-12"
    h = 8
    audit = C.assess(logs; held, horizon=h)
    final = audit.outer
    fitdata = [x.record for x in logs[1:6]]
    d = logs[7].record
    b(m) = only(m.equations).coefficients

    @testset "Groups and information at selection" begin
        @test final.controller == held
        @test final.train_ids == getproperty.(fitdata, :id)
        @test final.test_ids == ["panel-7", "panel-8"]
        @test length(audit.inner) == 3
        @test sort(reduce(vcat, [f.test_ids for f in audit.inner])) == final.train_ids
        for f in audit.inner
            @test isempty(intersect(f.train_ids, f.test_ids))
            @test Set([f.train_ids; f.test_ids]) == Set(final.train_ids)
            @test all(x -> (x.record.id in f.test_ids) == (x.controller == f.controller), logs)
            @test f.result.iv.nrows == 4 * (1500-3)
        end
        for x in logs
            u, r, y = x.record.u[1,:], x.record.u[2,:], vec(x.record.y)
            @test u[1:end-1] == clamp.(r[1:end-1] .- 0.55 .* y[1:end-1], -1., 1.)
        end
        @test audit.selected == (audit.mse.linear_ls <= audit.mse.ls ? :linear_ls : :ls)
        changed = deepcopy(logs)
        changed[end].record.y .+= 10.
        changed[end].record.u[2,:] .*= -1.
        other = C.assess(changed; held, horizon=h)
        @test other.mse == audit.mse
        @test other.selected == audit.selected
        @test b(other.outer.result.iv.model) == b(final.result.iv.model)
        @test last(other.outer.origins).rmse != last(final.origins).rmse
        @test other.outer.strength[end].by_term != final.strength[end].by_term
        # A long run split into fragments must still count only once.
        score(id, n, e) = (model="ls", horizon=1, trial=id, n=n, nfinite=n, rmse=e, status=:ok)
        parts = (origins=[score("a",1,2.), score("b",3,4.), score("c",1,5.)],
                 runs=Dict("a"=>"one", "b"=>"one", "c"=>"two"))
        @test C.prediction_loss(parts, "ls") == ((4+3*16)/4 + 25) / 2

        @test_throws ArgumentError C.assess(logs; held="unknown")
        @test_throws ArgumentError C.assess(logs[1:4]; held=logs[1].controller)
        @test_throws ArgumentError C.assess([logs; logs[1]]; held)
        @test_throws ArgumentError C.assess(logs; held, horizon=1)
        @test_throws ArgumentError C.assess(logs; held, horizon=1498)
        cross = copy(logs)
        cross[end] = merge(cross[end], (run=logs[1].run,))
        @test_throws ArgumentError C.assess(cross; held)
        wrong = deepcopy(logs)
        reverse!(wrong[end].record.unames)
        @test_throws ArgumentError C.assess(wrong; held)
        wrong = deepcopy(logs)
        wrong[end].record.uunits[1] = "A"
        @test_throws ArgumentError C.assess(wrong; held)
        wrong = deepcopy(logs)
        wrong[end].record.availability[1] = :scheduled
        @test_throws ArgumentError C.assess(wrong; held)
    end

    @testset "Physical coefficients and held first stage" begin
        a = final.result
        # Independently stack raw lag windows, never crossing a run boundary.
        function manual(t)
            yt, ut, rt = vec(t.y), t.u[1,:], t.u[2,:]
            k = 3:length(t)-1
            regressors = hcat(yt[k], ut[k], ut[k].^2)
            instruments = hcat(rt[k], rt[k .- 1], rt[k .- 2], rt[k].^2, ones(length(k)))
            regressors, instruments, yt[k .+ 1]
        end
        stack(i) = reduce(vcat, [manual(t)[i] for t in fitdata])
        X, Z, y = stack(1), stack(2), stack(3)
        @test a.x.nrows == a.z.nrows == a.iv.nrows == size(X,1) == 8982
        @test a.x.rank == 3 && a.z.rank == a.iv.instrument_rank == 5
        @test a.iv.warmup == a.short.warmup == a.x.warmup == a.z.warmup == 3
        @test b(a.models.ls) ≈ X \ y atol=2e-12
        G = Z \ X
        @test b(a.models.iv) ≈ (Z * G) \ y atol=2e-12
        @test b(a.models.linear_ls) ≈ X[:,1:2] \ y atol=2e-12
        @test b(a.models.linear_iv) ≈ (Z * G[:,1:2]) \ y atol=2e-12
        @test a.iv.strength ≈ minimum(svdvals(svd(Z).U' * svd(X).U)) atol=2e-12
        V, W, _ = manual(d)
        @test size(X,1) == 6 * size(V,1)
        stage = C.first_stage(fitdata)
        @test stage.center .* stage.sx ≈ sum(X; dims=1) ./ size(X,1)
        B = V .- sum(X; dims=1) ./ size(X,1)
        E = V - W * G
        one = first(final.strength)
        @test one.trial == d.id && one.n == size(V,1)
        @test one.by_term ≈ [1 - sum(abs2, E[:,j])/sum(abs2, B[:,j]) for j in 1:3]
        # Independent oracle on a well-conditioned fixture only.
        @test one.worst ≈ 1 - maximum(eigvals(Symmetric(E'E), Symmetric(B'B))) atol=2e-12
        @test one.worst <= minimum(one.by_term)
        # Reversing the held reference breaks the transported first stage.
        reversed = deepcopy(d)
        reversed.u[2,:] .*= -1.
        @test C.relevance(stage, reversed).worst < 0
        # Changing reference units should leave the projection unchanged.
        scaled = deepcopy(fitdata)
        foreach(t -> t.u[2,:] .*= 1e-12, scaled)
        probe = deepcopy(d)
        probe.u[2,:] .*= 1e-12
        converted = C.relevance(C.first_stage(scaled), probe)
        @test converted.by_term ≈ one.by_term atol=2e-12
        @test converted.worst ≈ one.worst atol=2e-12
        flat = Experiment(zeros(9), zeros(2,9), 1.)
        @test ismissing(C.relevance(stage, flat).worst)
        centered = merge(stage, (center=zeros(1,3),))
        @test all(ismissing, C.relevance(centered, flat).by_term)
        @test_throws EstimationError C.estimate(flat)
        @test_throws EstimationError C.estimate(fitdata; min_strength=1.)
        @test_throws EstimationError C.estimate(Experiment(d.y[:,1:8], d.u[:,1:8], d.Ts))
        # A scalar projected condition is one even at a numerically spurious angle.
        ortho = Experiment([0.,1.,-1.], [1. 1. 0.; 1. -1. 0.], 1.)
        @test_throws EstimationError fitiv(NARX([U(1)]), ortho;
                                            instruments=[U(1,2)], rtol=C.RTOL)
        ctrl = C.negative_control()
        @test b(ctrl.clean.models.ls) == b(ctrl.contaminated.models.ls)
        @test b(ctrl.clean.models.iv) != b(ctrl.contaminated.models.iv)
        @test ctrl.contaminated.iv.instrument_rank == 5
    end

    @testset "Common origins, common targets, and one free path" begin
        @test length(final.origins) == 2*4*2
        @test length(final.targets) == 2*4*3
        @test all(s -> s.nfinite == s.n == 1490 && s.mode == :replay &&
                  s.first_target-s.horizon == 3 && s.last_target-s.horizon == 1500-h &&
                  s.input_leads == [s.horizon-1,0] &&
                  (:measured_inputs in s.warnings) == (s.horizon > 1), final.origins)
        @test all(s -> s.first_target == 3+h && s.last_target == 1500, final.targets)
        model = final.result.models.iv
        a, c, q = b(model)
        function path(origin, target)
            value = d.y[1,origin]
            for k in origin:target-1
                u = d.u[1,k]
                value = a*value + c*u + q*u^2
            end
            value
        end
        p = predict(model, d; horizon=h)
        for t in (3, 60, 101, length(d)-h)
            s = simulate(model, d.u[:,1:t+h]; history=prefix(d,t))
            @test p.values[1,t+h] ≈ path(t,t+h) atol=2e-12
            @test p.values[1,t+h] ≈ s.values[1,t+h] atol=2e-12
        end
        for row in final.targets
            row.trial == d.id && row.model == "iv" || continue
            targets = row.first_target:row.last_target
            origin(k) = row.evaluation == :simulation ? 3 : k-row.horizon
            expected = [path(origin(k), k) - d.y[1,k] for k in targets]
            @test row.rmse ≈ norm(expected)/sqrt(length(expected)) atol=2e-12
        end
        fail = C.assess(logs; held, horizon=h, limit=1e-12)
        @test isnothing(fail.selected)
        @test all(isinf, fail.mse)
        @test any(s -> s.status == :diverged && s.nfinite < s.n && isinf(s.rmse),
                  fail.outer.targets)
    end
end
