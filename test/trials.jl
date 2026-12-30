using Test, TOML, NonlinearIdentification
include(joinpath(@__DIR__, "..", "examples", "trials", "run.jl"))

@testset "Independent actuator runs and a fresh-process forecast" begin
    mktempdir() do root
        dir = joinpath(root, "study with spaces")
        r = ActuatorTrials.study(dir)
        @test_throws ErrorException ActuatorTrials.study(dir)  # No overwrite.
        @test r.excluded == Dict("train-b" => 26)
        @test [d.id for d in r.train] == ["train-a[1-80]", "train-c[1-80]"]
        @test r.d.id == "test[1-80]"
        @test r.model.availability == [:scheduled]
        @test r.model.warmup == 1

        # No sample may borrow the previous trial's last state.
        rows = designmatrix(r.spec, r.train).rows
        @test rows == [(id=d.id, k=k) for d in r.train for k in 2:80]
        # Independent dense least squares and explicit origin-by-origin recursion.
        @test only(r.model.equations).coefficients ≈
              [0.8294157049184456, 0.2606160333022597, 0.07847961455383778] atol=1e-12 rtol=0
        @test all(s -> s.n == s.nfinite == 75, r.scores)
        @test [s.rmse for s in r.scores] ≈
              [0.008611041306214613, 0.02788907539964221, 0.026648312666191942] atol=1e-12 rtol=0

        packet = TOML.parsefile(joinpath(dir, "forecast", "forecast.toml"))
        @test Set(keys(packet)) == Set(["Ts", "command_V", "position0_mm"])
        @test packet["position0_mm"] == r.d.y[1, 1]
        @test packet["command_V"] == vec(r.d.u)
        @test length(r.replay) == 79
        @test r.replay ≈ vec(r.free.values[:, 2:end]) atol=1e-12 rtol=0

        # Target 6 requires command 5 in both cases. The earlier origin must
        # also use the intervening schedule, including command 4.
        shifted = deepcopy(r.d)
        shifted.u[1, 4] += 1
        @test predict(r.model, shifted).values[1, 6] == predict(r.model, r.d).values[1, 6]
        @test predict(r.model, shifted; horizon=5).values[1, 6] !=
              predict(r.model, r.d; horizon=5).values[1, 6]
        changed = deepcopy(r.d)
        changed.y[1, 2:end] .= 10_000
        @test predict(r.model, changed).values[1, 6] != predict(r.model, r.d).values[1, 6]
        @test predict(r.model, changed; horizon=5).values[1, 6] ==
              predict(r.model, r.d; horizon=5).values[1, 6]
        @test isequal(simulate(r.model, changed.u; history=prefix(changed, 1)).values,
                      r.free.values)
    end
end
