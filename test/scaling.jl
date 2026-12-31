using NonlinearIdentification, Test, TOML
@testset "Training transforms stay inside the split" begin
    function example(i)
        u = 5000 .+ (collect(1:90) .% (10 + i)) ./ 10
        y = [10.0, 10.0, 10.0, (10 .+ 4 .* (u[1:(end - 3)] .- 5000))...]
        Experiment(y, u, 0.2; id = i, yunits = ["V"], uunits = ["A"])
    end
    ds = example.(1:4)
    d = ds[4]
    s = fit_scaling(ds[1:3])
    z = apply_scaling(s, d)
    @test undo_scaling(s, z).u ≈ d.u
    @test undo_scaling(s, z).y ≈ d.y
    @test z.timestamps == d.timestamps && z.id == d.id
    @test_throws ArgumentError apply_scaling(s, z)
    @test_throws ArgumentError undo_scaling(s, d)
    @test_throws ArgumentError apply_scaling(s, Experiment(d.y, d.u, 0.1))
    @test only(s.ycenter) ≈ sum(sum(e.y) for e in ds[1:3]) / 270
    @test only(s.uscale) ≈ sqrt(sum(sum(abs2, e.u .- s.ucenter) for e in ds[1:3]) / 270)
    spec = NARX([constant(), U(1)])
    fitcv(xs) = compare_direct((; spec), xs; horizon = 3, preprocess = :standardize, blockrows = 8)
    a = fitcv(ds)
    b = deepcopy(ds)
    b[4].y .+= 100
    b[4].u .*= -1
    other = fitcv(b)
    f = a.history.spec.folds[4]
    changed = other.history.spec.folds[4]
    @test f.scaling.ycenter == changed.scaling.ycenter == s.ycenter
    @test f.scaling.uscale == changed.scaling.uscale == s.uscale
    @test f.coefficients == changed.coefficients
    @test f.loss < 1.0e-10 && changed.loss > 100
    @test other.model.scaling.ycenter != a.model.scaling.ycenter
    chrono = compare_direct((; spec), d; horizon = 3, split = :chronological, cutoffs = [45, 68], preprocess = :standardize)
    @test only(chrono.history.spec.folds[1].scaling.ycenter) ≈ sum(d.y[1:45]) / 45
    m = fitdirect(spec, ds[1:3]; horizon = 3, preprocess = :standardize)
    @test first(scorecard(m, d)).rmse < 1.0e-10
    @test first(scorecard(m, d)).unit == "V"
    @test first(scorecard(m, d; limit = 8.0)).rmse == Inf
    @test forecast(m, d; origin = 8).values ≈ d.y[:, 11]
    @test forecast(m, d.y[:, 8:8], d.u[:, 8:8]).values == predict(m, d).values[:, 11]
    @test forecast(m, d; origin = 8, limit = 8.0).reason === :limit_exceeded
    @test occursin("Standardized", equation(m))
    @test design_report(spec, ds[1:3]; preprocess = :standardize, horizon = 3).scaling.ycenter == s.ycenter
    @test_throws ArgumentError compare_direct((; spec), ds; horizon = 3, max_bytes = 1)
    @test_throws ArgumentError fitdirect(spec, d; horizon = 3, preprocess = :bogus)
    # A recursive model on standardized records returns to physical units.
    law = NARX([constant(), Y(1), U(1)])
    level = Experiment(d.y .+ 300, d.u, d.Ts; id = "level", yunits = ["K"], uunits = ["A"])
    q = fit_scaling(level)
    z = apply_scaling(q, level)
    back, direct = undo_scaling(q, predict(fit(law, z), z)), predict(fit(law, level), level)
    @test back.yunits == ["K"] && back.valid == direct.valid && back.status === :ok
    @test isapprox(back.values[1, back.valid], direct.values[1, back.valid]; rtol = 1.0e-9)
    @test all(isnan, back.values[1, .!back.valid])
    @test only(metrics(back, level)).rmse ≈ only(metrics(direct, level)).rmse rtol = 1.0e-6
    @test_throws ArgumentError undo_scaling(q, direct)
    @test_throws ArgumentError undo_scaling(s, predict(fit(law, z), z))
    flat = Experiment(fill(2.0f0, 32), 1.0)
    @test fit_scaling(flat).yscale == [1.0]
    @test all(iszero, apply_scaling(fit_scaling(flat), flat).y)
    @test forecast(fitdirect(NARX([Y(1)]), flat; horizon = 5, preprocess = :standardize), flat).values == [2.0]
    for unit in (1.0e-280, 1.0e280)
        raw = Experiment(unit .* [-1.0, 1.0, -1.0, 1.0], 1.0)
        @test only(fit_scaling(raw).yscale) ≈ unit
    end
    mktempdir() do dir
        path = joinpath(dir, "scaled.toml")
        save_model(path, m)
        again = load_model(path)
        @test equation(again) == equation(m)
        @test isequal(predict(again, d).values, predict(m, d).values)
        doc = TOML.parsefile(path)
        doc["scaling"]["yscale"][1] = -1.0
        open(io -> TOML.print(io, doc), path, "w")
        @test_throws ArgumentError load_model(path)
    end
end
