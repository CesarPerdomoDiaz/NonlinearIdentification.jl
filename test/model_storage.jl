module ModelStorageTests

using Test, NonlinearIdentification, TOML
include(joinpath(@__DIR__, "..", "examples", "python_reader", "export.jl"))
const H = ModelHandoff

inner(m::Model) = m
inner(m::DirectModel) = m.model

function compare_fields(a, b; except = ())
    @test typeof(a) === typeof(b)
    different = [
        name for name in fieldnames(typeof(a)) if name ∉ except &&
            !isequal(getfield(a, name), getfield(b, name))
    ]
    return @test isempty(different)
end

function through_file(path, m; registry = Dict{Symbol, Any}())
    @test save_model(path, m) == path
    z = load_model(path; registry)
    @test typeof(z) === typeof(m)
    @test equation(z) == equation(m)
    compare_fields(inner(z), inner(m); except = (:equations,))
    if m isa DirectModel
        @test (z.warmup, z.horizon) == (m.warmup, m.horizon)
        @test isnothing(z.scaling) == isnothing(m.scaling)
        if !isnothing(z.scaling)
            compare_fields(z.scaling, m.scaling)
        end
    end
    for j in eachindex(inner(m).equations)
        compare_fields(inner(z).equations[j], inner(m).equations[j])
        @test isequal(selectionpath(z, j), selectionpath(m, j))
    end
    return z
end

function trial(T, i)
    d = H.stand(i)
    t = [10.0 + k * d.Ts for k in 0:(length(d) - 1)]
    t[6] += 1 / 64
    return Experiment(
        T.(d.y), T.(d.u), d.Ts; id = d.id, ynames = d.ynames, yunits = d.yunits,
        unames = d.unames, uunits = d.uunits, timestamps = t, atol = 1 / 64
    )
end

@testset "Portable equations and the evidence supplied at evaluation" begin
    mktempdir() do dir
        file = joinpath(dir, "snapshot.toml")
        a, b = trial(Float32, 1), trial(Float64, 2)
        d = trial(Float32, 0)
        recursive = NARX([[Y(2, j), U(2, j), constant()] for j in 1:2])
        direct = NARX([[constant(), Y(1, j), U(1, j)] for j in 1:2])
        selector = FROLS(max_terms = 2, forced = [1, 2])
        kw = (; id = d.id, unames = d.unames, uunits = d.uunits, source = [:scheduled, :forecast])
        plan = InputPlan(
            Float64.(d.u) .+ 0.25, d.Ts; kw..., issued_at = d.timestamps[2] + 1 / 32,
            clock_tolerance = 1 / 32
        )
        live = InputPlan(
            [(origin = length(d), issued_at = last(d.timestamps), values = reshape([4.0, 7.0], 2, 1))],
            d.Ts; kw...
        )
        for training in (a, b, [a, b])
            m = fit(recursive, training, selector)
            z = through_file(file, m)
            @test eltype(z.equations[1].coefficients) === (training === a ? Float32 : Float64)
            @test all(q -> q.selected == [1, 2] && length(q.path) == 2, z.equations)
            @test !occursin("stand-", read(file, String))
            @test input_requirements(z; horizon = 3) == input_requirements(m; horizon = 3)
            for run in (
                    x -> predict(x, d; horizon = 3), x -> predict(x, d; horizon = 3, plan),
                    x -> predict(x, d; horizon = 3, limit = 0.1),
                    x -> simulate(x, d.u; history = prefix(d, 2)),
                    x -> forecast(x, d, live; horizon = 3),
                )
                compare_fields(run(m), run(z))
            end
            p = predict(z, d; horizon = 3, plan)
            @test (p.mode, p.evidence, p.input_leads) == (:forecast, :plan, [1, 1])
            @test p.lateness == p.clock_tolerance == 1 / 32 && :late_inputs in p.warnings
            @test (p.record_id, p.availability) == (d.id, [:scheduled, :forecast])
            failed = predict(z, d; horizon = 3, limit = 0.1)
            @test (failed.status, failed.failed_step, failed.first_invalid) == (:diverged, 3, 5)
            @test isequal(scorecard(z, d; horizons = 3, plans = plan), scorecard(m, d; horizons = 3, plans = plan))
            # Loading twice gives independent state. Editing copied output or
            # selection data cannot change a different model or the file.
            again = load_model(file)
            history = selectionpath(z)
            @test isequal(history, selectionpath(again))
            history[1].coefficients[1] += 1
            p.ynames[1] = "display label"
            z.equations[1].coefficients[1] = 9
            z.unames[1] = "other"
            # The renamed input changes the names of the terms, not the numbers of the selection.
            numbers(m) = [Base.structdiff(row, (; term = "")) for row in selectionpath(m)]
            @test isequal(numbers(z), numbers(again)) && z.ynames == d.ynames
            compare_fields(predict(again, d), predict(m, d))
            compare_fields(predict(load_model(file), d), predict(m, d))
        end
        for (train, prep, version) in ((a, :none, 1), ([a, b], :standardize, 2))
            m = fitdirect(direct, train, FROLS(max_terms = 3, forced = [1, 2, 3]); horizon = 2, preprocess = prep)
            z = through_file(file, m)
            @test TOML.parsefile(file)["schema_version"] == version
            compare_fields(predict(z, d), predict(m, d))
            @test isequal(forecast(z, d; origin = 6, horizon = 2), forecast(m, d; origin = 6, horizon = 2))
            @test forecast(z, d; origin = 6, output_age = 1).status === :unavailable
            @test forecast(z, d).target == length(d) + 2
            @test length(predict(z, d).timestamps) == length(d)
            @test_throws ArgumentError predict(z, d; horizon = 1)
            @test_throws ArgumentError forecast(z, d; horizon = 3)
            for field in (:ynames, :unames, :yunits, :uunits)
                altered = deepcopy(d)
                getfield(altered, field)[1] *= "_wrong"
                @test_throws ArgumentError forecast(z, altered)
                @test_throws ArgumentError predict(z, altered)
            end
            @test_throws ArgumentError predict(z, Experiment(d.y, d.u, d.Ts))
            @test_throws ArgumentError predict(
                z, Experiment(
                    d.y, d.u, 2 * d.Ts; ynames = d.ynames,
                    yunits = d.yunits, unames = d.unames, uunits = d.uunits
                )
            )
        end
    end
end

@testset "Physical interpretation needs an application reference" begin
    mktempdir() do dir
        bundle = joinpath(dir, "handoff")
        H.produce(bundle)
        run, point = H.check(bundle)
        @test (point.origin, point.target, point.horizon) == (6, 8, 2)
        @test run.yunits == ["kPa", "L/min"]
        z = load_model(joinpath(bundle, "recursive.toml"))
        d = H.stand(0; n = 8)
        wrong = deepcopy(d)
        reverse!(wrong.unames)
        @test_throws ArgumentError simulate(z, d.u; history = prefix(wrong, 2))
        # A plain matrix carries no names. Even the right history only
        # checks that history. Keep a reference output for the whole run.
        swapped = simulate(z, reverse(d.u; dims = 1); history = prefix(d, 2))
        @test swapped.status === :ok
        @test swapped.values[1, 3] == 12 && run.values[1, 3] == 6
        beyond = copy(d.u)
        beyond[1, 1] = 50 # training drive is 1 through 5 V
        scenario = simulate(z, beyond; history = prefix(d, 2))
        @test scenario.status === :ok && scenario.values[1, 3] == 104
        @test simulate(z, beyond; history = prefix(d, 2), limit = 30).first_invalid == 3

        # A manually standardized ordinary model has no scaling field.
        # Two transforms with the same unit tags are not interchangeable.
        train = H.stand(2)
        scale = fit_scaling(train)
        spec = NARX([[constant(), Y(2, j), U(2, j)] for j in 1:2])
        m = fit(spec, apply_scaling(scale, train))
        copy_m = through_file(joinpath(dir, "standardized.toml"), m)
        @test_throws ArgumentError predict(copy_m, d)
        correct = apply_scaling(scale, d)
        reference = predict(m, correct)
        compare_fields(reference, predict(copy_m, correct))
        other_scale = fit_scaling(H.stand(1))
        other = apply_scaling(other_scale, d)
        @test other.yunits == correct.yunits && other.uunits == correct.uunits
        physical(s, p) = s.ycenter .+ s.yscale .* p.values[:, 3:end]
        @test physical(scale, reference) ≈ d.y[:, 3:end]
        @test !isapprox(physical(other_scale, predict(copy_m, other)), d.y[:, 3:end])
    end
end

@testset "Last accepted step survives a numerical stop" begin
    mktempdir() do dir
        file = joinpath(dir, "partial.toml")
        for T in (Float32, Float64)
            # The second normalized direction is 3eps(T) after projection,
            # above 2eps(T). Its relative singular value is about 1.5eps(T),
            # below the two-column rank cutoff. Keep the first accepted step.
            d = Experiment(T[0, 1, 1], T[1 0 0; 1 3eps(T) 0], 1.0)
            terms = NARX([U(1), U(1, 2)])
            solver = FROLS(max_terms = 2, forced = [1])
            for m in (fit(terms, d, solver), fitdirect(terms, d, solver; horizon = 1))
                eq = only(inner(m).equations)
                @test (eq.stop, eq.selected, length(eq.path)) == (:numerical_failure, [1], 1)
                z = through_file(file, m)
                @test only(inner(z).equations).stop === :numerical_failure
                compare_fields(predict(z, d), predict(m, d))
            end
            empty_model = fit(terms, d, FROLS(max_terms = 0))
            @test isempty(selectionpath(through_file(file, empty_model)))
        end
    end
end

@testset "Imported coefficients keep their represented precision" begin
    mktempdir() do dir
        path = joinpath(dir, "gain.toml")
        for T in (Float32, Float64)
            d = Experiment(zeros(T, 5), ones(T, 5), 1.0)
            for beta in (nextfloat(zero(T)), -zero(T), floatmax(T), T(0.1))
                manual = Model(NARX([U(1)]), d, Float64[beta])
                m = through_file(path, manual)
                @test isequal(only(m.equations).coefficients, T[beta])
                compare_fields(predict(manual, d), predict(m, d))
            end
        end
        # A tiny transfer coefficient can have a measurable effect in the
        # original units. Ordinary Float32 rounding remains permitted.
        d = Experiment(zeros(Float32, 4), fill(1.0f35, 4), 1.0)
        wide = Experiment(Float64.(d.y), Float64.(d.u), d.Ts)
        spec = NARX([U(1)])
        @test predict(Model(spec, wide, [1.0e-50]), wide).values[1, 2] ≈ 1.0e-15 rtol = 1.0e-6
        @test_throws ArgumentError Model(spec, d, [1.0e-50])
        manual = Model(spec, d, [0.1])
        @test only(manual.equations).coefficients == Float32[0.1]
        doc = TOML.parsefile(save_model(path, manual))
        only(doc["equations"])["coefficients"][1] = -1.0e-50
        open(io -> TOML.print(io, doc), path, "w")
        @test_throws ArgumentError load_model(path)
    end
end

@testset "Named functions remain an explicit dependency" begin
    mktempdir() do dir
        path = joinpath(dir, "named.toml")
        square(x) = x * x
        d = Experiment(zeros(6), collect(1.0:6.0), 1.0)
        m = Model(NARX([basis(:square, square, U(1))]), d, [0.25])
        z = through_file(path, m; registry = Dict(:square => square))
        compare_fields(predict(m, d), predict(z, d))
        @test_throws ArgumentError load_model(path)
        @test_throws ArgumentError load_model(path; registry = Dict(:other => square))
        # A name alone cannot establish that the consumer used the same rule.
        changed = load_model(path; registry = Dict(:square => identity))
        @test predict(changed, d).values[1, 3] != predict(m, d).values[1, 3]
    end
end

@testset "A refit cannot relabel its loaded parent" begin
    mktempdir() do dir
        path = joinpath(dir, "selected.toml")
        d = Experiment(
            Float32[0, 2, 4, 6, 8, 10], Float32[1, 2, 3, 4, 5, 6], 0.5;
            id = "meter", ynames = "power", unames = "drive", yunits = "W", uunits = "V"
        )
        original = fit(NARX([U(1)]), d, FROLS(max_terms = 1))
        loaded = load_model(save_model(path, original))
        target = deepcopy(d)
        target.y .*= 1.5f0
        result = refine(loaded, target; objective = :prediction)
        @test result.converged
        edited = result.model
        @test only(edited.equations).coefficients ≈ [3.0]
        @test only(selectionpath(edited)).coefficients ≈ [2.0]
        @test only(edited.equations).stop === :refined
        replay = through_file(path, edited)
        compare_fields(predict(edited, target), predict(replay, target))
        for name in (:ynames, :unames, :yunits, :uunits, :availability, :contemporaneous)
            @test getfield(edited, name) !== getfield(loaded, name)
        end
        edited.uunits[1] = "mV"
        @test loaded.uunits == ["V"] && replay.uunits == ["V"]
        compare_fields(predict(loaded, d), predict(original, d))
    end
end

@testset "Consistent selection and scaling before export or use" begin
    mktempdir() do dir
        file = joinpath(dir, "fit.toml")
        altered = joinpath(dir, "changed.toml")
        writecopy(doc) = open(io -> TOML.print(io, doc), altered, "w")
        d = H.stand(1)
        spec = NARX([constant(), U(1)])
        m = fit(spec, d, FROLS(max_terms = 2, forced = [1, 2]))
        doc = TOML.parsefile(save_model(file, m))
        contents = read(file)
        # Relabeling a forward fit must not hide a stale selection trace.
        changed = deepcopy(doc)
        q = first(changed["equations"])
        q["coefficients"][1] += 1
        for reason in ("specified", "fixed", "ridge", "rank_deficient")
            q["stop"] = reason
            writecopy(changed)
            @test_throws ArgumentError load_model(altered)
        end
        q["stop"] = "refined"
        writecopy(changed)
        @test first(load_model(altered).equations).coefficients == q["coefficients"]
        for edit in (
                q -> empty!(q["path"]), q -> pop!(q, "path"),
                q -> last(q["path"])["coefficients"][1] += 1, q -> q["coefficients"][1] += 1,
                q -> last(q["path"])["rank"] = 1, q -> last(q["path"])["condition"] = 0.0,
                q -> last(q["path"])["rss"] = -0.5, q -> first(q["path"])["err"] = -1.0,
                q -> last(q["path"])["reduction"] = -1.0, q -> q["stop"] = "incomplete",
            )
            copydoc = deepcopy(doc)
            edit(copydoc["equations"][1])
            writecopy(copydoc)
            @test_throws ArgumentError load_model(altered)
        end
        for key in ("ynames", "unames", "yunits", "uunits", "availability", "Ts", "warmup", "numeric_type")
            copydoc = deepcopy(doc)
            delete!(copydoc, key)
            writecopy(copydoc)
            @test_throws ArgumentError load_model(altered)
        end
        stale = deepcopy(m)
        stale.equations[1].coefficients[1] += 1
        @test_throws ArgumentError save_model(file, stale)
        @test read(file) == contents
        scaled = fitdirect(spec, d; horizon = 2, preprocess = :standardize)
        for field in (:ynames, :unames)
            changed = deepcopy(scaled)
            reverse!(getfield(changed.scaling, field))
            @test_throws ArgumentError save_model(file, changed)
            @test read(file) == contents
        end
        sdoc = TOML.parsefile(save_model(file, scaled))
        for edit in (
                x -> delete!(x, "scaling"), x -> delete!(x, "horizon"),
                x -> delete!(x["scaling"], "uunits"), x -> x["scaling"]["yscale"][1] = 0.0,
                x -> x["horizon"] = 0, x -> x["horizon"] = 3,
            )
            copydoc = deepcopy(sdoc)
            edit(copydoc)
            writecopy(copydoc)
            @test_throws ArgumentError load_model(altered)
        end
        # A shorter horizon can satisfy the stored lag constraints. An
        # independent expected horizon at the point of use catches it.
        sdoc["horizon"] = 1
        writecopy(sdoc)
        @test_throws ArgumentError forecast(load_model(altered), d; horizon = 2)
    end
end

end
