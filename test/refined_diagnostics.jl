# Standalone regression test. Use the package project and Julia standard libraries.
module RefinedDiagnosticsRegression

using Test
using LinearAlgebra: rank
using TOML
import NonlinearIdentification as NI

unknown(q) = q.rank == -1 && isnan(q.condition)
function write_document(file, doc)
    open(file, "w") do io
        TOML.print(io, doc; sorted = true)
    end
    return file
end

function quadratic(x, y)
    return NI.Experiment([0.0; y], [x; 0.0], 0.125; unames = "drive", ynames = "response")
end

@testset "Design diagnostics after changing coefficients" begin
    mktempdir() do dir
        file = joinpath(dir, "model.toml")
        @testset "Changing the excitation" begin
            spec = NI.NARX([NI.U(1), NI.U(1)^2])
            x = repeat([-2.0, -1.0, 1.0, 2.0], 4)
            rich = quadratic(x, 0.25 .* x .+ 0.5 .* x .^ 2)
            tied = quadratic(fill(2.0, 16), fill(3.0, 16))
            off = quadratic(zeros(16), ones(16))
            start = NI.fit(spec, rich)
            original = only(start.equations)
            @test original.rank == 2 && isfinite(original.condition)
            @test rank(NI.designmatrix(spec, tied).X) == 1
            r = NI.refine(start, tied; objective = :simulation)
            e = only(r.model.equations)
            @test r.loss < 1.0e-14
            @test e.coefficients == r.parameters
            @test 2 * r.parameters[1] + 4 * r.parameters[2] ≈ 3.0
            @test unknown(e) && e.stop === :refined
            @test original.rank == 2 && original.coefficients ≈ [0.25, 0.5]
            @test NI.model_loss(r.model, tied; objective = :simulation) == r.loss
            NI.save_model(file, r.model)
            data = TOML.parsefile(file)
            eq = only(data["equations"])
            @test data["schema_version"] == 1
            @test eq["rank"] == -1 && isnan(eq["condition"])
            loaded = NI.load_model(file)
            @test unknown(only(loaded.equations))
            @test isequal(NI.predict(loaded, rich).values, NI.predict(r.model, rich).values)
            # Zero is a genuine rank computed on the all-off training design.
            zero_fit = NI.fit(spec, off)
            zero_eq = only(zero_fit.equations)
            @test zero_eq.rank == 0 && zero_eq.condition == Inf && zero_eq.stop == :rank_deficient
            NI.save_model(file, zero_fit)
            stored = only(NI.load_model(file).equations)
            @test stored.rank == 0 && stored.condition == Inf
            recovered = NI.refine(zero_fit, rich; objective = :prediction)
            @test recovered.parameters ≈ [0.25, 0.5] atol = 1.0e-8
            @test unknown(only(recovered.model.equations))
            @test zero_eq.rank == 0
            # Rebuilding an unchanged point still has no new factorization.
            unchanged = NI.with_parameters(start, [original.coefficients], Float64)
            @test unknown(only(unchanged.equations))
            @test only(unchanged.equations).coefficients == original.coefficients
            @test unknown(only(NI.Model(spec, rich, [0.25, 0.5]).equations))
        end

        @testset "Detached multichannel selection history, $T" for T in (Float32, Float64)
            x = repeat(T[-2, -1, 1, 2], 4)
            y = permutedims(hcat([zero(T); x .+ x .^ 2], [zero(T); x .^ 2 .- 2 .* x]))
            d = NI.Experiment(y, [x;zero(T)], 0.2)
            spec = NI.NARX([NI.U(1), NI.constant(), NI.U(1)^2])
            original = NI.fit(spec, d, NI.FROLS(max_terms = 2, forced = [3, 1]))
            @test all(q -> q.selected == [3, 1] && q.rank == 2, original.equations)
            values = [T[0.5, 2], T[0.25, -1]]
            updated = NI.with_parameters(original, values, T)
            @test all(q -> q.stop === :refined && unknown(q), updated.equations)
            for i in 1:2
                a, b = original.equations[i], updated.equations[i]
                @test a.terms == b.terms && a.terms !== b.terms
                @test b.selected == a.selected && b.selected !== a.selected
                @test b.coefficients == values[i] && b.coefficients !== values[i]
                @test isequal(b.path, a.path) && b.path !== a.path
                @test last(a.path).coefficients !== last(b.path).coefficients
                @test last(b.path).rank == 2 && last(b.path).coefficients != b.coefficients
            end
            NI.save_model(file, updated)
            old = TOML.parsefile(file)
            # Older schema 1 stored inherited seed diagnostics on refined equations.
            for (eq, prior) in zip(old["equations"], original.equations)
                eq["rank"] = prior.rank
                eq["condition"] = prior.condition
            end
            back = NI.load_model(write_document(file, old))
            @test all(unknown, back.equations)
            @test all(i -> isequal(NI.selectionpath(back, i), NI.selectionpath(original, i)), 1:2)
            @test isequal(NI.predict(back, d).values, NI.predict(updated, d).values)
            @test eltype(first(back.equations).coefficients) === T
            NI.save_model(file, back)
            @test all(q -> q["rank"] == -1 && isnan(q["condition"]), TOML.parsefile(file)["equations"])
            # Validation still applies to legacy fields, terms and historical steps.
            for (key, value) in (
                    ("rank", -2), ("rank", 3), ("rank", false), ("rank", 1.0),
                    ("condition", -1.0), ("condition", "missing"), ("stop", "unknown"),
                    ("selected", [1, 1]), ("coefficients", [Inf, 1.0]), ("extra", 1),
                )
                bad = deepcopy(old)
                first(bad["equations"])[key] = value
                @test_throws ArgumentError NI.load_model(write_document(file, bad))
            end
            bad = deepcopy(old)
            first(first(bad["equations"])["path"])["rank"] = -1
            @test_throws ArgumentError NI.load_model(write_document(file, bad))
            bad = deepcopy(old)
            bad["schema_version"] = 99
            @test_throws ArgumentError NI.load_model(write_document(file, bad))
            # The final selection step must still match a non-refined FROLS fit.
            NI.save_model(file, original)
            tampered = TOML.parsefile(file)
            first(tampered["equations"])["rank"] = 1
            @test_throws ArgumentError NI.load_model(write_document(file, tampered))
        end

        @testset "Portable wrappers and trusted basis functions" begin
            x = repeat([-2.0, -1.0, 1.0, 2.0], 4)
            d = quadratic(x, 0.5x)
            direct = NI.fitdirect(
                NI.NARX([NI.constant(), NI.U(1)]), d;
                horizon = 2, preprocess = :standardize
            )
            inner = NI.with_parameters(direct.model, [[0.25, -0.5]], Float64)
            scaled = NI.DirectModel(inner, direct.horizon, direct.scaling)
            NI.save_model(file, scaled)
            wrapped = TOML.parsefile(file)
            @test wrapped["schema_version"] == 2 && wrapped["model"]["schema_version"] == 1
            q = only(wrapped["model"]["equations"])
            q["rank"], q["condition"] = 0, Inf
            decoded = NI.load_model(write_document(file, wrapped))
            @test unknown(only(decoded.model.equations))
            @test NI.forecast(decoded, d) == NI.forecast(scaled, d)
            @test decoded.horizon == 2 && decoded.scaling.ycenter == direct.scaling.ycenter
            wrapped["model"]["warmup"] = 0
            @test_throws ArgumentError NI.load_model(write_document(file, wrapped))

            calls = Ref(0)
            function readout(x)
                calls[] += 1
                x^2
            end
            spec = NI.NARX([NI.basis(:squared, readout, NI.U(1))])
            tagged = NI.with_parameters(NI.Model(spec, d, [1.0]), [[3.0]], Float64)
            NI.save_model(file, tagged)
            @test_throws ArgumentError NI.load_model(file)
            restored = NI.load_model(file; registry = Dict(:squared => readout))
            @test unknown(only(restored.equations)) && calls[] == 0
            @test NI.predict(restored, d).values[1, 2:end] == 3 .* x .^ 2
            @test calls[] == length(x)
        end
    end
end

end
