using NonlinearIdentification, Test

# StatsBase.jl exports fit, predict and fitted too. This stand-in has the same
# exports, so the check needs no other package.
module _StatsLike
export fit, predict, fitted
fit(x) = "other fit"
predict(x) = "other predict"
fitted(x) = "other fitted"
end

@testset "Use next to a package with the same names" begin
    session(code) = (m = Module(); Core.eval(m, :(using ..Main._StatsLike)); (m, Base.include_string(m, code)))
    # Two plain `using` lines leave the shared names undefined.
    clash = Module()
    Core.eval(clash, :(using NonlinearIdentification, ..Main._StatsLike))
    @test_throws UndefVarError Core.eval(clash, :fit)
    @test Core.eval(clash, :NARX) === NARX

    # Run the form that each page documents, next to the other module.
    root = pkgdir(NonlinearIdentification)
    for path in (joinpath("docs", "src", "index.md"),)
        text = replace(read(joinpath(root, path), String), "\r\n" => "\n")
        blocks = [String(m[1]) for m in eachmatch(r"```julia\n(.*?)\n```"s, text)]
        qualified = filter(contains("import NonlinearIdentification as NLI"), blocks)
        explicit = filter(contains("using NonlinearIdentification: "), blocks)
        @test length(qualified) == length(explicit) == 1
        for code in qualified
            m, value = session(code)
            @test value isa Prediction && value.status === :ok
            @test Core.eval(m, :(only(m.equations).coefficients)) ≈ [0.5, 1.0]
            # The other package keeps the short names.
            @test Core.eval(m, :(fit(1), predict(1), fitted(1))) == ("other fit", "other predict", "other fitted")
        end
        for code in explicit
            m, _ = session(code)
            @test Core.eval(m, :fit) === NonlinearIdentification.fit
            @test Core.eval(m, :predict) === NonlinearIdentification.predict
            @test Core.eval(m, :(fitted(1))) == "other fitted"
            # The same line repairs a session in which the clash already happened.
            Core.eval(clash, Meta.parse(code))
            @test Core.eval(clash, :fit) === NonlinearIdentification.fit
        end
    end
    docstring = only(only(values(Docs.meta(NonlinearIdentification)[
        Docs.Binding(NonlinearIdentification, :fitted)].docs)).text)
    @test occursin("fitted values", docstring) && occursin("predict(", docstring)
end

# The README shows examples/quickstart.jl word for word, and the example is no lucky draw.
module _Quickstart
include(joinpath(@__DIR__, "..", "examples", "quickstart.jl"))
end
@testset "The example of the README" begin
    root = pkgdir(NonlinearIdentification)
    page, program = (replace(read(joinpath(root, p...), String), "\r\n" => "\n") for p in (("README.md",), ("examples", "quickstart.jl")))
    code = only(m[1] for m in eachmatch(r"```julia\n(.*?)```"s, page) if occursin("motor(", m[1]))
    @test endswith(program, "\n" * code)
    law = Dict(Y(1) => 0.9, U(1) => 2.0, Y(1)^2 => -0.05)
    for s in 1:20
        train, test = _Quickstart.motor("train", 2s-1), _Quickstart.motor("test", 2s)
        m = fit(_Quickstart.library, train, FROLS(max_terms=3))
        found = only(m.equations)
        @test Set(found.terms) == Set(keys(law))
        @test all(isapprox(c, law[t]; rtol=0.05) for (c, t) in zip(found.coefficients, found.terms))
        @test only(metrics(simulate(m, test.u; history=prefix(test, m.warmup)), test)).rmse < 0.06
    end
end
