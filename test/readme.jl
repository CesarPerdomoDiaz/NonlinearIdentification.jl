using NonlinearIdentification, Test

# The example of the front page runs as printed, prints what it says, and is no lucky draw.
module Readme
    const PAGE = replace(read(joinpath(@__DIR__, "..", "README.md"), String), "\r\n" => "\n")
    const CODE = [String(m[1]) for m in eachmatch(r"```julia\n(.*?)```"s, PAGE)]
    include_string(Readme, only(c for c in CODE if occursin("function motor(", c)))
end
@testset "The example of the README" begin
    # Versions of Julia draw different random numbers, so the printed digits may differ a little.
    numbers(s) = [parse(Float64, m.match) for m in eachmatch(r"(?<![\w\[-])\d+\.\d+", s)]
    shape(s) = replace(s, r"\d+\.\d+" => "#", r"\s+" => " ")
    printed = only(m[1] for m in eachmatch(r"```text\n(.*?)\n```"s, Readme.PAGE))
    text = sprint(show, MIME"text/plain"(), Readme.model)
    @test shape(printed) == shape(text) && isapprox(numbers(printed), numbers(text); rtol = 0.01)
    @test any(c -> occursin("alone = simulate(model, test)\nmetrics(alone, test)", c), Readme.CODE)
    @test round(only(metrics(simulate(Readme.model, Readme.test), Readme.test)).rmse; digits = 2) == 0.05
    law = Dict("speed[k-1]" => 0.9, "throttle[k-1]" => 2.0, "speed[k-1]^2" => -0.05)
    for s in 1:20
        train, test = Readme.motor("train", 2s - 1), Readme.motor("test", 2s)
        m = fit(Readme.library, train, FROLS(max_terms = 3))
        found = Dict(zip(coefnames(m), coef(m)))
        @test keys(found) == keys(law) && all(isapprox(found[t], law[t]; rtol = 0.05) for t in keys(law))
        @test only(metrics(simulate(m, test), test)).rmse < 0.06
    end
end
