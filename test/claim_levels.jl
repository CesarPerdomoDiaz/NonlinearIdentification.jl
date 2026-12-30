# The label checker finds missing, double and unknown levels, and only those.
module ClaimLevelTests
using Test
include("../docs/check_claims.jl")
const C = ClaimLevels
problems(text;kw...) = C.check_page("page.md",text;kw...)

@testset "Evidence labels" begin
    page = "# Title\nEvidence: **implemented**.\n\n"
    @test isempty(problems(page*"## Use\nCall the function.\n"))
    @test only(problems("# Title\nCall the function.\n")) == "page.md: no Evidence line on the page before its first section"
    # Results need a level in their own section.
    for text in ("Coverage was 94.9%.","It beat the last value.","RMSE 0.16 kPa","It took 3.4 ms","13 of 16 devices",
                 "Errors below 1e-9","4/8 passed","It is faster.")
        @test length(problems(page*"## Result\n$text\n")) == 1
        @test isempty(problems(page*"## Result\nEvidence: **synthetic evidence**, seed 4.\n\n$text\n"))
        @test isempty(problems(page*"## Result\n$text\n";exempt=Dict("Result" => ["test";C.signs(text)])))
    end
    @test isempty(problems(page*"## Use\nUse 3 lags and 2 outputs.\n"))
    # The first version of the check missed every one of these.
    for text in ("Three of four devices passed.","The correlation with the target was 0.93.","The error fell from 0.42 to 0.17 kPa.",
                 "R² = 0.98","Power was 0.81.","95 out of 100 runs passed.","All 16 devices passed.","It is 3.4x as fast.",
                 "It took 2.5 s.","Coverage: 0.949","The error was 3.4 × 10⁻⁶ V.","| Model | RMSE |\n|---|---|\n| ARX | 12 |",
                 "```text\nRMSE 0.2\n```",
                 # Missed by the second version.
                 "It covered `94.9%` of units.","The model needs 35 MB.","Both versions passed 34 clock checks.","A fit takes 12 seconds.",
                 "| Model | Largest |\n|---|---|\n| ARX | 12 |",
                 # Missed by the third version.
                 "At level `0.9` it covered 94.9% of units with a radius of `3.2`.","The RMSE fell from `0.42` to `0.17`.","The largest difference was `3.4e-6`.",
                 "The error was `3.4E-6`.","The error was `3.4e-6 rad`.","The error was `≤ 3.4e-6`.","The errors were `3.4e-6, 2.1e-5`.",
                 "It needs `12 ms`.","It covered `38 of 40` units.",
                 # Long numbers that look like names of commits.
                 "The error was 1234567e-9 V.","It was 12345678e2 counts.",
                 "On Windows the process commits 16777216 bytes.","The store commits 1234567 of 2000000 rows.",
                 "Commit `1234567e-9 V`.")
        @test length(problems(page*"## Result\n$text\n")) == 1
    end
    @test length(problems(page*"## Coverage was 94.9%\nSee the table.\n")) == 1
    @test length(problems(page*"Result\n------\nCoverage was 94.9%.\n")) == 1
    # Numbers that are no results.
    for text in ("Julia 1.10.14 or 1.13.5 is needed.","Set `level=0.9`.","See [the paper](https://doi.org/10.1137/18M1226312).",
                 "```julia\nx = 0.93\n```","Written on 23 December 2026.","Times are Float64 seconds.",
                 "RMSE and MAE below Float64 resolution are rounding.","It returns RMSE, MAE and absolute p95.","Use `a[1]` and `b[2]`, or `x` and `RMSE 3`.",
                 # Names of commits look like powers of ten.
                 "Fixed in `0e84215`.","Fixed in 0e84215 and `4e09567`.","Fixed in `42e0956a1b2c3d4e5f60718293a4b5c6d7e8f901`.",
                 "Measured at commit `12345e6`.","Fixed in commit 1234e56.")
        @test isempty(problems(page*"## Use\n$text\n"))
    end
    # The page level comes first, so that every section has one.
    @test length(problems("# Title\nText.\n\n## A\nMore.\n\n## B\nEvidence: **implemented**.\n")) == 1
    # One level per line, spelled as defined.
    @test !isempty(problems(page*"## A\nEvidence: **synthetic evidence** and **unresolved**.\n"))
    @test !isempty(problems(page*"## A\nEvidence: **validated**.\n"))
    @test length(problems(page*"## A\nEvidence: **synthetic evidence**. Also numerically verified.\n")) == 1
    @test length(problems(page*"## A\nEvidence: **synthetic evidence** on one plant.\nNo **independent experimental validation** exists.\n")) == 1
    @test !isempty(problems(page*"## A\nEvidence: synthetic evidence.\n"))
    @test length(problems(page*"## A\nEvidence: **independent experimental validation** is missing.\n")) == 1
    @test length(problems(page*"## A\nEvidence: **unresolved**.\nEvidence: **implemented**.\n")) == 1
    # Tables with an Evidence column.
    table = "| Claim | Evidence |\n|---|---|\n| 94.9% | synthetic evidence |\n"
    @test isempty(problems(page*"## T\n"*table))
    @test length(problems(page*"## T\n"*table*"| 12% | good |\n")) == 1
    @test length(problems(page*"## T\n"*table*"\nAnd 12% elsewhere.\n")) == 1
    # Code is no claim, and a comment in it is no heading.
    @test isempty(problems(page*"## Code\n```julia\n# 95%\nx = 1e-9\n```\n"))
    @test only(problems(page;exempt=Dict("Gone" => ["test"]))) == "page.md: exemption for \"Gone\" is not needed"
    # One exemption cannot cover two sections with the same heading.
    @test !isempty(problems(page*"## A\n94.9%\n\n## A\n94.9%\n";exempt=Dict("A" => ["test","94.9%"])))
    # An exemption holds for the signs that were judged. A new one, and one that is gone, need a decision.
    judged = Dict("A" => ["test","95%"])
    @test isempty(problems(page*"## A\nThe level is 95%.\n";exempt=judged))
    @test occursin("does not list \"85%\"",only(problems(page*"## A\nThe level is 95%, not 85%.\n";exempt=judged)))
    @test any(contains("\"95%\", which is gone"),problems(page*"## A\nThe level is 90%.\n";exempt=judged))
end

@testset "Exemptions that no longer apply" begin
    mktempdir() do root
        write(joinpath(root,"a.md"),"# A\nEvidence: **implemented**.\n")
        find(pages) = C.check(;root,rules=Dict("pages" => pages,"sections" => Dict{String,Any}()))[2]
        @test isempty(find(Dict{String,Any}()))
        @test only(find(Dict("gone.md" => "test"))) == "gone.md: exemption for a page that does not exist"
        @test_throws ErrorException find(Dict("a.md" => " "))
    end
end

@testset "Docstrings" begin
    source(text) = "\"\"\"\n    f(x)\n\n$text\n\"\"\"\nf(x) = x\n"
    @test isempty(C.check_docstrings("a.jl",source("Return `x`. The default is 0.95.")))
    @test length(C.check_docstrings("a.jl",source("Covered 94.9% of simulated runs."))) == 1
    @test length(C.check_docstrings("a.jl",source("The error fell from 0.42 to 0.17."))) == 1
    @test isempty(C.check_docstrings("a.jl",source("Covered 94.9% of runs.\n\nEvidence: **synthetic evidence**.")))
    @test !isempty(C.check_docstrings("a.jl",source("Covered 94.9%.\n\nEvidence: **tested**.")))
    @test isempty(C.check_docstrings("a.jl",source("Covered 94.9%.");exempt=Dict("f(x)" => "test")))
end
end
