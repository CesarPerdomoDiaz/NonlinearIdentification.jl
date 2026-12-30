module TrainingObjectiveTests
using Test, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","training_objectives.jl"))

# The manual's table against the expected loss of the loop, which uses no
# simulated record, and against shorter Monte Carlo runs of the library.
@testset "The manual names the objective that suits each disturbance" begin
    manual = read(joinpath(@__DIR__,"..","docs","src","optimization.md"),String)
    case = 100
    for (kind,label) in pairs(DISTURBANCES), feedback in (0.0,0.5)
        case += 1
        row = match(Regex("\\| $label \\| $(iszero(feedback) ? "no" : "yes") \\|([^\n]*)\\|"),manual)
        @test !isnothing(row)
        isnothing(row) && continue
        cells = [parse.(Float64,split(replace(c,"*"=>""),",")) for c in split(row[1],"|")]
        @test length(cells) == 3
        limits = [large_sample(kind,feedback,h) for h in (1,5,Inf)]
        @test all(maximum(abs,c-l) <= 0.0051 for (c,l) in zip(cells,limits))
        # Bold marks exactly the entries that recover the truth.
        bold = occursin.("**",split(row[1],"|"))
        @test bold == [maximum(abs,l-[POLE,GAIN]) < 0.005 for l in limits]
        for (e,l) in zip(monte_carlo(x->POLE*x,[Y(1),U(1)],kind,feedback;runs=8,n=2000,case),limits)
            @test e.converged == 8
            # More than four standard errors, which are at most 0.006 here.
            @test all(abs.(e.mean-l) .<= 0.025)
        end
    end
end
end
