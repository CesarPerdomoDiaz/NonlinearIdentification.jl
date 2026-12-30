include(joinpath(@__DIR__, "..", "examples", "interaction_audit.jl"))

@testset "An omitted product shows in one entry only" begin
    s = InteractionAudit.audit()
    @test s.peak < 0.05
    # Both channels, at the lag of the product.
    @test all(x -> abs(x) > 0.5, s.pair) && all(x -> abs(x) > 20s.band, s.pair)
    @test s.cross > 0.99
    @test s.baseline > 0.3
    @test s.augmented < 1e-12
    @test s.final_affine > 0.3
    @test s.final_interaction < 1e-12
    @info "Independent mixing check" s
end
