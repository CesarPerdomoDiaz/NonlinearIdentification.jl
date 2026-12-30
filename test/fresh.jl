# Run in a new depot to verify that the local checkout can load without a registry.
using NonlinearIdentification
using Test
@testset "Offline smoke" begin
    include(joinpath(@__DIR__,"..","examples","quickstart.jl"))
    @test Set(only(model.equations).terms) == Set([Y(1),U(1),Y(1)^2])
    @test only(metrics(alone,test)).rmse < 0.06
    @test model.warmup == 2
end
