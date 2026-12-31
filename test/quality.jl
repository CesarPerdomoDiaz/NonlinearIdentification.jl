using NonlinearIdentification, Aqua, Test

@testset "Aqua" begin
    Aqua.test_all(NonlinearIdentification)
end
@testset "Exports" begin
    @test isempty(Test.detect_ambiguities(NonlinearIdentification; recursive=true))
    @test all(name -> isdefined(NonlinearIdentification, name), names(NonlinearIdentification))
    documented = Docs.meta(NonlinearIdentification)
    undocumented = [name for name in names(NonlinearIdentification) if !haskey(documented, Docs.Binding(NonlinearIdentification, name))]
    # The extended functions of StatsAPI carry their documentation under that module.
    filter!(name -> !haskey(documented, Docs.Binding(parentmodule(getfield(NonlinearIdentification, name)), name)), undocumented)
    @test isempty(undocumented)
end
