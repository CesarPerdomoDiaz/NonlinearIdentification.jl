using NonlinearIdentification, Aqua, Test
@testset "Package quality" begin
    Aqua.test_all(NonlinearIdentification)
end
