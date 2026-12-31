# Needs ControlSystemIdentification.jl, so it runs in the project examples/juliacontrol and not with the other tests.
import NonlinearIdentification as NI
import ControlSystemIdentification as CSI
using Test

@testset "JuliaControl trial adapter" begin
    @test !isnothing(Base.get_extension(NI, :NonlinearIdentificationControlSystemIdentificationExt))
    d = CSI.iddata(collect(1.0:10.0), reshape(collect(1.0:20.0), 2, 10), 0.1)
    e = NI.Experiment(d; id = "record-1", unames = ["left", "right"])
    @test e.id == "record-1"
    @test e.Ts == d.Ts
    @test e.u == d.u
    @test e.y == d.y
    copy_d = CSI.iddata(e)
    @test copy_d isa CSI.InputOutputData
    @test copy_d.y == d.y && copy_d.u == d.u && copy_d.Ts == d.Ts
    copy_d.u[1, 2] = 100
    @test e.u[1, 2] == d.u[1, 2] != 100
    @test_throws ArgumentError NI.Experiment(CSI.iddata([1.0, 2.0], [3.0, 4.0]))
    @test_throws ArgumentError NI.Experiment(d; orientation = :samples)
    # Fewer samples than channels exposes accidental automatic transposition.
    short = NI.Experiment([1.0, 2.0], ones(5, 2), 0.25)
    @test size(CSI.iddata(short).u) == (5, 2)
    @test NI.Experiment(CSI.iddata(short)).u == short.u
    vv = CSI.InputOutputData([[1.0], [2.0]], [[3.0, 4.0], [5.0, 6.0]], 1.0)
    @test NI.Experiment(vv).u == [3.0 5.0; 4.0 6.0]
end
