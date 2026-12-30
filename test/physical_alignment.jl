# Deterministic reference checks without opening any experimental files.
using Test, NonlinearIdentification
if !isdefined(@__MODULE__, :PhysicalTransfer)
    include(joinpath(@__DIR__,"..","examples","physical_transfer.jl"))
end

@testset "Physical replay checks each aligned origin" begin
    u = [0.2*sin(0.7*k) for k in 1:35]
    y = [0.03*cos(0.3*k) for k in 1:35]
    d = Experiment(y,u,0.1)
    for cell in (false,true), extra in (false,true)
        b = (cell ? PhysicalTransfer.CELL_REFERENCE : PhysicalTransfer.CIRCUIT_REFERENCE)[extra ? 2 : 1]
        # Build target-aligned raw rows independently of the origin loop.
        X = hcat(ones(28),y[4:31],y[3:30],y[2:29],u[3:30],u[2:29],u[1:28])
        if extra
            X = hcat(X,cell ? u[3:30].*abs.(u[3:30]) : y[4:31].^3)
        end
        values = X*b
        check = v -> PhysicalTransfer.check_predictions(v,d,cell,extra)
        @test check(values) === values
        # A four-sample shift preserves phase membership but breaks alignment.
        @test_throws ErrorException check(circshift(values,4))
        for i in (1,14,28)
            corrupted = copy(values)
            corrupted[i] += 2*(cell ? 1e-7 : 1e-8)
            @test_throws ErrorException check(corrupted)
        end
        @test_throws AssertionError check(values[1:end-1])
    end
end
