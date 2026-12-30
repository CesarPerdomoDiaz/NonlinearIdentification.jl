using Test, LinearAlgebra
import ControlSystemsBase as CS
include("local_equilibrium.jl")
using .HeaterExample

@testset "Discrete local heater in ControlSystemsBase" begin
    demo = HeaterExample.demo()
    L = demo.hot.L
    sys = CS.ss(L.A, L.B, L.C, L.D, L.Ts)
    @test CS.isdiscrete(sys)
    @test sys.Ts == 0.5
    @test CS.isstable(sys)
    @test maximum(abs, CS.poles(sys)) ≈ 0.75
    @test CS.dcgain(sys) ≈ [1.5 -1.125; 3.0 0.0]
    for r in (demo.responses..., demo.voltage_only, demo.flow_only)
        # One column per sample, state at the beginning of each interval.
        du = r.u .- L.ubar
        times = (0:size(du,2)-1) .* L.Ts
        y = CS.lsim(sys, du, times).y .+ L.ybar
        @test size(y) == size(r.linear)
        @test maximum(abs,y-r.linear) < 1e-12
        @test y[:,1] == L.ybar + L.D*du[:,1]
        @test vec(maximum(abs,y-r.physical; dims=2)) ≈ r.peak atol=1e-12
    end
end
