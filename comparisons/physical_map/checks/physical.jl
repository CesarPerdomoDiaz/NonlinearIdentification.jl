using Test, LinearAlgebra
BLAS.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
println("Julia ", VERSION, ", threads ", Threads.nthreads(), ", BLAS ", BLAS.get_num_threads())

include(joinpath(@__DIR__, "..", "local_equilibrium.jl"))
const H = HeaterExample
const E = H.demo()  # one execution of each distinct pulse
const L = E.hot.L
const N = H.HOLD
const peak_replay_error = maximum(r.replay_error for r in
    (E.responses..., E.voltage_only, E.flow_only, E.start))
println("Max |NI.simulate - energy balance| over 8 pulses = ", peak_replay_error)

@testset "Physical-unit example" begin
    @testset "Timing, units and steady gain" begin
        @test L.ynames == ["rise","power"] && L.yunits == ["K","W"]
        @test L.unames == ["voltage","flow"] && L.uunits == ["V","L/s"]
        @test L.ubar == [6,2] && L.ybar == [4.5,9] && L.Ts == 0.5
        @test L.availability == [:scheduled,:scheduled]
        @test iszero(L.residual)
        @test L.C == [0.75 0.125 0 -0.28125; 0 0 0 0]
        @test L.D == [0 0; 3 0]
        @test L.C*L.B == [0.375 -0.28125; 0 0]
        @test L.D + L.C*((I-L.A)\L.B) ≈ [1.5 -1.125; 3 0]
        r = first(E.responses)
        @test r.physical[:,1:2] == [4.5 5.046875; 12.25 12.25]
        @test r.linear[:,1:2] == [4.5 5.015625; 12.0 12.0]
        @test r.physical[2,N+1] == r.linear[2,N+1] == 9
        @test peak_replay_error < 1e-12
    end

    @testset "Finite changes, both signs, all hold and release samples" begin
        for (a,r) in zip(E.scales,E.responses)
            G = 2 - 0.25*a
            exact_rise = (6+a)^2 / (4G)
            tangent_rise = 4.5 + 2.0625*a
            # Closed-form step from k=0. The sample at k=N still shows the
            # last held temperature, while power already sees the release.
            function rise_curve(target,pole)
                [4.5 + (target-4.5)*(1-pole^min(k,N))*0.75^max(k-N,0)
                 for k in 0:(N+H.RECOVERY-1)]
            end
            @test maximum(abs,r.physical[1,:]-rise_curve(exact_rise,1-G/8)) < 1e-12
            @test maximum(abs,r.linear[1,:]-rise_curve(tangent_rise,0.75)) < 1e-12
            @test all(==((6+a)^2/4),r.physical[2,1:N])
            @test all(==(9+3a),r.linear[2,1:N])
            @test all(==(9),r.physical[2,N+1:end]) && all(==(9),r.linear[2,N+1:end])
            @test abs(r.peak[1]-0.765625*a^2/G) < 1e-12
            @test r.peak[2] == 0.25*a^2
        end
        ratios = [E.responses[i].peak[1]/E.responses[i+1].peak[1] for i in 1:3]
        @test 4.3 > ratios[1] > ratios[2] > ratios[3] > 4
        println("Rise error ratios on halving = ", ratios)
    end

    @testset "Interaction and cold limit" begin
        @test E.mixed[1,1:2] == [0,0]
        @test E.mixed[1,3] == -(1/8)^2 * 0.5 * (-0.5) * (12.25-9)
        @test iszero(E.mixed[2,:])
        mixed_linear = E.responses[1].linear - E.voltage_only.linear - E.flow_only.linear .+ L.ybar
        @test maximum(abs,mixed_linear) < 1e-12
        @test iszero(E.cold.L.D) && iszero(E.cold.L.C*E.cold.L.B)
        @test iszero(E.start.linear)
        @test E.start.physical[:,1:2] == [0 0.03125; 0.25 0.25]
        @test abs(E.start.physical[1,N]-0.125) < 1e-12
    end

    @testset "External equilibrium residuals in K and W" begin
        approx = E.accepted.ybar
        r = [-5/16384, 1/2048]
        @test E.accepted.residual == r
        @test E.accepted.C[1,4] == -approx[1]/16
        @test_throws ArgumentError H.equilibrium_ss(E.hot.model; ybar=approx, ubar=L.ubar)
        check(atol) = H.equilibrium_ss(E.hot.model; ybar=approx, ubar=L.ubar, atol, rtol=0.0)
        @test check(abs.(r)).residual == r
        @test_throws ArgumentError check([prevfloat(-r[1]), r[2]])
        @test_throws ArgumentError check([-r[1], prevfloat(r[2])])
        @test_throws DimensionMismatch check([0.001])
        @test_throws ArgumentError check([0.001, NaN])
    end
end
