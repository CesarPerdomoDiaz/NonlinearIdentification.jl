module HeaterPITests
# Run from the package root with the package project active.
using Test, LinearAlgebra
import NonlinearIdentification as NI
include(joinpath(@__DIR__,"..","examples","heater_pi.jl"))
const H = HeaterPI

function replay(m,T0,power)
    d = NI.Experiment([T0],[power[1]],H.Ts; H.channels...)
    p = NI.simulate(m,[power;last(power)]; history=NI.prefix(d,1))
    @assert p.status == :ok
    vec(p.values)[2:end]
end

@testset "Synthetic heater PI" begin
    runs = H.training()
    c = H.design()
    m = c.model
    @testset "Two resets and a local model" begin
        x = NI.designmatrix(NI.NARX(H.terms()),runs)
        @test size(x.X) == (240,4)
        @test x.rows == [(id=d.id,k=k) for d in runs for k in 2:length(d)]
        @test x.X[[1,121],2] == [20.,66.]
        @test x.X[:,4] == vcat([vec(d.u)[1:end-1] for d in runs]...)
        @test only(m.equations).rank == 4 && m.warmup == 1
        @test m.yunits == ["°C"] && m.uunits == ["W"]
        @test 0 < c.P0 < c.limit_W
        @test H.model_step(m,c.T0,c.P0) ≈ c.T0 atol=1e-12
        h = 0.001
        F(x,p) = only(replay(m,c.T0+x,[c.P0+p]))
        slope(f) = (f(h)-f(-h))/(2h)
        a = slope(x -> F(x,0.))
        b = slope(p -> F(0.,p))
        @test a ≈ c.a atol=1e-10
        @test b ≈ c.b atol=1e-10
        bend = F(8.,0.) - c.T0 - 8*c.a
        @test bend ≈ 64*only(m.equations).coefficients[3] atol=1e-11
        @test abs(bend) > 1e-4
        # Independently differentiate the continuous energy balance at equilibrium.
        g = 1.5 + 8e-9*(c.T0+273.15)^3
        aa = exp(-g*H.Ts/H.capacity)
        @test c.a ≈ aa rtol=0.001
        @test c.b ≈ (1-aa)/g rtol=0.001
        @test H.heat_step(c.T0,H.loss_W(c.T0)) == c.T0
        println("fitted slopes ", (c.a,c.b), " central ",(a,b)," 8 K bend ",bend)
    end
    @testset "Delay is inside the design" begin
        # Perturb physical temperature, delayed reading and integral power separately.
        function lifted(v)
            e = -v[2]
            P = c.P0 + c.Kp*e + v[3]
            [H.model_step(m,c.T0+v[1],P)-c.T0, v[1], v[3]+H.Ts*c.Ki*e]
        end
        V = 0.001*Matrix{Float64}(I,3,3)
        J = hcat([(lifted(v)-lifted(-v))/0.002 for v in eachcol(V)]...)
        @test sort(eigvals(J)) ≈ sort(collect(c.poles)) atol=1e-8
        @test sort(H.local_poles(c)) ≈ sort(collect(c.poles)) atol=1e-12
        fast = H.local_poles(c;delay=0)
        @test sum(fast) ≈ 1+c.a-c.b*c.Kp
        @test prod(fast) ≈ c.a-c.b*c.Kp+c.b*H.Ts*c.Ki
        @test length(H.local_poles(c;delay=2)) == 4
        println("central loop poles ",eigvals(J))
    end
    @testset "Independent paths and physical limits" begin
        ref = [fill(58.,30);fill(28.,38);fill(82.,31);fill(50.,110)]
        s = H.rollout(c,ref;plant=:model,delay=2)
        q = H.rollout(c,ref;plant=:heater,delay=2)
        @test s.T_C[2:end] ≈ replay(m,c.T0,s.applied_W) atol=1e-10
        @test maximum(abs,s.applied_W-q.applied_W) > 1e-5
        @test q.measured_C == [c.T0;c.T0;q.T_C[1:end-3]]
        @test extrema(q.applied_W) == (0.,c.limit_W)
        @test q.applied_W == clamp.(q.requested_W,0.,c.limit_W)
        @test length(q.T_C) == length(ref)+1 && length(q.time_s) == length(ref)
        @test q.time_s[2] == H.Ts && isapprox(last(q.T_C),c.T0;atol=1e-4)
        e = ref - q.measured_C
        @test q.requested_W ≈ c.P0 .+ c.Kp .* e .+ q.integral_W[1:end-1]
        freeze = ((q.requested_W .>= c.limit_W) .& (e .> 0)) .|
                 ((q.requested_W .<= 0) .& (e .< 0))
        @test any(freeze) && all(iszero,diff(q.integral_W)[freeze])
        @test diff(q.integral_W)[.!freeze] ≈ (c.Ki*H.Ts).*e[.!freeze] atol=1e-10
        suffix = H.rollout(c,[ref[1:30];60.];delay=2)
        @test suffix.applied_W[1:30] == q.applied_W[1:30]
        @test suffix.T_C[1:31] == q.T_C[1:31]
        @test suffix.applied_W[31] != q.applied_W[31]
        high = H.step_return(c;target_C=86.,return_C=48.)
        free = H.step_return(c;target_C=86.,return_C=48.,antiwindup=false)
        @test H.loss_W(86.) > c.limit_W
        @test high.stats.return_W == 0 && free.stats.return_W == c.limit_W
        @test high.stats.clipped_s < free.stats.clipped_s
        @test all(iszero, high.path.integral_W[1:61])
        @test free.path.integral_W[61] > c.limit_W
        @test high.stats.final_C ≈ 48 atol=0.01
        println("86 → 48 °C first return powers ",(high.stats.return_W,free.stats.return_W))
    end
    @testset "Configuration guards" begin
        @test_throws ArgumentError H.design(m;limit_W=40)
        @test_throws ArgumentError H.design(m;pair=(0.2,0.3))
        @test_throws ArgumentError H.rollout(c,[51.];delay=-1)
        @test_throws ArgumentError H.rollout(c,[51.];delay=true)
        @test_throws ArgumentError H.rollout(c,[51.,NaN])
        @test_throws ArgumentError H.rollout(c,['1'])
        @test_throws ArgumentError H.rollout(c,[51.];plant=:unknown)
    end
end

end
