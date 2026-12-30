# Verify one held-input convention across a fitted map, a numerical ODE
# solver and a discrete-time state-space realization. Standalone fixture.
module ThermalReplay
using LinearAlgebra, Test, NonlinearIdentification
import ControlSystemsBase as CS
import ForwardDiff, Optimization, OptimizationOptimJL, SciMLBase
import OrdinaryDiffEqTsit5: Tsit5

const PERIOD = 0.125
const TRUE = (0.65, 1.7, 0.42) # seconds, K/V and K/V^2

# Physical temperature rise x, applied command u and positive coefficients.
function held_step(p,x,u)
    tau,k,g = p
    alpha = -expm1(-PERIOD/tau)
    x + alpha*(k*u + g*u^2 - x)
end
const LAW = ParametricMap(:thermal_step,held_step,[Y(1),U(1)])

# Independently integrate each held interval, exactly resetting the
# integrator at the discontinuity rather than smoothing the command.
function integrate(p,x0,u)
    tau,k,g = p
    f(x,v,t) = (k*v + g*v*v - x)/tau
    x = [x0]
    for v in u[1:end-1]
        prob = SciMLBase.ODEProblem(f,last(x),(0.,PERIOD),v)
        sol = SciMLBase.solve(prob,Tsit5();reltol=1e-12,abstol=1e-13,
                              save_everystep=false)
        SciMLBase.successful_retcode(sol) || error("integration failed")
        push!(x,last(sol.u))
    end
    x
end

function record(label,x0,u)
    Experiment(integrate(TRUE,x0,u),u,PERIOD;id=label,ynames=:rise,unames=:command,
               yunits="K",uunits="V")
end

# The package objective is a Float64 evaluation. Differentiate the
# scalar recurrence independently, and cross-check at nonoptimal points.
function loss(logp,records)
    p = exp.(logp)
    total = zero(eltype(p))
    for d in records
        x = d.y[1] + zero(eltype(p))
        for t in 2:length(d)
            x = held_step(p,x,d.u[t-1])
            total += abs2(x-d.y[t])/(length(d)-1)
        end
    end
    total/length(records)
end

function external_fit(logp,train)
    objective = Optimization.OptimizationFunction(loss,Optimization.AutoForwardDiff())
    problem = Optimization.OptimizationProblem(objective,logp,train)
    result = Optimization.solve(problem,OptimizationOptimJL.BFGS();maxiters=200,
                                abstol=1e-13,reltol=1e-13)
    SciMLBase.successful_retcode(result) || error("optimizer failed: $(result.retcode)")
    exp.(result.u)
end

function state_replay(p,d)
    tau,k,g = p
    continuous = CS.ss([-1/tau;;], [k/tau g/tau], [1.0;;], zeros(1,2))
    discrete = CS.c2d(continuous,PERIOD,:zoh)
    # Two linked features of one command, never two independent actuators.
    lifted = [d.u; d.u.^2]
    grid = range(0.0;step=PERIOD,length=length(d))
    CS.lsim(discrete,lifted,grid;x0=[d.y[1]]).y
end

function study()
    train = [record("A",0.0,[0.25 + 0.3*mod(k÷6,5) for k in 0:80]),
             record("B",1.3,[0.85 + 0.74sin(0.19k) for k in 0:124])]
    initial = [1.1,1.15,0.65]
    logp = log.(initial)
    objective(q) = map_loss(LAW,train,exp.(q);objective=:simulation,weighting=:records)
    @testset "Loss, derivatives and information boundary" begin
        for q in (logp,logp .+ [0.2,-0.05,0.1])
            @test objective(q) ≈ loss(q,train) rtol=2e-13
            g = ForwardDiff.gradient(w -> loss(w,train),q)
            h = cbrt(eps())
            fd = [(objective(q+h*e)-objective(q-h*e))/(2h) for e in eachcol(Matrix{Float64}(I,3,3))]
            @test g ≈ fd rtol=1e-7 atol=1e-9
        end
        a = train[1]
        u = vec(copy(a.u))
        u[20:end] .+= 1.0
        changed = integrate(TRUE,a.y[1],u)
        @test changed[1:20] == vec(a.y)[1:20]
        @test changed[21] > a.y[21]
        # With one binary command amplitude, u and u^2 are inseparable.
        binary = record("binary",0.9,Float64.(isodd.(1:16)))
        @test design_report(NARX([U(1),U(1)^2]),binary).rank == 1
        @test design_report(NARX([Y(1),U(1),U(1)^2]),binary).rank == 2
        @test design_report(NARX([Y(1),U(1),U(1)^2]),train).full_rank
        equivalent = (TRUE[1],TRUE[2]-0.2,TRUE[3]+0.2)
        @test all(held_step(TRUE,x,v) ≈ held_step(equivalent,x,v)
                  for (x,v) in zip(binary.y,binary.u))
        @test held_step(TRUE,0.9,0.5) != held_step(equivalent,0.9,0.5)
    end
    internal = fitmap(LAW,train,initial;objective=:simulation,weighting=:records,
                      lower=[0.1,0.,0.],upper=[3.,4.,2.],atol=1e-12,rtol=1e-10)
    other = external_fit(logp,train)
    held = record("C",0.65,[0.2 + 0.35*mod(k÷7,5) for k in 0:104])
    prediction = simulate(internal.model,held.u;history=prefix(held,1))
    score = only(metrics(prediction,held))
    realized = state_replay(internal.parameters,held)
    ode = integrate(internal.parameters,held.y[1],vec(held.u))
    @testset "Positive grey-box fit and two downstream simulators" begin
        @test internal.converged
        @test internal.parameters ≈ collect(TRUE) rtol=1e-7
        @test other ≈ internal.parameters rtol=1e-5
        @test all(>(0),other)
        @test objective(log.(other)) < 1e-12
        @test prediction.status === :ok && score.n == length(held)-1
        @test score.rmse < 1e-8
        @test maximum(abs,realized[1,2:end] .- prediction.values[1,2:end]) < 1e-11
        @test maximum(abs,ode[2:end] .- prediction.values[1,2:end]) < 1e-10
    end
    println("fitmap = ",internal.parameters,", independent optimizer = ",other)
    println("Held RMSE = ",score.rmse," K over ",score.n," targets")
    println("Max state-space error = ",maximum(abs,realized[1,2:end] .- prediction.values[1,2:end]),
            " K, max integration error = ",maximum(abs,ode[2:end] .- prediction.values[1,2:end])," K")
end
end

ThermalReplay.study()
