module Latent

using LinearAlgebra
import Main.NonlinearIdentification as NI
include("plant.jl")
using .LatentPlant: TS, SIGMA

const METHODS = (:linear, :package, :pem)
const ENDPOINTS = (:free, :one_step)
const MAX_OUTPUT = 20.0
const START = (0.55, 0.25, 0.12)

struct Failure <: Exception
    reason::Symbol
end

function failure(err, fallback)
    err isa InterruptException && rethrow()
    err isa Failure ? (err.reason, string(err.reason)) : (fallback, sprint(showerror,err))
end

function check_record(d)
    keys(d) == (:u,:y) || throw(ArgumentError("provide only command and observation"))
    n = length(d.y)
    n >= 8 && length(d.u) == n || throw(DimensionMismatch("invalid record length"))
    for v in (d.u,d.y)
        v isa Vector{Float64} && all(isfinite,v) && iszero(v[1]) && iszero(v[2]) ||
            throw(ArgumentError("expected finite vectors with a two-tick zero reset"))
    end
    3:n
end

experiment(y,u) = NI.Experiment(y,u,TS; availability=:scheduled)

Base.@kwdef mutable struct Work
    cap::Int
    attempts::Int = 0
    design_rank::Union{Missing,Int} = missing
    ls_solves::Union{Missing,Int} = 0
    transitions::Int = 0
    observations::Int = 0
    iterations::Union{Missing,Int} = missing
    f_calls::Union{Missing,Int} = missing
    g_calls::Union{Missing,Int} = missing
    convergence::Union{Missing,Bool} = missing
end

function count_call!(w, transition)
    transition ? (w.transitions += 1) : (w.observations += 1)
    w.transitions + w.observations <= w.cap || throw(Failure(:budget))
end

function solver_report!(w, result)
    for name in (:iterations, :f_calls, :g_calls)
        v = hasproperty(result,name) ? getproperty(result,name) : missing
        v isa Integer && v >= 0 && setproperty!(w,name,Int(v))
    end
    # Retain unknown convergence as a distinct failure across solver versions.
    flags = [getproperty(result,s) for s in (:x_converged,:f_converged,:g_converged)
             if hasproperty(result,s) && getproperty(result,s) isa Bool]
    if hasproperty(result,:converged) && result.converged isa Bool
        w.convergence = result.converged
    elseif !isempty(flags)
        w.convergence = any(flags)
    end
    ismissing(w.convergence) && throw(Failure(:unknown_convergence))
    w.convergence || throw(Failure(:nonconverged))
end

function solve(method,d,w,pem)
    method === :pem && isnothing(pem) && throw(Failure(:not_run))
    w.attempts = 1
    n = length(d.y)
    f = method === :linear ? identity : tanh
    X = hcat(d.y[2:n-1], d.y[1:n-2], f.(d.u[1:n-2]))
    sv = svdvals(X)
    w.design_rank = count(>(1e-10*first(sv)),sv)
    w.design_rank == 3 || throw(Failure(:rank))
    model = state = nothing
    if method === :linear
        w.ls_solves = 1
        θ = X \ d.y[3:n]
    elseif method === :package
        spec = NI.NARX([NI.Y(1), NI.Y(2), NI.basis(:saturation,tanh,NI.U(2))])
        w.ls_solves = 1
        model = NI.fit(spec,experiment(d.y,d.u),NI.LeastSquares())
        eq = only(model.equations)
        model.warmup == 2 && eq.rank == 3 || throw(Failure(:structure))
        θ = copy(eq.coefficients)
    else
        # The two known zero lags never enter the PEM objective.
        result = pem(d.u[3:n],d.y[3:n],w)
        w.transitions + w.observations <= w.cap || throw(Failure(:budget))
        solver_report!(w,result.res)
        min(w.transitions,w.observations) > 0 || throw(Failure(:empty_callbacks))
        length(result.p) == 3 || throw(Failure(:parameter_count))
        state = Tuple(Float64.(result.p))
        a,c,b = state
        θ = [a+c, -a*c, b]
    end
    all(isfinite,θ) || throw(Failure(:parameters))
    # Compute the larger modulus without squaring a potentially huge pole.
    h = abs(θ[1])/2
    radius = if θ[2] >= 0
        h + hypot(h,sqrt(θ[2]))
    else
        z = sqrt(-θ[2])
        h <= z ? z : h + sqrt(h-z)*sqrt(h+z)
    end
    isfinite(radius) || throw(Failure(:nonfinite_radius))
    (; θ, radius, model, state)
end

function fit_route(method,d,targets,pem)
    targets == 3:length(d.y) || throw(ArgumentError("noncanonical fit targets"))
    w = Work(cap=2500*length(targets), ls_solves=method === :pem ? missing : 0)
    solver = method === :linear ? :least_squares :
             method === :package ? :NI_LeastSquares : :nonlinear_pem
    result = @timed try
        (solve(method,d,w,pem), :ok, "")
    catch err
        status, detail = failure(err,:fit_error)
        w.transitions + w.observations > w.cap && (status = :budget)
        (nothing,status,detail)
    end
    fit, status, detail = result.value
    cost = (; solver, w.attempts, w.design_rank, w.ls_solves, w.transitions,
            w.observations, w.cap, w.iterations, w.f_calls, w.g_calls, w.convergence,
            seconds=result.time, bytes=result.bytes, gc_seconds=result.gctime)
    (; method, targets, status, detail, fit, cost)
end

"""Fit each route exactly once. No evaluation record is an argument."""
function fit_all(training; pem=nothing)
    targets = check_record(training)
    [fit_route(method,training,targets,pem) for method in METHODS]
end

function issue!(out,k,y)
    isfinite(y) || throw(Failure(:nonfinite))
    abs(y) <= MAX_OUTPUT || throw(Failure(:limit))
    out[k] = y
end

function package_path!(out, model, u, observations)
    p = if isnothing(observations)
        reset = experiment(zeros(2),u[1:2])
        NI.simulate(model,u; history=NI.prefix(reset,2),limit=MAX_OUTPUT)
    else
        NI.predict(model,experiment(observations,u); limit=MAX_OUTPUT)
    end
    p.initialization == 2 && length(p.valid) == length(u) || throw(Failure(:mask))
    for k in 3:length(u)
        p.valid[k] || throw(Failure(:limit_exceeded in p.warnings ? :limit : :nonfinite))
        issue!(out,k,p.values[1,k])
    end
end

function linear_path!(out,θ,u,observations)
    history = isnothing(observations) ? out : observations
    for k in 3:length(u)
        issue!(out,k,θ[1]*history[k-1] + θ[2]*history[k-2] + θ[3]*u[k-2])
    end
end

# The fitted system is linear in state. Under the frozen noise assumptions
# its one-step conditional mean uses a Kalman update after each prediction.
function state_path!(out,params,u,observations)
    a,c,b = params
    A = [a 0.; 1. c]
    Q = Diagonal([SIGMA[1]^2,SIGMA[2]^2])
    R = SIGMA[3]^2
    P, x = zeros(2,2), zeros(2)
    for k in 3:length(u)
        issue!(out,k,x[2])
        k == length(u) && break
        if !isnothing(observations)
            K = P[:,2] / (P[2,2] + R)
            x += K * (observations[k]-x[2])
            M = I - K*[0. 1.]
            P = A*(M*P*M' + R*K*K')*A' + Q
        end
        x = A*x + [b*tanh(u[k]),0.]
        # The next observable can remain finite even if the hidden state overflows.
        # Apply the failure rule to the observable at its issue tick.
    end
end

function score_route(route,d,targets,endpoint)
    targets == 3:length(d.y) || throw(ArgumentError("noncanonical score targets"))
    out = fill(NaN,length(d.y))
    out[1:2] .= 0
    status, detail = route.status, route.detail
    observations = endpoint === :free ? nothing : d.y
    if status === :ok
        try
            f = route.fit
            if route.method === :linear
                linear_path!(out,f.θ,d.u,observations)
            elseif route.method === :package
                package_path!(out,f.model,d.u,observations)
            else
                state_path!(out,f.state,d.u,observations)
            end
        catch err
            status, detail = failure(err,:prediction_error)
        end
    end
    fail = findfirst(!isfinite,out)
    n = length(targets)
    nfinite = isnothing(fail) ? n : fail-3
    status === :ok && !isnothing(fail) && (status = :incomplete)
    rmse = p95 = status === :not_run ? missing : Inf
    bias = missing
    if status === :ok
        e = out[targets] - d.y[targets]
        values = (norm(e)/sqrt(n), sort(abs.(e))[cld(95*n,100)], sum(e)/n)
        if all(isfinite,values)
            rmse,p95,bias = values
        else
            status = :metric_failure
        end
    end
    (; route.method, endpoint, targets, n, nfinite, status, detail,
       first_failed=route.status === :ok ? fail : nothing,
       rmse,p95,bias, values=out[targets], input=:scheduled,
       outputs=endpoint === :free ? :reset_only : :through_previous)
end

"""Two path rows per registered route, including skipped and failed fits."""
function score_all(fits,record)
    targets = check_record(record)
    Tuple(r.method for r in fits) == METHODS || throw(ArgumentError("incomplete route roster"))
    [score_route(r,record,targets,e) for r in fits for e in ENDPOINTS]
end

end
