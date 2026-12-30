# Only the fixed development runs live here. The estimator never imports
# this file. No random stream, held-controller trial or evaluation option.
if !isdefined(@__MODULE__, :ServoFriction)
    include("servo_friction.jl")
end

if !isdefined(@__MODULE__, :ServoExchange)
    include("servo_exchange.jl")
end

module ServoTraining
import ..ServoExchange as X
using LinearAlgebra, NonlinearIdentification
import ..ServoFriction as S
const CTRL = S.Controller(22.,1.6)
const TRAIN = ((211,.035,.16,.115,2.4,.28),
               (253,-.08,-.24,.185,4.0,1.30),
               (237,.11,-.10,.235,5.1,2.35),
               (281,-.05,.32,.255,3.3,3.10))

# Continuous kinetic law, distinct from every candidate.
truth(v) = .28v + .08v*abs(v) + (.25+.55/(1+(v/.20)^2))*v/hypot(v,.040)
reference(t,a,w,phase) = a*(sin(w*t+phase)+.42sin(1.71w*t-.4phase)+.23sin(.46w*t+.7phase))
perturb(t,phase) = .00016*(sin(41t+phase)+.42cos(83t-.7phase))

function evolve(q,v,u,substeps)
    h = S.H/substeps
    accel(x,w) = (u-S.K*x-truth(w))/S.M
    for _ in 1:substeps
        k1,l1 = v,accel(q,v)
        k2,l2 = v+h*l1/2,accel(q+h*k1/2,v+h*l1/2)
        k3,l3 = v+h*l2/2,accel(q+h*k2/2,v+h*l2/2)
        k4,l4 = v+h*l3,accel(q+h*k3,v+h*l3)
        q += h*(k1+2k2+2k3+k4)/6
        v += h*(l1+2l2+2l3+l4)/6
    end
    q,v
end

function fixture(i::Int;substeps=8)
    i in eachindex(TRAIN) && substeps in (8,16) || throw(ArgumentError("development records 1:4 only"))
    n,q,v,a,w,phase = TRAIN[i]
    y,r,u = zeros(n),zeros(n-1),zeros(n-1)
    for k in 1:n
        t = (k-1)*S.H
        y[k] = q + perturb(t,phase)
        k==n && break
        r[k] = reference(t,a,w,phase)
        u[k] = S.command(CTRL,r[k],y[k],y[max(k-1,1)])
        q,v = evolve(q,v,u[k],substeps)
    end
    (;id="train$i",y,u,r)
end
training() = [fixture(i) for i in eachindex(TRAIN)]
observed(rows) = [(;d.id,d.y,d.u) for d in rows]

# Evaluate only on the SAME deterministic training runs. Every deployment
# call sees just the observed prefix, the controller and the planned reference.
function diagnostics(result,rows)
    result.status === :ok || error("fit unavailable")
    law = result.law
    function perrun(d)
        o = S.Origin(d.y[1:S.P],d.u[1:S.P])
        closed = S.forecast(law,o,CTRL,d.r[S.P+1:end])
        logged = S.replay(law,o,d.u[S.P+1:end])
        target = d.y[S.P+1:end]
        rms(x) = norm(x)/sqrt(length(x))
        package = S.training_record(d.id,d.y,d.u)
        sim = simulate(result.runs[result.best].model,package.u;
                       history=prefix(package,S.P),limit=S.LIMIT)
        sim.status===:ok && logged.status===:ok || error("invalid training replay")
        @assert maximum(abs,logged.positions-sim.values[1,S.P+1:end]) < 1e-10
        (;closed=closed.status===:ok ? rms(closed.positions-target) : Inf,
          logged=rms(logged.positions-target),n=length(target))
    end
    values = perrun.(rows)
    pooled(field) = sqrt(sum(abs2(getproperty(v,field)) for v in values)/length(values))
    curve(grid) = sqrt(sum(abs2(S.force(law,x)-truth(x)) for x in grid)/length(grid))
    (;logged=pooled(:logged),closed=pooled(:closed),curve=curve(.04:.04:1.20),
      tail=curve(1.4:.1:2.4),values)
end

function report(rows,results)
    println("Training resubstitution only. Units m, N and m/s. No assessment.")
    v = reduce(vcat,[(d.y[S.P+1:end]-d.y[S.P-1:end-2])/(2S.H) for d in rows])
    println("velocity proxy extrema ",extrema(v)," saturation ",
            sum(count(==(S.SAT),abs.(d.u)) for d in rows),"/",sum(length(d.u) for d in rows))
    for fit in results
        println(fit.kind," ",fit.status," ",[(q.reason,q.loss) for q in fit.runs])
        fit.status === :ok || continue
        d = diagnostics(fit,rows)
        println("  p ",fit.law.p," rank ",fit.info.rank," ratio ",fit.info.ratio," active ",fit.info.active)
        println("  logged ",d.logged," closed ",d.closed," curve ",d.curve," tail ",d.tail)
    end
end

# Export *only* the four deterministic training fixtures. Keep the
# independent fitter's inputs separate from our fitted coefficients.
function packets(rows,fits)
    training = X.training_text(observed(rows))
    model = X.law_text(training,fits)
    issue = map(rows) do d
        origin = S.Origin(d.y[1:S.P],d.u[1:S.P])
        plan = X.plan_text(d.id,origin,CTRL,d.r[S.P+1:end])
        output = X.issue(model,plan;training_sha=X.digest(training),model_sha=X.digest(model),
                         plan_sha=X.digest(plan))
        (;id=d.id,plan,output)
    end
    (;training,model,issue)
end

function export_training(packet)
    base = joinpath(@__DIR__,"..","logs")
    inputs = mkpath(joinpath(base,"training_inputs"))
    outputs = mkpath(joinpath(base,"training_outputs"))
    write(joinpath(inputs,"training.tsv"),packet.training)
    write(joinpath(outputs,"laws.tsv"),packet.model)
    println("Training SHA-256 ",X.digest(packet.training))
    println("Model SHA-256 ",X.digest(packet.model))
    for unit in packet.issue
        write(joinpath(inputs,unit.id*".plan.tsv"),unit.plan)
        write(joinpath(outputs,unit.id*".issued.tsv"),unit.output)
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    isempty(ARGS) || ARGS==["--export-training"] || error("expected no flag or --export-training")
    ServoFriction.BLAS.set_num_threads(1)
    dev = ServoTraining.training()
    fits = ServoFriction.train(ServoTraining.observed(dev))
    ServoTraining.report(dev,fits)
    isempty(ARGS) || ServoTraining.export_training(ServoTraining.packets(dev,fits))
end
