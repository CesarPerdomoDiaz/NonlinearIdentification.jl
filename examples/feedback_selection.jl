# Synthetic replay. Command offsets affect the log, never the controller.
if !isdefined(@__MODULE__, :SharedFeedbackQR)
    include("shared_feedback_qr.jl")
end

module FeedbackSelection
using NonlinearIdentification
using ..DelayedFeedback, ..FeedbackBands, ..SharedFeedbackQR

const SOLVER = FROLS(max_terms=5,forced=[1,2])
indices(m) = only(m.model.equations).selected

function snapshot(plan)
    m = fit(plan,SOLVER)
    eq = only(m.model.equations)
    @assert eq.rank == length(eq.selected) == 5 && eq.selected[1:2] == [1,2]
    m
end

function issue(m,y,u,d,age)
    t = d+age
    f = forecast(m,view(y,t-7:d),view(u,t-7:t);output_age=age)
    @assert f.status === :ok && isfinite(only(f.values))
    only(f.values)
end

# Reproduce the raw dense paths in feedback_sparse_offset.py.
function replay(tiny,shift)
    rng = Ref(UInt64(20261223))
    bank = DelayedFeedback.bank(true;prepared=true,forgetting=0.98)
    state = only(bank.states)
    digest = UInt64(0)
    for run in 1:4
        y,u = SharedFeedbackQR.feedback_record(rng,768,0.30)
        if tiny && run == 1
            u[1:8] .*= 1e-8
        end
        run >= 3 && (u .+= shift)
        reset_history!(state)
        for k in eachindex(y)
            push!(state,y[k],u[k];timestamp=k)
            k in (128,384,752) || continue
            @assert state.nrows == (run-1)*758 + k-10
            for age in 0:7
                m = snapshot(bank.plans[age+1])
                pred = issue(m,y,u,k,age)
                for v in (run,k,age,indices(m)[3:5]...,round(Int,pred*1e7))
                    digest = digest*UInt64(131) + reinterpret(UInt64,Int64(v))
                end
            end
        end
    end
    digest
end

function train(records,offset)
    bank = DelayedFeedback.bank(true;prepared=true)
    state = only(bank.states)
    for (y,u) in records
        reset_history!(state)
        for k in eachindex(y)
            push!(state,y[k],u[k]+offset)
        end
    end
    @assert state.nrows == 4*118
    snapshot.(bank.plans)
end

function errors(models,record,offset)
    y,commands = record
    u = commands .+ offset
    [abs(issue(models[a+1],y,u,d,a) - y[d+a+3]) for d in (32,64,112) for a in 0:7]
end

# Calibrate across complete independent units. Never pool dependent origins.
function radii(models,calibration,offset)
    length(calibration) == 19 || throw(ArgumentError("expected 19 calibration units"))
    scores = hcat([errors(models,r,offset) for r in calibration]...)
    k = ceil(Int,(size(scores,2)+1)*(9//10))
    whole = sort(vec(maximum(scores;dims=1)))[k]
    point = sort(scores;dims=2)[:,k]
    (;whole,point)
end

function assess(b,e)
    hit = e .<= b.point
    [Float64(maximum(e) <= b.whole),2*b.whole,Float64(all(hit)),
     2*sum(b.point)/length(e),sum(hit)/length(e)]
end

function study(;panels=128,seed=20261224)
    rng = Ref(UInt64(seed))
    changed = 0
    totals = zeros(5,4)
    for _ in 1:panels
        records = [SharedFeedbackQR.feedback_record(rng,128,0.30+0.06*FeedbackBands.draw!(rng))
                   for _ in 1:24]
        training,calibration,test = records[1:4],records[5:23],records[24]
        base,shifted = train(training,0.),train(training,2.)
        changed += count(i -> !issetequal(indices(base[i]),indices(shifted[i])),1:8)
        b0 = radii(base,calibration,0.)
        b1 = radii(base,calibration,2.)
        b2 = radii(shifted,calibration,2.)
        e0 = errors(base,test,0.)
        e1 = errors(base,test,2.)
        e2 = errors(shifted,test,2.)
        totals .+= hcat(assess(b0,e0),assess(b0,e1),assess(b1,e1),assess(b2,e2))
    end
    (;changed,whole=Int.(totals[1,:]),width=totals[2,:]/panels,
      point_all=Int.(totals[3,:]),point_width=totals[4,:]/panels,
      point_coverage=totals[5,:]/panels)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    for tiny in (false,true), shift in (0,2)
        println((;tiny,shift,digest=FeedbackSelection.replay(tiny,shift)))
    end
    println(FeedbackSelection.study())
end
