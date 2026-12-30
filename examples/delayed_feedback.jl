# Synthetic feedback replay. Delivery happens before the command at a block boundary.
if !isdefined(@__MODULE__, :FeedbackBands)
    include("feedback_bands.jl")
end

module DelayedFeedback
using NonlinearIdentification
using ..FeedbackBands

function spec(age)
    inputs = [U(i) for i in 1:8]
    NARX(vcat([constant(),Y(age+1)],inputs,inputs.^2);warmup=8)
end

# Only this negative control can see measurements still in transit.
function invalid_control(model,delivered,pending_y,age,commands)
    actual = vcat(delivered[age+1:end],pending_y[1:age])
    only(forecast(model,actual,commands).values)
end

function bank(shared;prepared=false,kwargs...)
    prepared && !shared && throw(ArgumentError("preparation requires shared=true"))
    template = Experiment([0.],[0.],1.)
    specs = spec.(0:7)
    inputs = U.(1:8)
    joint = NARX(vcat([constant()],inputs,inputs.^2,Y.(1:8));warmup=8)
    states = [OnlineQR(s,template;horizon=3,kwargs...) for s in (shared ? [joint] : specs)]
    plans = prepared ? [OnlineSubset(only(states),s) for s in specs] : nothing
    (;states,specs,plans)
end

function snapshots_for(b)
    !isnothing(b.plans) && return fit.(b.plans)
    length(b.states) == 1 && return [fit(only(b.states),s) for s in b.specs]
    fit.(b.states)
end

function trajectory(rng,run,io;shared=false,prepared=false)
    b = bank(shared;prepared)
    states = b.states
    snapshots = DirectModel[]
    y = 0.
    delivered = zeros(8)
    block_y,block_u = zeros(8),zeros(8)
    commands = zeros(8)
    # Delay to receipt is at most 3 + 7 samples. No historical arrays.
    pending = fill(NaN,3,11)
    sse = zeros(3)
    release = zeros(3)
    issued = abstained = scored = 0
    digest = UInt64(0)
    for t in 1:768
        age = t % 8
        k = mod1(t,8)
        x = commands[6] # u[t-3] before appending u[t]
        y = 0.92*y + 0.30*x + 0.12*x^2 + 0.12*FeedbackBands.draw!(rng)
        block_y[k] = y
        if age == 0
            copyto!(delivered,block_y)
        end
        command = clamp(0.8*FeedbackBands.draw!(rng) - 0.35*delivered[end],-1.,1.)
        block_u[k] = command
        for j in 1:7
            commands[j] = commands[j+1]
        end
        commands[8] = command

        if age == 0
            for j in 1:8
                sample = t-8+j
                slot = mod1(sample,11)
                if isfinite(pending[1,slot])
                    for l in 1:3
                        err = abs2(pending[l,slot]-delivered[j])
                        sse[l] += err
                        (sample-3) % 8 == 0 && (release[l] += err)
                        pending[l,slot] = NaN
                    end
                    scored += 1
                end
                for state in states
                    push!(state,delivered[j],block_u[j];timestamp=sample)
                end
            end
            if 128 <= t <= 752
                @assert all(s -> s.nrows == t-10,states)
                snapshots = snapshots_for(b)
            end
        end

        128 <= t <= 759 || continue
        history = view(delivered,age+1:8)
        fixed = forecast(snapshots[8],history,commands;output_age=age)
        clock = forecast(snapshots[age+1],history,commands;output_age=age)
        current = forecast(snapshots[1],history,commands;output_age=age)
        @assert fixed.status === clock.status === :ok
        if age == 0
            @assert current == clock
            issued += 1
        else
            @assert current.status === :unavailable && isnan(only(current.values))
            abstained += 1
        end
        invalid = invalid_control(snapshots[1],delivered,block_y,age,commands)
        pred = (only(fixed.values),only(clock.values),invalid)
        @assert all(isfinite,pred)
        age == 0 && @assert pred[2] == pred[3]
        age == 7 && @assert pred[1] == pred[2]
        slot = mod1(t+3,11)
        @assert isnan(pending[1,slot])
        pending[:,slot] .= pred
        rows = states[1].nrows
        @assert rows == t-age-10
        for value in (run,t+3,rows,round.(Int,pred .* 1e7)...)
            digest = digest*UInt64(131) + reinterpret(UInt64,Int64(value))
        end
        isnothing(io) || println(io,join((run,t+3,rows,pred...),","))
    end
    @assert scored == 632 && issued == 79 && abstained == 553 && all(isnan,pending)
    (;rmse=sqrt.(sse ./ scored),release=sqrt.(release ./ issued),issued,abstained,digest)
end

function study(io=nothing;shared=false,prepared=false)
    rng = Ref(UInt64(20261223))
    runs = [trajectory(rng,i,io;shared,prepared) for i in 1:16]
    checksum = UInt64(0)
    for r in runs
        checksum = checksum * UInt64(131)^(632*6) + r.digest
    end
    (;rmse=sum(r.rmse for r in runs)/16,release=sum(r.release for r in runs)/16,
      issued=sum(r.issued for r in runs),abstained=sum(r.abstained for r in runs),checksum)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    result = isempty(ARGS) ? DelayedFeedback.study() : open(DelayedFeedback.study,only(ARGS),"w")
    println(result)
end
