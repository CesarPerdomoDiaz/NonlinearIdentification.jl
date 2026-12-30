# Rolling forecasts with a fixed input-only basis and delayed response batches.
if !isdefined(@__MODULE__, :FeedbackBands)
    include("feedback_bands.jl")
end

module DelayedOnline
using NonlinearIdentification
using ..FeedbackBands

const SPEC = NARX([constant(),U(1),U(2),U(3)^2])

function replay(n,block,decay;io=nothing)
    n >= 512 && block in (1,32) && n % block == 0 || throw(ArgumentError("invalid replay size"))
    state = OnlineQR(SPEC,Experiment([0.],[0.],1.);horizon=3,forgetting=decay)
    rng = Ref(UInt64(20261221))
    inputs,outputs = zeros(block),zeros(block)
    u = zeros(6) # input history for the synthetic plant
    recent = zeros(3)
    # Commands are current. This input-only dictionary needs no measured outputs.
    no_outputs = Float64[]
    pending = fill(NaN,block+3)
    sse,counted = zeros(3),zeros(Int,3)
    checksum = UInt64(0)
    for record in 1:2
        reset_history!(state)
        fill!(u,0.)
        e = 0.
        for t in 1:n
            # Acquisition. Neither fit nor scoring sees y until its block closes.
            x = FeedbackBands.draw!(rng)
            e = 0.8*e + 0.03*FeedbackBands.draw!(rng)
            u[mod1(t,6)] = x
            b = record == 2 && t > n÷2 ? -0.45 : 0.65
            inputs[mod1(t,block)] = x
            outputs[mod1(t,block)] = t < 6 ? e :
                0.1 + b*u[mod1(t-3,6)] - 0.2*u[mod1(t-4,6)] + 0.3*u[mod1(t-5,6)]^2 + e

            if t % block == 0
                for j in 1:block
                    k = t-block+j
                    slot = mod1(k,length(pending))
                    if isfinite(pending[slot])
                        phase = record == 1 || k <= n÷2 ? 1 : k <= n÷2+128 ? 2 : 3
                        sse[phase] += abs2(pending[slot]-outputs[j])
                        counted[phase] += 1
                        pending[slot] = NaN
                    end
                    push!(state,outputs[j],inputs[j];timestamp=k)
                end
            end
            if 129 <= t <= n-3 && (t-129) % 8 == 0
                @assert state.nrows == (record-1)*(n-5) + (t÷block)*block-5
                for j in 1:3
                    recent[j] = u[mod1(t-3+j,6)]
                end
                f = forecast(fit(state),no_outputs,recent;output_age=3)
                @assert f.status === :ok
                pred = only(f.values)
                target = t+3
                slot = mod1(target,length(pending))
                @assert isnan(pending[slot]) && isfinite(pred)
                pending[slot] = pred
                for z in (record,target,state.nrows,round(Int,pred*1e7))
                    checksum = checksum*UInt64(131) + reinterpret(UInt64,Int64(z))
                end
                isnothing(io) || println(io,join((block,decay,record,target,state.nrows,pred),","))
            end
        end
        @assert all(isnan,pending) && state.nrows == record*(n-5)
    end
    # Numeric payload only. No array headers, temporary allocations or snapshots.
    qr_bytes = sizeof(state.y)+sizeof(state.u)+sum(sizeof,state.factors)+
               sum(sizeof,state.scratch)+sum(sizeof,state.rows)+ sum(sizeof,state.rounding)+ sum(sizeof,state.arrived)+ 2sum(sizeof,state.digits) + 2sum(terms -> sum(sizeof,terms),state.hidden)+
               sum(sizeof,state.largest)+sum(sizeof,state.next_largest)+
               sizeof(state.center)+sizeof(state.spread)
    replay_bytes = sum(sizeof,(inputs,outputs,u,recent,no_outputs,pending,sse,counted))
    (;n,block,decay,rows=state.nrows,counted,rmse=sqrt.(sse ./ counted),
      qr_bytes,replay_bytes,checksum)
end

function study(io=nothing)
    for n in (4096,65536), block in (1,32), decay in (1.,0.98)
        println(replay(n,block,decay;io=n==4096 ? io : nothing))
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    isempty(ARGS) ? DelayedOnline.study() : open(DelayedOnline.study,only(ARGS),"w")
end
