# Synthetic conditioning and cost checks for the delayed-feedback replay.
if !isdefined(@__MODULE__, :DelayedFeedback)
    include("delayed_feedback.jl")
end

module SharedFeedbackQR
using NonlinearIdentification
using ..DelayedFeedback, ..FeedbackBands

first_run() = feedback_record(Ref(UInt64(20261223)),768,0.30)

function feedback_record(rng,n,gain;mixed=false)
    y,u = zeros(n),zeros(n)
    for k in eachindex(y)
        x = k > 3 ? u[k-3] : 0.
        prev = k > 1 ? y[k-1] : 0.
        drive = mixed && k > 4 ? x-1.30*u[k-4] : x
        y[k] = (mixed ? 0.65 : 0.92)*prev + gain*drive + 0.12*x^2 + 0.12*FeedbackBands.draw!(rng)
        latest = k < 8 ? 0. : y[8*fld(k,8)]
        u[k] = clamp(0.8*FeedbackBands.draw!(rng) - 0.35*latest,-1.,1.)
    end
    y,u
end

function stress(delta,scaled;prepared=false)
    y,u = first_run()
    u = 0.5 .+ delta .* u
    if scaled
        # Freeze at the first delivery, before any eligible targets.
        tr = fit_scaling(Experiment(y[1:8],u[1:8],1.))
        u = (u .- only(tr.ucenter)) ./ only(tr.uscale)
    end
    banks = [DelayedFeedback.bank(shared;prepared=shared && prepared,forgetting=0.98,on_gap=:reset) for shared in (false,true)]
    states = vcat(banks[1].states,banks[2].states)
    ranks = Int[]
    differences = Float64[]
    mismatches = 0
    digest = UInt64(0)
    for d in 8:8:752
        for k in d-7:d
            k in (81,249,497) && continue
            for state in states
                push!(state,y[k],u[k];timestamp=k)
            end
        end
        # Require a full delivered block after each missing acquisition.
        (d < 128 || first(states).seen < 8) && continue
        separate,joint = DelayedFeedback.snapshots_for.(banks)
        for age in 0:7
            t = d+age
            ms = (separate[age+1],joint[age+1])
            r = map(m -> only(m.model.equations).rank,ms)
            mismatches += r[1] != r[2]
            append!(ranks,r)
            p = map(ms) do m
                only(forecast(m,y[t-7:d],u[t-7:t];output_age=age).values)
            end
            push!(differences,abs(p[1]-p[2]))
            if scaled
                digest = UInt64(131) * digest + reinterpret(UInt64,round(Int64,p[2]*1e6))
            end
        end
    end
    @assert all(s -> s.nrows == 752-3-4*10 && s.gaps == 3,states)
    (;delta,scaled,n=length(differences),ranks=extrema(ranks),mismatches,
      gap=maximum(differences),digest)
end

payload(s) = sizeof(s.y) + sizeof(s.u) + sum(sizeof,s.factors) +
             sum(sizeof,s.scratch) + sum(sizeof,s.rows) + sum(sizeof,s.rounding) + sum(sizeof,s.arrived) + 2sum(sizeof,s.digits) + 2sum(terms -> sum(sizeof,terms),s.hidden) +
             sum(sizeof,s.largest) + sum(sizeof,s.next_largest) +
             sizeof(s.center) + sizeof(s.spread)

function ingest!(b,y,u)
    for k in eachindex(y), s in b.states
        push!(s,y[k],u[k];timestamp=k)
    end
end

function costs(shared)
    y,u = first_run()
    updates,extracts = Float64[],Float64[]
    bytes = 0
    for i in 1:8
        b = DelayedFeedback.bank(shared)
        dt = @elapsed ingest!(b,y,u)
        ds = @elapsed for _ in 1:16
            DelayedFeedback.snapshots_for(b)
        end
        bytes = sum(payload,b.states)
        i == 1 && continue
        push!(updates,dt*1e6/length(y))
        push!(extracts,ds*1e6/16)
    end
    (;shared,bytes,update_us=sort(updates)[4],bank_us=sort(extracts)[4])
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    for delta in (1e-6,0.), scaled in (false,true)
        println(SharedFeedbackQR.stress(delta,scaled))
    end
    println.(SharedFeedbackQR.costs.((false,true)))
end
