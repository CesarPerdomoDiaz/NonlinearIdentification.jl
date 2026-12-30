# julia --project=. examples/online_benchmark.jl [sample_count [budget_ns]]
if !isdefined(@__MODULE__, :DelayedOnline)
    include("delayed_online.jl")
end

module OnlineBenchmark
using NonlinearIdentification, LinearAlgebra
using ..DelayedOnline: SPEC
using ..FeedbackBands: draw!

# Always use the same commands and innovations for both delivery patterns.
function signals(n)
    rng = Ref(UInt64(20261221))
    y, u = zeros(n), zeros(n)
    e = 0.0
    for t in 1:n
        u[t] = draw!(rng)
        e = 0.8*e + 0.03*draw!(rng)
        if t > 5
            gain = t <= n÷2 ? 0.65 : -0.45
            y[t] = 0.1 + gain*u[t-3] - 0.2*u[t-4] + 0.3*u[t-5]^2 + e
        end
    end
    y, u
end

function deliver!(state, y, u, t, block)
    for k in t-block+1:t
        push!(state, y[k], u[k]; timestamp=k)
    end
    nothing
end

function snapshot(state, u, t)
    # Retain only the three known commands. This input-only dictionary
    # never needs a response, even if an entire block is still in transit.
    f = forecast(fit(state), Float64[], view(u,t-2:t); output_age=3)
    f.status === :ok || error("failed online forecast")
    only(f.values)
end

# Include lag history and all active and inactive QR buffers. Track metadata
# separately via the size of the reachable Julia object graph.
function retained(state)
    numeric = sizeof(state.y) + sizeof(state.u) + sum(sizeof, state.factors) +
              sum(sizeof, state.scratch) + sum(sizeof, state.rows) + sum(sizeof, state.rounding) + sum(sizeof, state.arrived) + 2sum(sizeof, state.digits) + 2sum(terms -> sum(sizeof,terms),state.hidden) +
              sum(sizeof, state.largest) + sum(sizeof, state.next_largest) +
              sizeof(state.center) + sizeof(state.spread)
    (;numeric, reachable=Base.summarysize(state))
end

function replay(y, u, block, ::Val{timed}) where timed
    n = length(y)
    state = OnlineQR(SPEC, Experiment([0.],[0.],1.); horizon=3)
    delivery = zeros(Int, (n-128)÷block)
    extraction = zeros(Int, (n-128)÷32)
    forecasts = zeros(length(extraction))
    for t in block:block:128
        deliver!(state, y, u, t, block)
    end
    initial = retained(state)
    # Same acquisition order for both passes. Skip clock reads while counting bytes.
    for t in 129:n
        if t % block == 0
            j = (t-128)÷block
            if timed
                start = time_ns()
                deliver!(state, y, u, t, block)
                delivery[j] = time_ns() - start
            else
                delivery[j] = @allocated deliver!(state, y, u, t, block)
            end
        end
        if t % 32 == 16
            j = (t-128)÷32 + 1
            state.nrows == (t÷block)*block-5 || error("stale or premature fit")
            if timed
                start = time_ns()
                forecasts[j] = snapshot(state, u, t)
                extraction[j] = time_ns() - start
            else
                extraction[j] = @allocated (forecasts[j] = snapshot(state, u, t))
            end
        end
    end
    (;delivery, extraction, forecasts, rows=state.nrows, initial, final=retained(state),
      coefficients=only(fit(state).model.equations).coefficients)
end

# Independent dense design, excluding all undelivered labels. No forgetting.
function reference(y, u, stop)
    X = hcat(ones(stop-5), u[3:stop-3], u[2:stop-4], u[1:stop-5].^2)
    X \ y[6:stop]
end

function latency(ns, budget_ns)
    s = sort(ns)
    q(p) = s[cld(p*length(s),100)]
    (;count=length(s), p50=q(50), p95=q(95), p99=q(99), worst=last(s),
      budget_ns, over_budget=count(>(budget_ns),s))
end

"""
Compare single-sample delivery and 32-sample bursts using block=1 or 32.
Nanoseconds per burst include all timestamped insertions. Snapshot time
includes fit and a three-step forecast every 32 samples. Allocated bytes
come from a separate replay. Neither timer includes signal generation,
instrumentation storage or dense checks. GC remains enabled. These are
host observations, without a hardware deadline or sensor transport model.
The observational budget applies to each kernel separately. Report
exceedances without failing on time. Compare estimator size after 128
samples and at the end. The benchmark itself stores full traces.
"""
function bench(n::Int, block::Int; budget_ns::Int=1_000_000)
    n >= 256 && n % 32 == 0 && block in (1,32) ||
        throw(ArgumentError("choose a multiple of 32 >= 256 and block 1 or 32"))
    budget_ns > 0 || throw(ArgumentError("budget_ns must be positive"))
    y, u = signals(n)
    for mode in (Val(true), Val(false))
        replay(y[1:256], u[1:256], block, mode)
    end
    run = replay(y, u, block, Val(true))
    bytes = replay(y, u, block, Val(false))
    run.forecasts == bytes.forecasts || error("allocation pass changed predictions")
    run.rows == n-5 || error("incomplete replay")
    run.initial == run.final == bytes.initial == bytes.final ||
        error("retained estimator size changed")
    # Probe the first, midpoint and last snapshots; compare all final coefficients.
    m = length(run.forecasts)
    indices = unique([1,cld(m,2),m])
    errors = map(indices) do j
        t = 144 + 32*(j-1)
        b = reference(y, u, (t÷block)*block)
        abs(run.forecasts[j] - dot(b, [1.,u[t],u[t-1],u[t-2]^2]))
    end
    drift = norm(run.coefficients - reference(y,u,n), Inf)
    maximum(errors) <= 1e-9 && drift <= 1e-9 || error("online/batch disagreement")
    (;n, block, rows=run.rows, retained_bytes=run.final,
      delivery_ns=latency(run.delivery,budget_ns), snapshot_ns=latency(run.extraction,budget_ns),
      delivery_bytes_per_sample=sum(bytes.delivery)/(n-128),
      bytes_per_snapshot=sum(bytes.extraction)/m, forecast_errors=errors,
      coefficient_error=drift, coefficients=run.coefficients)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 2 || error("expected [sample_count [budget_ns]]")
    n = isempty(ARGS) ? 262144 : parse(Int,ARGS[1])
    budget_ns = length(ARGS) == 2 ? parse(Int,ARGS[2]) : 1_000_000
    OnlineBenchmark.BLAS.set_num_threads(1)
    println((;julia=VERSION, cpu=Sys.CPU_NAME, os=Sys.KERNEL,
             threads=Threads.nthreads(), blas=OnlineBenchmark.BLAS.get_config()))
    for block in (1,32)
        println(OnlineBenchmark.bench(n, block; budget_ns))
    end
end
