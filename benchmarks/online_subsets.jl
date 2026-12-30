# Run without coverage using julia --project=. benchmarks/online_subsets.jl
module OnlineSubsetBenchmark
using NonlinearIdentification, LinearAlgebra
include(joinpath(@__DIR__,"..","examples","shared_feedback_qr.jl"))

const modes = (:separate, :shared, :prepared)
bank(mode) = DelayedFeedback.bank(mode !== :separate;prepared=mode === :prepared)
replay(mode) = DelayedFeedback.trajectory(Ref(UInt64(20261223)),1,nothing;
                                         shared=mode !== :separate,prepared=mode === :prepared)
prepare(b) = [OnlineSubset(only(b.states),s) for s in b.specs]

function measure(mode,y,u)
    b = bank(mode)
    SharedFeedbackQR.ingest!(b,y,u)
    setup = mode === :prepared ? (@timed prepare(b)) : nothing
    snapshots = @timed DelayedFeedback.snapshots_for(b)
    trial = @timed replay(mode)
    (;digest=trial.value.digest,
      prepare_us=isnothing(setup) ? 0. : 1e6*setup.time,
      prepare_alloc=isnothing(setup) ? 0 : setup.bytes,
      snapshot_us=1e6*snapshots.time,snapshot_alloc=snapshots.bytes,
      replay_ms=1e3*trial.time,replay_alloc=trial.bytes)
end

function run_comparison()
    y,u = SharedFeedbackQR.first_run()
    b = bank(:prepared)
    indices = sum(p -> sum(sizeof,p.columns) + sizeof(p.contemporaneous),b.plans)
    retained = Base.summarysize((b.states,b.plans)) - Base.summarysize(b.states)
    println("OnlineSubset mapping index_bytes=$indices incremental_bytes=$retained")
    reference = first([measure(mode,y,u) for mode in modes]).digest
    data = Dict(mode => NamedTuple[] for mode in modes)
    for i in 1:9, j in 1:3
        mode = modes[mod1(i+j-1,3)]
        row = measure(mode,y,u)
        @assert row.digest == reference
        push!(data[mode],row)
    end
    for mode in modes
        rows = data[mode]
        fields = Base.tail(keys(first(rows)))
        medians = NamedTuple{fields}(map(k -> sort([r[k] for r in rows])[5],fields))
        println("OnlineSubset $mode $medians")
    end
end

function benchmark()
    old = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        run_comparison()
    finally
        BLAS.set_num_threads(old)
    end
end
end

OnlineSubsetBenchmark.benchmark()
