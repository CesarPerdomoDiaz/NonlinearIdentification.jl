# M. Floren et al., CubeSpec fine steering mirror, KU Leuven (CC BY 4.0).
# Attribution, data sources and transformations are in benchmarks/SOURCES.md.
module MirrorTransfer
include(joinpath(@__DIR__,"..","benchmarks","loaders.jl"))
using LinearAlgebra

function study(root,predictions=nothing)
    if !isnothing(predictions)
        ispath(predictions) && error("supply a new prediction directory")
        mkdir(predictions)
    end
    train = [r.d for r in loadsplit(root,"mirror","train","100mV")]
    spec = NARX(;ylags=1:3,ulags=1:2,basis=PolynomialBasis(1))
    state = OnlineQR(spec,first(train);horizon=4)
    for d in train
        push!(state,d)
    end
    online = fit(state)
    scaled = fitdirect(spec,train;horizon=4,preprocess=:standardize,blockrows=512)
    batch = fitdirect(spec,train;horizon=4,blockrows=512)
    persistence = DirectModel(fitted(NARX([[Y(4,j)] for j in 1:3];warmup=6),
                                        first(train),[ones(1) for j in 1:3]),4)
    println("Training rows ",state.nrows," retained bytes ",Base.summarysize(state))
    for amplitude in ("100mV","200mV","300mV")
        trials = [r.d for r in loadsplit(root,"mirror","test",amplitude)]
        table = scorecard((;persistence,batch,scaled,online),trials)
        @assert all(r -> r.status === :ok && r.n == 8186 && r.first_target == 7 &&
                         all(iszero,r.input_leads),table)
        for name in ("persistence","batch","scaled","online")
            rows = filter(r -> r.model==name,table)
            println(amplitude," ",name," mean channel/trial RMSE (micrometres) ",
                    sum(r.rmse for r in rows)/length(rows))
        end
        diff = 0.
        for d in trials
            reference = predict(batch,d).values[:,7:end]
            p = predict(online,d).values[:,7:end]
            diff = max(diff,maximum(abs,p .- reference))
            @assert maximum(abs,predict(scaled,d).values[:,7:end] .- reference) < 1e-7
            if !isnothing(predictions)
                path = joinpath(predictions,"$(amplitude)_$(d.id).f64")
                write(path,htol.(reinterpret(UInt64,vec(p))))
            end
        end
        println("Online vs blocked maximum absolute difference ",diff)
        @assert diff < 1e-7
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    MirrorTransfer.BLAS.set_num_threads(1)
    1 <= length(ARGS) <= 2 || error("expected data directory and optional prediction directory")
    MirrorTransfer.study(ARGS...)
end
