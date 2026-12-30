# Box, Jenkins, Reinsel and Ljung, Time Series Analysis (2015), Series J.
# Source and conversion in series_j.py. No measurements are distributed here.
module FurnaceStudy
using NonlinearIdentification, SHA, LinearAlgebra

function study(path; predictions=nothing)
    bytes2hex(open(sha256,path)) ==
        "fd27f99eea0d7acfef4535143e9cb59b7be9acca46b3c66baa29c112c071969a" ||
        error("Use the pinned CSV produced by examples/series_j.py")
    rows = readlines(path)[2:end]
    function trial(I,id)
        xy = reduce(hcat,[parse.(Float64,split(rows[i],',')) for i in I])
        Experiment(xy[2,:],xy[1,:],9.;id,ynames=["CO2"],unames=["gas"],
                   yunits=["%"],uunits=["Series J X"])
    end
    train = trial(1:210,"estimation")
    linear = NARX([constant();Y.(1:2);U.(1:4)])
    quadratic = NARX(;ylags=1:2,ulags=1:4,basis=PolynomialBasis(2))
    choices = (ar=NARX([constant(),Y(1),Y(2)]), linear=linear,
               sparse=(quadratic,FROLS(max_terms=6)), quadratic=quadratic)
    result = compare_direct(choices,train;horizon=3,preprocess=:standardize,
                            split=:chronological,cutoffs=[100,155],warmup=6,
                            margin=0.02,limit=100.)
    foreach(println,result.summary)
    isnothing(result.model) && error("no successful fit")
    test = trial(211:296,"assessment")
    m = result.model
    naive = fitted(NARX([Y(3)];warmup=8),train,[1.])
    # Persistence is y[k-3] at precisely the same origin as the direct fit.
    baseline = DirectModel(naive,3)
    scores = scorecard((;baseline,selected=m),test;limit=100.)
    @assert all(s -> s.n == 78 && s.first_target == 9 && s.status === :ok, scores)
    for s in scores
        println(s.model," RMSE ",s.rmse,"  MAE ",s.mae,"  bias ",s.bias)
    end
    if !isnothing(predictions)
        ispath(predictions) && error("supply a new prediction path")
        p = predict(m,test;limit=100.)
        open(predictions,"w") do io
            println(io,"target,forecast")
            for k in 9:86
                println(io,210+k,",",p.values[1,k])
            end
        end
    end
    (;result,scores)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FurnaceStudy.BLAS.set_num_threads(1)
    FurnaceStudy.study(ARGS[1];predictions=length(ARGS)==2 ? ARGS[2] : nothing)
end
