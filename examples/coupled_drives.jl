# T. Wigren and M. Schoukens, Coupled Electric Drives Data Set and
# Reference Models (Uppsala, 2017). See docs/COUPLED_DRIVES.md.
module DriveValidation
using NonlinearIdentification, SHA, LinearAlgebra

# This is deliberately a reader for one pinned fixture, not a MAT parser.
function raw(path)
    bytes = read(path)
    length(bytes)==16096 && bytes2hex(sha256(bytes)) ==
        "102c8d8012d6e850d50c13227b8c2280fe69f8bc4a845177f8bc3d761d152c89" ||
        error("expected the pinned DATAUNIF.MAT")
    signals = Dict{String,Vector{Float64}}()
    for i in 0:3
        p = 4024i
        header = ltoh.(reinterpret(UInt32,bytes[p+1:p+20]))
        header == [0,500,1,0,4] || error("unexpected MAT v4 layout")
        name = String(bytes[p+21:p+23])
        words = ltoh.(reinterpret(UInt64,bytes[p+25:p+4024]))
        signals[name] = collect(reinterpret(Float64,words))
    end
    signals
end

function records(data,rows,tag)
    # The acquisitions have separate clocks. Never form a lag across runs.
    y = [data["z11"][rows];data["z12"][rows]]
    u = [data["u11"][rows];data["u12"][rows]]
    labels = repeat(["low","high"];inner=length(rows))
    a = split_gaps(y,u,0.02;runs=labels,timestamps=repeat((rows .- 1).*0.02,2),
                   ynames="speed",unames="input",uunits="V",id=tag)
    @assert a.groups == ["low","high"] && isempty(a.dropped)
    @assert length(a.breaks)==1 && only(a.breaks).reason === :run_change
    a
end

function study(path,out)
    ispath(out) && error("provide a new results directory")
    data = raw(path)
    train = records(data,1:400,"train")
    poly(k) = NARX(;ylags=1:3,ulags=1:5,basis=PolynomialBasis(k),warmup=6)
    linear,quadratic = poly(1),poly(2)
    for model in (linear,quadratic)
        r = design_report(model,train.records;horizon=5,preprocess=:standardize,leverage=true)
        @assert isapprox(sum(row.leverage for row in r.rows),r.rank;atol=1e-10)
        @assert r.nrows == 780 && r.warmup == 10
        println("Design ",(;r.nrows,r.nterms,r.rank,r.condition))
    end
    # Follow-up on the observed rank defect, using only development data.
    # Each condition contributes only three rows with adjacent input changes.
    for d in train.records
        info = design_report(quadratic,d;horizon=5,preprocess=:standardize,leverage=true)
        rare = [row.target-5 for row in info.rows if row.leverage > 1-1e-9]
        println("Unit leverage origins ",d.id," ",rare)
        @assert rare == [351,352,353]
    end
    choices = (;linear,sparse=(quadratic,FROLS(max_terms=6,forced=[1])),quadratic)
    r = compare_direct(choices,train.records;horizon=5,groups=train.groups,
                       preprocess=:standardize,margin=0.,warmup=6)
    foreach(println,r.summary)
    isnothing(r.model) && error("no successful model")
    @assert r.warmup==6
    reference = fitted(NARX([Y(5)];warmup=10),first(train.records),[1.])
    baseline = DirectModel(reference,5)
    mkdir(out)
    open(joinpath(out,"selection.csv"),"w") do io
        println(io,"name,cv_rmse,failed_folds,selected")
        for row in r.summary
            println(io,join((row.name,row.loss,row.failed_folds,Int(row.selected)),','))
        end
    end
    save_model(joinpath(out,"fit.toml"),r.model)
    model = load_model(joinpath(out,"fit.toml"))
    test = records(data,401:500,"assessment")
    scores = scorecard((;baseline,model),test.records)
    @assert length(scores)==4
    open(joinpath(out,"scores.csv"),"w") do io
        println(io,"model,run,rmse,mae,bias,status")
        for s in scores
            i = findfirst(d -> d.id==s.trial,test.records)
            name = test.groups[i]
            @assert s.first_target == 11 && s.last_target == 100 && all(iszero,s.input_leads)
            line = join((s.model,name,s.rmse,s.mae,s.bias,s.status),',')
            println(io,line)
            println(line)
        end
    end
    all(s -> s.status===:ok && s.n==90,scores) || error("failed model retained in scores.csv")
    open(joinpath(out,"forecasts.csv"),"w") do io
        println(io,"run,target,origin,prediction")
        for (name,d) in zip(test.groups,test.records)
            p = predict(model,d)
            @assert isequal(p.values,predict(r.model,d).values)
            for k in 11:100
                println(io,join((name,400+k,395+k,p.values[1,k]),','))
            end
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    DriveValidation.BLAS.set_num_threads(1)
    length(ARGS)==2 || error("expected DATAUNIF.MAT and a new output directory")
    DriveValidation.study(ARGS...)
end
