# Rolling 20 ms predictions, separate from open-loop simulation.
# Feed only the two-column text exports of verify_emps.py.
module EMPSForecast
using NonlinearIdentification, LinearAlgebra

function readrecord(path)
    rows = [parse.(Float64,split(line)) for line in eachline(path)]
    all(r -> length(r)==2 && all(isfinite,r),rows) || error("invalid EMPS data")
    reduce(hcat,rows)
end

function segment(raw,idx,k)
    q,v = raw[1,idx],raw[2,idx]
    if k==2
        # The first five unavailable direction values are local to each fold.
        s = vcat(zeros(5),sign.(q[6:end]-q[1:end-5]))
        return Experiment(q,permutedims(hcat(v,s)),.001;unames=["voltage","direction"])
    end
    Experiment(q,v,.001;unames="voltage")
end

function model(d,k)
    lags = [1,6,11]
    spec = k==2 ? NARX([constant(),Y(1),U(1),Y(6),U(6),Y(11),U(11),U(1,2)]) :
        NARX(;ylags=lags,ulags=lags,basis=PolynomialBasis(k==3 ? 2 : 1))
    m = fitdirect(spec,d;horizon=20,preprocess=:standardize)
    eq = only(m.model.equations)
    eq.rank==length(eq.coefficients) || error("rank loss")
    m
end

function forecasts(m,d)
    f = predict(m,d).values[1,31:end]
    all(isfinite,f) || error("nonfinite predictions")
    f
end

function replay(dir,out)
    ispath(out) && error("choose a new output file")
    raw = readrecord(joinpath(dir,"train.txt"))
    cuts = [fld(i*size(raw,2),5) for i in 2:5]
    scores = zeros(3,3)
    for k in 1:3, i in 1:3
        train = segment(raw,1:cuts[i],k)
        valid = segment(raw,cuts[i]+1:cuts[i+1],k)
        f = forecasts(model(train,k),valid)
        scores[k,i] = norm(f-valid.y[1,31:end])/sqrt(length(f))
    end
    println("EMPS fold errors ",scores)
    loss = vec(sum(scores;dims=2))/3
    choice = findfirst(x -> x<=1.01*minimum(loss),loss)
    choice == 1 || error("frozen selection changed")
    m = model(segment(raw,axes(raw,2),choice),choice)
    pulse = readrecord(joinpath(dir,"pulse.txt"))
    test = segment(pulse,axes(pulse,2),choice)
    f = forecasts(m,test)
    for i in (1,100,1000,length(f))
        changed = copy(pulse)
        changed[:,i+11:end] .= 100.
        masked = forecasts(m,segment(changed,axes(changed,2),choice))
        @assert f[1:i] == masked[1:i]
    end
    q = vec(test.y)
    y = q[31:end]
    base = q[11:end-20]
    velocity = base+2*(base-q[1:end-30])
    println("EMPS RMSE ",[norm(pred-y)/sqrt(length(y)) for pred in (base,velocity,f)])
    open(out,"w") do io
        foreach(v -> println(io,v),f)
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    EMPSForecast.replay(ARGS...)
end
