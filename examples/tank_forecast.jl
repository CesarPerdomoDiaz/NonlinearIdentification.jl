# The workflow .github/workflows/tanks.yml fetches the pinned public data. See docs/RESULTS.md.
module TankForecast
using NonlinearIdentification, SHA, LinearAlgebra

function records(path; validation=false)
    raw = read(path)
    blob = sha1(vcat(codeunits("blob $(length(raw))\0"),raw))
    bytes2hex(blob)=="f89393f50cac473c850972923e57d2956178f928" ||
        error("unexpected tank data")
    lines = readlines(IOBuffer(raw))
    cols = validation ? (4,2) : (3,1)
    rows = [split(line,',') for line in lines[2:end] if !isempty(strip(line))]
    values(i) = [parse(Float64,strip(row[i],['"',' '])) for row in rows]
    ts = parse(Float64,strip(first(rows)[5],['"',' ']))
    length(rows)==1024 && ts==4 || error("unexpected sampling")
    Experiment(values(cols[1]),values(cols[2]),ts;id=validation ? "assessment" : "estimation")
end

function model(d,k)
    spec = NARX(;ylags=1:4,ulags=1:4,basis=PolynomialBasis(k))
    m = fitdirect(spec,d;horizon=5,preprocess=:standardize)
    eq = only(m.model.equations)
    eq.rank==length(eq.coefficients) || error("rank loss")
    m
end

function evaluate(m,d)
    f = predict(m,d).values[1,9:end]
    base = d.y[1,4:end-5]
    truth = d.y[1,9:end]
    metric(e) = (rmse=norm(e)/sqrt(length(e)),mae=sum(abs,e)/length(e),bias=sum(e)/length(e))
    all(isfinite,f) || error("nonfinite forecast")
    (;f,selected=metric(f-truth),persistence=metric(base-truth))
end

function replay(path,out)
    ispath(out) && error("choose a new output file")
    d = records(path)
    cuts = [fld(i*length(d),5) for i in 2:5]
    scores = fill(Inf,2,3)
    for k in 1:2, i in 1:3
        t = cuts[i]+1:cuts[i+1]
        valid = Experiment(d.y[:,t],d.u[:,t],d.Ts;id="fold-$i")
        train = Experiment(d.y[:,1:cuts[i]],d.u[:,1:cuts[i]],d.Ts;id="train-$i")
        fit = model(train,k)
        scores[k,i] = evaluate(fit,valid).selected.rmse
    end
    println("Fold errors ",scores)
    sum(scores[1,:]) <= 1.01*sum(scores[2,:]) || error("selection changed")
    fit = model(d,1)
    result = evaluate(fit,records(path;validation=true))
    println("Selected ",result.selected," persistence ",result.persistence)
    open(out,"w") do io
        foreach(v -> println(io,v),result.f)
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    TankForecast.replay(ARGS...)
end
