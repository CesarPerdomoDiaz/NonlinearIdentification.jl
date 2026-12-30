# Numerical worker. The driver supplies de-identified numeric columns with
# all excluded voltages removed. No archive access or stage selection here.
using LinearAlgebra
include("forecast.jl")
include("score.jl")
using .OxfordScoring
BLAS.set_num_threads(1)

function read_run(dir, out, cell, run)
    train = cell <= 2
    id = "ID$(cell)_$run"
    columns = [parse.(Float64, split(line, '\t')) for line in eachline(joinpath(dir,id*".tsv"))]
    length(columns) == 4 || error("column count")
    r = CellForecast.grid_record(id, columns...; training=train)
    open(joinpath(out,id*".index"),"w") do io
        println(io,join(r.source,'\t'))
    end
    r
end

function trace(out, fit, r)
    result = CellForecast.trajectories(fit,r; report=true)
    open(joinpath(out,r.d.id*".paths"),"w") do io
        for ((h,key),pred) in sort!(collect(result.paths); by=first)
            first_bad = h == 0 ? something(result.replay_first[key],0) : 0
            cause = h == 0 ? result.replay_cause[key] : :rolling
            println(io,join((h,key,first_bad,cause,pred...),'\t'))
        end
    end
    result
end

function frozen(fit)
    io = IOBuffer()
    println(io,join(fit.profile,'\t'))
    for ((h,method),m) in sort!(collect(fit.models);by=first)
        eq = only(m.model.equations)
        println(io,join((h,method,eq.rank,eq.coefficients...),'\t'))
    end
    String(take!(io))
end

function worker(train, out, assess)
    records = [read_run(train,out,c,j) for c in 1:2 for j in 1:5]
    fit = CellForecast.estimate(records)
    if isempty(assess)
        # Drive-only verification. Membership is changed only for prediction
        # on the opposite training cell, never for fitting the final model.
        for group in (1:5,6:10)
            other = CellForecast.estimate(records[setdiff(1:10,group)])
            for r in records[group]
                trace(out,other,merge(r,(training=false,)))
            end
        end
        write(joinpath(out,"fit.tsv"),frozen(fit))
        return
    end
    frozen(fit) == read(joinpath(train,"fit.tsv"),String) || error("frozen fit changed")
    entries = map(1:15) do i
        cell, run = 3+div(i-1,5), mod1(i,5)
        r = read_run(assess,out,cell,run)
        (;cell,run,r,report=trace(out,fit,r))
    end
    panel = score_panel(entries)
    open(io -> write_panel(io,panel),joinpath(out,"scores.tsv"),"w")
    write(joinpath(out,"pass.txt"),string(panel.decision.pass))
end

length(ARGS) in (2,3) || error("expected training directory, output and optional evaluation directory")
worker(ARGS[1],ARGS[2],get(ARGS,3,""))
