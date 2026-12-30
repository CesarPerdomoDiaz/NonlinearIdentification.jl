# M. Schelbergen et al., TU Delft and Kitepower B.V. (2019), CC BY 4.0.
# https://doi.org/10.4121/19376174. See ATTRIBUTION.md. Development cycles only.
module DirectKite
using NonlinearIdentification
using LinearAlgebra: BLAS
include("run.jl")

steercurve(s,v) = v*s*abs(s)

function study(; output=nothing)
    records = KiteStudy.trial.(KiteStudy.development())
    train, check = records[1:40], records[41:55]
    # All candidates can access measurements through origin o. The warm-up
    # skips the undefined initial heading rate. A separate model targets o+10.
    v, s = U(1,2), U(1)
    terms = Term[constant(), v]
    for x in U.(1:10)
        append!(terms, [x, v*x, basis(:steercurve, steercurve, x, v)])
    end
    append!(terms, Y.(1:10))
    law = NARX([v,v*s,Y(1)]; warmup=20)
    full = NARX(terms; warmup=20)
    report = design_report(full,train; horizon=10)
    println("Training rank ", report.rank, "/", report.nterms,
            ", scaled condition number ", report.condition)
    candidates = (; law, sparse=(full,FROLS(max_terms=8)), dense=full)
    result = compare_direct(candidates, train; horizon=10, groups=repeat(1:5; inner=8),
                            margin=0.005, limit=10.0)
    for row in result.summary
        println(row.name, "  mean validation RMSE = ", row.loss, " rad/s",
                row.selected ? " (selected)" : "")
    end
    isnothing(result.model) && error("No candidate passed validation")
    # Freeze all three fits before looking at development errors. Only the
    # development groups above decide which one was selected.
    models = (; law=fitdirect(law,train; horizon=10),
               sparse=fitdirect(full,train,FROLS(max_terms=8); horizon=10),
               dense=fitdirect(full,train; horizon=10))
    rows = scorecard(models,check; limit=10.0)
    for name in keys(models)
        r = filter(x -> x.model == string(name),rows)
        println(name, "  mean cycle RMSE = ", sum(x.rmse for x in r)/length(r),
                " rad/s over ", sum(x.n for x in r), " targets")
    end
    @assert all(r -> all(iszero,r.input_leads) && r.first_target == 30, rows)
    for d in check
        @assert isequal(predict(result.model,d; limit=10.0).values,
                       predict(models[result.chosen],d; limit=10.0).values)
    end
    if !isnothing(output)
        ispath(output) && error("Supply a new output directory")
        mkpath(output)
        save_model(joinpath(output,"selected.toml"),result.model)
        open(joinpath(output,"predictions.csv"),"w") do io
            println(io,"cycle,origin,target,law,sparse,dense")
            for (i,d) in enumerate(check)
                ps = map(m -> predict(m,d; limit=10.0),values(models))
                for k in 30:length(d)
                    println(io,join((40+i,k-10,k,(p.values[1,k] for p in ps)...),","))
                end
            end
        end
    end
    (; result, models, rows, report)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    DirectKite.BLAS.set_num_threads(1)
    DirectKite.study(; output=isempty(ARGS) ? nothing : only(ARGS))
end
