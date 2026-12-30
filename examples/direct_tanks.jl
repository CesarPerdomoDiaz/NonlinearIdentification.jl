# Forecast without a future pump command. Read only the estimation record.
# See benchmarks/sources.toml for provenance and the source checksum.
module DirectTanks
include(joinpath(@__DIR__, "..", "benchmarks", "loaders.jl"))

function study(root)
    d = only(loadsplit(root,"tanks","train")).d
    linear = NARX([constant(), Y(1), U(1)])
    rich = NARX(; ylags=1:2, ulags=1:2, basis=PolynomialBasis(2))
    options = (; linear, sparse=(rich,FROLS(max_terms=6)), quadratic=rich)
    # Forecast 80 seconds ahead. Each validation segment starts afresh.
    r = compare_direct(options,d; horizon=20, split=:chronological,
                       cutoffs=[400,600,800], limit=12.0, margin=0.02)
    for row in r.summary
        println(row.name, "  mean RMSE = ", row.loss, " V",
                "  failed folds = ", row.failed_folds)
        for f in r.history[row.name].folds
            for s in f.scores
                println("  ", s.id, "  ", s.status, "  ", s.loss,
                        "  first invalid = ", s.first_invalid)
            end
        end
    end
    if isnothing(r.chosen)
        println("No acceptable candidate. Keep the validation failures.")
    elseif !isnothing(r.refit_failure)
        throw(r.refit_failure)
    else
        println("Selected ", r.chosen, "  ", equation(r.model))
    end
    r
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    DirectTanks.study(only(ARGS))
end
