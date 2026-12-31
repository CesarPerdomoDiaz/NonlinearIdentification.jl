# Score the frozen equation once on the six test recordings:
#
#     julia --project=. score.jl FOLDER_OF_THE_ARCHIVE
#
# It needs `choice.toml` and the models that `select.jl` saved, and stops if `scores.csv` exists.
include("equations.jl")
using TOML, Printf

const PUBLISHED = (     # Table 8 of doi.org/10.1017/dce.2026.10067, in the order of the official loader
    linear_state_space = [0.225, 0.279, 0.346, 0.128, 0.134, 0.258],
    linear_arx = [0.289, 0.494, 0.634, 0.177, 0.297, 0.404],
    polynomial_narx = [0.289, 0.498, 0.643, 0.178, 0.298, 0.408],
)

function main(folder)
    isfile(joinpath(@__DIR__, "scores.csv")) && error("the test recordings were scored already")
    choice = TOML.parsefile(joinpath(@__DIR__, "choice.toml"))
    for (file, digest) in choice["sha256"]
        bytes2hex(open(sha256, joinpath(@__DIR__, file))) == digest || error("$file is not the frozen one")
    end
    models = [name => load_model(joinpath(@__DIR__, "models", name * ".toml")) for name in choice["models"]]
    mkpath(joinpath(@__DIR__, "predictions"))
    rows = ["test,model,source,rmse,failed"]
    for (i, name) in enumerate(TEST)
        d = recording(folder, name)
        y = d.y[1, :]
        scored = (START + 1):length(y)
        add(model, source, e, failed = false) = push!(rows, join((d.id, model, source, e, failed), ","))
        add("zero", "simple", rmse(y[scored]))
        add("last_value", "simple", rmse(y[scored] .- y[START]))
        for (model, m) in models
            ŷ = free_run(m, d)
            bad = !all(isfinite, ŷ[scored])
            add(model, "this study", bad ? Inf : rmse(ŷ[scored] - y[scored]), bad)
            write(joinpath(@__DIR__, "predictions", "$(d.id)__$model.f64"), htol.(Float64.(ŷ)))
        end
        for (model, e) in pairs(PUBLISHED)
            add(model, "published", e[i])
        end
    end
    write(joinpath(@__DIR__, "scores.csv"), join(rows, "\n") * "\n")
    foreach(println, rows)
    return
end
main(only(ARGS))
