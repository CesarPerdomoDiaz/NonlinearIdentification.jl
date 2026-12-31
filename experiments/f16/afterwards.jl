# Looked at after the score, to judge whether the published errors belong to the same test.
# Nothing here changed the choice or the score.
#
#     julia --project=. afterwards.jl FOLDER_OF_THE_ARCHIVE
include("equations.jl")
using Statistics

function sensor(folder, name, s)
    d = matfile(read(`$(p7zip_jll.p7zip()) x -so $(joinpath(folder, ARCHIVE)) $FOLDER/$name.mat`))
    return Experiment(d["Acceleration"][s, :], vec(d["Force"]), 1 / only(d["Fs"]); id = name, ynames = "acceleration", unames = "force", uunits = "N")
end

function main(folder)
    published = [0.289, 0.494, 0.634, 0.177, 0.297, 0.404]
    println("published ARX: ", published)
    for s in 1:3
        train, test = [sensor(folder, n, s) for n in TRAIN], [sensor(folder, n, s) for n in TEST]
        println("sensor $s, no vibration: ", round.([rmse(d.y[1, 51:end]) for d in test]; digits = 3))
        errors(records) = [free_run_error(fit(NARX(ylags = 1:1, ulags = 0:12, contemporaneous = [1]), records), d) for d in test]
        e = errors(train)
        println("sensor $s, ARX: ", round.(e; digits = 3), ", relative to the published one ", round.(e ./ published .- 1; digits = 3))
        s == 1 || continue
        for (label, keep) in ("multisines only" => 1:4, "sweeps only" => 5:8)
            e = errors(train[keep])
            println("sensor 1, ARX fitted to ", label, ": ", round.(e; digits = 3), ", relative ", round.(e ./ published .- 1; digits = 3))
        end
        for d in test[1:3]      # the sweeps differ in length and start, so a correlation says nothing about them
            println(d.id, ", correlation of its force with those of the training multisines: ", [round(cor(d.u[1, :], t.u[1, :]); digits = 3) for t in train[1:4]])
        end
    end
    return
end
main(only(ARGS))
