# Score the two frozen equations once on recordings with another kind of force:
#
#     julia --project=.. score.jl FOLDER_OF_THE_ARCHIVE
#
# It stops if `scores.csv` exists. PROTOCOL.md says what is calculated and why.
include("../equations.jl")
using TOML

const OTHER = ["SpecialOddMSine_Level$(l)_Validation" for l in 1:3]
const MODELS = ("chosen", "best_linear")
const PERIOD = 16384                # readings per period, and each recording has three periods
const ARCHIVE_SHA = "2278429b1f15f15448e6f101d395a5587d58ac23d32052fd42f8b33a894c0afa"

"""All real arrays of a MATLAB 5 file, of any number of dimensions. `matfile` of the first study reads matrices only."""
function arrays(bytes)
    bytes[127:128] == b"IM" || error("expected a little-endian MATLAB 5 file")
    io, out = IOBuffer(bytes), Dict{String, Array{Float64}}()
    seek(io, 128)
    while !eof(io)
        tag, body = element(io)
        tag == 15 && ((tag, body) = element(IOBuffer(inflate(body))))
        tag == 14 || continue
        part = IOBuffer(body)
        class = element(part)[2][1]
        shape = Int.(reinterpret(Int32, element(part)[2]))
        name = String(element(part)[2])
        6 <= class <= 15 || continue
        kind, values = element(part)
        out[name] = reshape(Float64.(reinterpret(NUMBERS[kind], values)), shape...)
    end
    return out
end

"""The three accelerations as rows and the force, for one realization. Any other layout is an error."""
function signals(d)
    y, u = d["Acceleration"], d["Force"]
    n = 3PERIOD
    size(y) in ((3, n), (3, 1, n)) || error("unexpected layout of the acceleration: $(size(y))")
    size(u) in ((1, n), (n, 1), (n,)) || error("unexpected layout of the force: $(size(u))")
    only(d["Fs"]) == 400 || error("unexpected sampling frequency: $(d["Fs"])")
    y, u = reshape(y, 3, n), vec(u)
    all(isfinite, y) && all(isfinite, u) || error("the recording has gaps")
    return y, u
end

function other_recording(folder, name)
    raw = read(`$(p7zip_jll.p7zip()) x -so $(joinpath(folder, ARCHIVE)) $FOLDER/F16Data_$name.mat`)
    y, u = signals(arrays(raw))
    return Experiment(y[1, :], u, 1 / 400; id = name, ynames = "acceleration", unames = "force", uunits = "N")
end

function frozen_models()
    study = joinpath(@__DIR__, "..")
    digests = TOML.parsefile(joinpath(study, "choice.toml"))["sha256"]
    return map(MODELS) do name
        file = joinpath(study, "models", "$name.toml")
        bytes2hex(open(sha256, file)) == digests["models/$name.toml"] || error("$file is not the frozen one")
        name => load_model(file)
    end
end

"""Repeat two errors of the first study on a recording that is used up. This shows that the equations are read and run as they were then."""
function check_first_study(folder, models)
    d = recording(folder, "F16Data_FullMSine_Level2_Validation")
    rows = split.(readlines(joinpath(@__DIR__, "..", "scores.csv")), ",")
    for (name, m) in models
        before = parse(Float64, only(r for r in rows if r[1] == d.id && r[2] == name)[4])
        now = free_run_error(m, d)
        isapprox(now, before; rtol = 1.0e-9) || error("$name gives $now on $(d.id) and gave $before in the first study")
    end
    return
end

function main(folder)
    scores = joinpath(@__DIR__, "scores.csv")
    isfile(scores) && error("these recordings were scored already")
    models = frozen_models()
    check_first_study(folder, models)
    mkpath(joinpath(@__DIR__, "predictions"))
    rows = ["test,window,model,rmse,relative_to_zero,failed"]
    for name in OTHER
        d = other_recording(folder, name)
        y = d.y[1, :]
        forecasts = Any["zero" => zero(y), "last_value" => fill(y[START], length(y))]
        for (model, m) in models
            ŷ = free_run(m, d)
            push!(forecasts, model => ŷ)
            write(joinpath(@__DIR__, "predictions", "$(name)__$model.f64"), htol.(Float64.(ŷ)))
        end
        for (window, part) in ("all" => (START + 1):length(y), "steady" => (PERIOD + 1):length(y))
            still = rmse(y[part])
            for (model, ŷ) in forecasts
                failed = !all(isfinite, ŷ[(START + 1):end])
                e = failed ? Inf : rmse(ŷ[part] - y[part])
                push!(rows, join((name, window, model, e, e / still, failed), ","))
            end
        end
    end
    write(scores, join(rows, "\n") * "\n")
    foreach(println, rows)
    return
end

abspath(PROGRAM_FILE) == @__FILE__() && bytes2hex(open(sha256, joinpath(only(ARGS), ARCHIVE))) != ARCHIVE_SHA && error("another archive than in the protocol")
abspath(PROGRAM_FILE) == @__FILE__() && main(only(ARGS))
