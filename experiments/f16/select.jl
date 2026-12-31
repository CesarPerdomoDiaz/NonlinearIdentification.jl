# Compare the candidates of PROTOCOL.md on held-out force levels. Reads training recordings only.
#
#     julia --project=. select.jl FOLDER_OF_THE_ARCHIVE rows      # these three can run side by side
#     julia --project=. select.jl FOLDER_OF_THE_ARCHIVE records
#     julia --project=. select.jl FOLDER_OF_THE_ARCHIVE noise
#     julia --project=. select.jl FOLDER_OF_THE_ARCHIVE choose    # afterwards, writes choice.toml
include("equations.jl")
using LinearAlgebra, Printf, TOML

const HELD_OUT = (3, 5)      # the test levels 2, 4 and 6 lie between training levels, and so do these
level(d) = parse(Int, match(r"Level(\d)", d.id)[1])

candidates(weighting) = [
    [(; lags, cubic, weighting, thin = "every") for lags in (15, 20, 30) for cubic in (0, 10, 20, 30)];
    [(; lags = 20, cubic, weighting, thin = "means") for cubic in (0, 20)]
]
thinned(d, thin) = piece(thin == "means" ? downsample(d, STEP) : every(d))

function fitted(c, records)
    linear = 2c.lags + 1
    method = c.cubic == 0 ? LeastSquares() : FROLS(max_terms = linear + c.cubic, forced = 1:linear)
    return fit(library(c.lags; cubic = c.cubic > 0), records, method; c.weighting)
end
refined(c, model, records) = refine(model, records; c.weighting, maxiter = 15, limit = LIMIT)

function compare(folder, weighting)
    raw = [recording(folder, name) for name in TRAIN]
    file = joinpath(@__DIR__, "candidates_$weighting.csv")
    open(file, "w") do io
        println(io, "lags,cubic,weighting,thin,finish,multisine3,sweep3,multisine5,sweep5,loss,seconds")
        for c in candidates(weighting)
            errors = (fit = Float64[], refine = Float64[])
            seconds = @elapsed for l in HELD_OUT
                records = [thinned(d, c.thin) for d in raw if level(d) != l]
                first = fitted(c, records)
                second = refined(c, first, records).model
                for d in raw
                    level(d) == l || continue
                    push!(errors.fit, free_run_error(fullrate(first, d), d))
                    push!(errors.refine, free_run_error(fullrate(second, d), d))
                end
            end
            for (finish, e) in pairs(errors)
                println(io, join([c.lags, c.cubic, c.weighting, c.thin, finish, round.(e; digits = 5)..., round(sum(e) / 4; digits = 5), round(Int, seconds)], ","))
            end
            flush(io)
        end
    end
    return
end

# Searches with noise terms are slow, so they get two steady periods of the multisines only.
function noise(folder)
    records = [thinned(recording(folder, name), "means") for name in TRAIN[1:4]]
    linear = ["linear, $n lags, $e errors" => (library(n; cubic = false, errors = e), ELS()) for n in (4, 8) for e in (1, 2)]
    cubic = ["cubic, $k terms, $e errors" => (library(8; errors = e), ELS(selector = FROLS(max_terms = k))) for k in (10, 20) for e in (1, 2)]
    plain = ["no errors, $n lags" => (library(n; cubic = false), LeastSquares()) for n in (4, 8, 15, 20)]
    search = tune([plain; linear; cubic], records; limit = LIMIT)
    open(joinpath(@__DIR__, "candidates_noise.csv"), "w") do io
        println(io, "candidate;loss;folds;reasons")
        for (name, h) in zip(search.names, search.history)
            println(io, join([name, h.loss, join((round(f.loss; digits = 4) for f in h.folds), " "), join(unique(string(f.reason) for f in h.folds), " ")], ";"))
        end
    end
    return
end

function choose(folder)
    isfile(joinpath(@__DIR__, "choice.toml")) && error("the choice was made already")
    table = NamedTuple[]
    for weighting in (:rows, :records), line in Iterators.drop(eachline(joinpath(@__DIR__, "candidates_$weighting.csv")), 1)
        v = split(line, ",")
        push!(table, (lags = parse(Int, v[1]), cubic = parse(Int, v[2]), weighting = Symbol(v[3]), thin = String(v[4]), finish = String(v[5]), loss = parse(Float64, v[10])))
    end
    length(table) == 2 * sum(length ∘ candidates, (:rows, :records)) || error("some candidates are missing")
    sort!(table; by = c -> c.loss)
    raw = [recording(folder, name) for name in TRAIN]
    mkpath(joinpath(@__DIR__, "models"))
    digests, notes = Dict{String, String}(), Dict{String, Any}()
    save(name, model) = begin
        file = "models/$name.toml"
        save_model(joinpath(@__DIR__, file), model)
        digests[file] = bytes2hex(open(sha256, joinpath(@__DIR__, file)))
    end
    for (name, wanted) in ("chosen" => c -> true, "best_linear" => c -> c.cubic == 0)
        for c in Iterators.filter(wanted, table)
            records = [thinned(d, c.thin) for d in raw]
            model = fitted(c, records)
            c.finish == "refine" && (model = refined(c, model, records).model)
            full = fullrate(model, first(raw))
            errors = [free_run_error(full, d) for d in raw]
            all(isfinite, errors) || continue      # a candidate that fails on a training recording is out
            save(name, full)
            notes[name] = Dict("lags" => c.lags, "cubic" => c.cubic, "weighting" => string(c.weighting), "thin" => c.thin, "finish" => c.finish, "loss" => c.loss, "training_errors" => round.(errors; digits = 5))
            break
        end
    end
    # The published linear ARX again, to see whether we score the same sensor on the same samples.
    save("arx_control", fit(NARX(ylags = 1:1, ulags = 1:13), raw))
    save("arx_control_now", fit(NARX(ylags = 1:1, ulags = 0:12, contemporaneous = [1]), raw))
    open(joinpath(@__DIR__, "choice.toml"), "w") do io
        TOML.print(io, Dict("models" => ["chosen", "best_linear", "arx_control", "arx_control_now"], "sha256" => digests, "notes" => notes); sorted = true)
    end
    print(read(joinpath(@__DIR__, "choice.toml"), String))
    return
end

BLAS.set_num_threads(2)
let (folder, what) = ARGS
    what == "noise" ? noise(folder) : what == "choose" ? choose(folder) : compare(folder, Symbol(what))
end
