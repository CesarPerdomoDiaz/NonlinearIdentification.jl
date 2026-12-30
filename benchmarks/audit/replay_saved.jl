module SavedReplay

# Only the explicit --replay action opens a benchmark cache.
using NonlinearIdentification
const ROOT = dirname(Base.active_project())
const DRIVER = joinpath(ROOT, "benchmarks")
realpath(pathof(NonlinearIdentification)) == realpath(joinpath(ROOT, "src", "NonlinearIdentification.jl")) ||
    error("Wrong active package")
include(joinpath(DRIVER, "loaders.jl"))
include(joinpath(DRIVER, "models.jl"))

include("saved_checks.jl")

function replay(cache, run)
    isabspath(cache) && isabspath(run) || error("Use absolute paths")
    BLAS.set_num_threads(1)
    Threads.nthreads() == 1 || error("Use one Julia thread")
    count_models = count_equations = count_vectors = 0
    for s in SYSTEMS, amp in amplitudes(s)
        folder = joinpath(run, s, amp)
        ispath(joinpath(folder, "FAILED.txt")) && error("Study failure")
        trials = loadsplit(cache, s, "test", amp)
        for kind in STANDARD_MODELS
            model = load_model(joinpath(folder, kind * ".toml"))
            check_equation(model, first(trials).d, s, kind)
            count_models += 1
            count_equations += length(model.equations)
            failure = s == "emps" && kind == "domain" ? 2207 : nothing
            for record in trials
                d = record.d
                check_suffix(model, d, joinpath(folder, kind * "__" * d.id * ".f64"), failure)
                count_vectors += 1
            end
        end
    end
    (count_models, count_equations, count_vectors) == (49, 91, 168) || error("Incomplete replay")
    println("49 saved models, 91 equations, 168 identical suffixes. EMPS cubic diverged at 2207.")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) == 3 && ARGS[1] == "--replay" || error("usage: --replay CACHE RUN")
    replay(ARGS[2], ARGS[3])
end
end
