# Locate the change that moved the tanks FIR(12) score. See HISTORY_PLAN.md.
#   julia --project=REVISION_TREE benchmarks/audit/tanks_history.jl --reference CACHE FILE
#   julia --project=REVISION_TREE benchmarks/audit/tanks_history.jl --measure CACHE FILE LABEL
# The active project supplies the package revision under test. The loader and the
# reference always come from the checkout that contains this script.
module TanksHistory
using NonlinearIdentification, LinearAlgebra
include(joinpath(@__DIR__, "..", "loaders.jl"))

const ARCHIVED = 1.153123304608267      # benchmarks/reference/linux/summary.csv
const LIMIT = 1e-10 + 1e-6 * ARCHIVED   # benchmarks/compare_linux.py

function rowsof(cache, part)
    d = only(loadsplit(cache, "tanks", part)).d
    [j == 0 ? 1.0 : d.u[1,t-j] for t = 51:1024, j = 0:12], d.y[1,51:1024], d
end

function reference(cache, file)
    X, y, _ = rowsof(cache, "train")
    M = Rational{BigInt}.([X y])
    den = maximum(denominator, M)
    Z = BigInt.(M .* den)
    G = Z' * Z
    b = Rational{BigInt}.(G[1:13,1:13]) \ Rational{BigInt}.(G[1:13,14])
    @assert G[1:13,1:13] * b == G[1:13,14]
    write(file, join(b, "\n"))
end

function measure(cache, file, label)
    BLAS.set_num_threads(1)
    exact = [parse(BigInt, split(l, "//")[1]) // parse(BigInt, split(l, "//")[2]) for l in eachline(file)]
    _, _, train = rowsof(cache, "train")
    A, b, test = rowsof(cache, "test")
    m = fit(NARX(vcat(Term[constant()], Term[U(l,1) for l in 1:12]); warmup=50), train, LeastSquares())
    q = only(m.equations)
    p = simulate(m, test.u; history=prefix(test, 50), limit=1e12)
    setprecision(BigFloat, 256) do
        rms(z) = norm(z) / sqrt(BigFloat(length(z)))
        big(c) = BigFloat.(A) * BigFloat.(c) - BigFloat.(b)
        ref, stored = rms(big(exact)), rms(big(q.coefficients))
        issued = rms(BigFloat.(p.values[1,51:1024]) - BigFloat.(b))
        coef = norm(BigFloat.(q.coefficients) - BigFloat.(exact)) / norm(BigFloat.(exact))
        r(x) = round(Float64(x); sigdigits=6)
        limit = 1e-10 + 1e-6 * ref
        println(join((label, VERSION, q.rank, r(q.condition), r(coef), Float64(ref), Float64(stored), Float64(issued),
                      r(stored - ref), r(issued - ref), r(issued - ARCHIVED), abs(issued - ARCHIVED) <= LIMIT), ","))
        max(abs(stored - ref), abs(issued - ref)) <= limit ||
            error("the refit is farther than $(r(limit)) from the exact least-squares solution")
    end
end

const HEADER = "revision,julia,rank,condition,coefficient_error,reference_rmse,stored_rmse,issued_rmse," *
               "stored_minus_reference,issued_minus_reference,issued_minus_archived,inside_gate"
if abspath(PROGRAM_FILE) == @__FILE__()
    ARGS[1] == "--reference" ? reference(ARGS[2], ARGS[3]) :
    ARGS[1] == "--measure" ? measure(ARGS[2], ARGS[3], ARGS[4]) : error("see the header")
end
end
