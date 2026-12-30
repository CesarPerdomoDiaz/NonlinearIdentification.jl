# Coordinator entry point. Run in an existing environment with the package
# and optionally the three JuliaControl adapter dependencies. No file output.
using LinearAlgebra
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
const REQUESTED = "--pem" in ARGS
REQUESTED && VERSION != v"1.13.5" && error("PEM is registered for Julia 1.13.5")
all(==("--pem"), ARGS) || error("expected --pem or no arguments")
using NonlinearIdentification
include("latent.jl")
include("fixtures.jl")

const ADAPTER = if REQUESTED
    include("juliacontrol_adapter.jl")
    println(JuliaControlAdapter.versions())
    JuliaControlAdapter.fit_pem
end

function developer_check(arm)
    train = DevSignals.fixture(:train;arm)
    fits = Latent.fit_all(train; pem=ADAPTER)
    check = DevSignals.fixture(:changed;arm)
    rows = Latent.score_all(fits,check)
    @assert length(rows) == 6 && all(r -> r.targets == 3:66, rows)
    for r in fits
        println((; arm, r.method, r.status, r.detail, r.targets, r.cost,
                 parameters=isnothing(r.fit) ? nothing : (; r.fit.θ,r.fit.state,r.fit.radius)))
    end
    for r in rows
        println((; arm,r.method,r.endpoint,r.input,r.outputs,r.targets,r.n,r.nfinite,
                 r.status,r.detail,r.first_failed,r.rmse,r.p95,r.bias))
    end
    all(r -> r.status === (r.method === :pem && !REQUESTED ? :not_run : :ok),rows)
end

println("Developer fixtures only. Julia ",VERSION,", threads ",Threads.nthreads(),
        ", BLAS ",BLAS.get_num_threads(),", package ",Base.pkgversion(NonlinearIdentification))
const COMPLETE = map(developer_check,(:saturation,:linear))
all(COMPLETE) || error("incomplete developer check, see retained rows above")
