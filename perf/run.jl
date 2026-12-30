# From the package root, choose a fresh output directory.
# julia --threads=1 --startup-file=no --project=. perf/run.jl perf-results
const LOAD_TIME = @timed @eval using NonlinearIdentification
using LinearAlgebra, Random, SHA, Test, TOML, Dates
const NI = NonlinearIdentification
BLAS.set_num_threads(1)

const REPEATS = 5
const SEED = 27521
const BUDGET = 5
const BLOCK = 512
const LIMIT_BYTES = 1024^2
const ROOT = dirname(@__DIR__)
const CASES = ((name="small", trials=2, samples=256, ny=2, nu=(2,1)),
               (name="large", trials=6, samples=4096, ny=3, nu=(4,4)))

function make_case(c, T=Float64)
    rng = MersenneTwister(SEED)
    records = map(1:c.trials) do j
        u = 2 .* rand(rng, T, 2, c.samples) .- one(T)
        y = zeros(T, c.samples)
        y[1:2] .= (0.12*j, -0.07*j)
        for k in 3:c.samples
            y[k] = 0.53*y[k-1] - 0.14*y[k-2] + 0.32*u[1,k-1] +
                   0.21*u[1,k-2]*u[2,k-1] - 0.17*y[k-1]*u[2,k-1]
        end
        Experiment(y, u, 0.1; id=j)
    end
    spec = NARX(ylags=1:c.ny, ulags=[1:c.nu[1],1:c.nu[2]], basis=PolynomialBasis(2))
    guard = max(c.ny, c.nu...)
    cols = Int(dictionary_size(c.ny + sum(c.nu), 2))
    rows = (c.samples-guard) * c.trials
    (; records, spec, guard, rows, cols, solver=FROLS(max_terms=BUDGET))
end

fit_dense(x) = fit(x.spec, x.records, x.solver)
fit_fixed(x) = fit(x.spec, x.records, LeastSquares())
fit_blocked(x) = fit(x.spec, x.records, x.solver; blockrows=BLOCK, max_bytes=LIMIT_BYTES)
predict_all(x,m) = [predict(m, d) for d in x.records]
predict_ten(x,m) = [predict(m, d; horizon=10) for d in x.records]
simulate_all(x,m) = [simulate(m, d.u; history=prefix(d,m.warmup)) for d in x.records]
simulate_one(m,d) = simulate(m, d.u; history=prefix(d,m.warmup))

function guard_result(x)
    try
        fit(x.spec, x.records, x.solver; max_bytes=LIMIT_BYTES)
    catch err
        err isa ArgumentError || rethrow()
        msg = sprint(showerror, err)
        occursin("design needs", msg) || rethrow()
        return msg
    end
    error("Expected the dense design guard to reject the large case")
end

# Force a runtime call so that the initial timing includes compilation inside
# the workload, even when the caller can infer the workload's return type.
function observe(f, args...)
    Base.@nospecialize f args
    @timed Base.invokelatest(f, args...)
end

function measure(t)
    gc = isdefined(Base, :gc_alloc_count) ? Base.gc_alloc_count(t.gcstats) : missing
    compiled = hasproperty(t, :compile_time) ? t.compile_time : missing
    (; seconds=t.time, allocated_bytes=t.bytes, allocations=gc, gc_seconds=t.gctime,
       compile_seconds=compiled, process_peak_bytes=Int(Sys.maxrss()))
end

csvcell(x) = string('"', replace(string(x), "\"" => "\"\""), '"')
function write_rows(path, rows)
    open(path,"w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(csvcell.(values(row)), ','))
        end
    end
end

function bench!(rows, label, c, x, f, args...)
    GC.gc()
    initial = observe(f,args...)
    fixed = label == "fit_fixed"
    n_used = fixed ? x.cols : BUDGET
    info = (; case=c.name, operation=label, trials=c.trials, samples_per_trial=c.samples,
            design_rows=x.rows, candidates=x.cols, model_terms=n_used)
    push!(rows, (; info..., run=0, measure(initial)...))
    if initial.value isa Model
        @assert length(only(initial.value.equations).terms) == n_used
    else
        @assert all(p -> p.status === :ok, initial.value)
    end
    for i in 1:REPEATS
        sample = observe(f,args...)
        push!(rows, (; info..., run=i, measure(sample)...))
    end
    initial.value
end

function rank_check()
    u = collect(range(-1.0,1.0; length=128))
    d = Experiment([0.; 3 .* u[1:end-1]], permutedims(hcat(u,u)), 0.2)
    eq = only(fit(NARX(Term[U(1,1), U(1,2)]), d).equations)
    @assert eq.stop === :rank_deficient && eq.rank == 1
    @assert eq.coefficients ≈ [1.5, 1.5]
    Dict("columns"=>2, "rank"=>eq.rank, "reason"=>String(eq.stop),
         "coefficients"=>eq.coefficients, "condition"=>eq.condition)
end

function inference!(rows, label, f, args...)
    result = f(args...)
    signature = Tuple{map(typeof,args)...}
    inferred = Base.return_types(f, signature)
    actual = typeof(result)
    exact = length(inferred) == 1 && only(inferred) == actual
    push!(rows, (; operation=label, inferred=join(string.(inferred), " | "),
                 actual=string(actual), exact))
end

function dispatch_checks(dir)
    rows = NamedTuple[]
    for T in (Float64, Float32)
        x = make_case(first(CASES), T)
        m = fit_dense(x)
        d = first(x.records)
        @assert m isa Model{T} && simulate_one(m,d) isa Prediction{T}
        inference!(rows, "fit/$T", fit, x.spec, x.records, x.solver)
        inference!(rows, "predict/$T", predict, m, d)
        inference!(rows, "simulate_one/$T", simulate_one, m, d)
        inference!(rows, "equation_step/$T", NI._evaleq, only(m.equations), d.y, d.u,
                   zeros(T,1,0), x.guard+1)
    end
    write_rows(joinpath(dir, "inference.csv"), rows)
    amb = Test.detect_ambiguities(NI; recursive=true)
    unbound = Test.detect_unbound_args(NI; recursive=true)
    Dict("ambiguities"=>sort!(string.(collect(amb))),
         "unbound_args"=>sort!(string.(collect(unbound))),
         "inferred_exact"=>count(r->r.exact, rows), "checked_signatures"=>length(rows))
end

function inspect_case!(rows, c)
    x = make_case(c)
    dense_bytes = (x.cols + 1) * x.rows * sizeof(Float64)
    stats = Dict{String,Any}("rows"=>x.rows, "columns"=>x.cols,
                             "primary_dense_bytes"=>dense_bytes)
    model = bench!(rows, "fit_frols", c, x, fit_dense, x)
    bench!(rows, "predict_1", c, x, predict_all, x, model)
    bench!(rows, "predict_10", c, x, predict_ten, x, model)
    free = bench!(rows, "simulate", c, x, simulate_all, x, model)
    stats["largest_replay_rmse"] = maximum(only(metrics(p,d)).rmse
                                           for (p,d) in zip(free,x.records))
    stats["support"] = only(model.equations).selected
    bench!(rows, "fit_fixed", c, x, fit_fixed, x)
    if dense_bytes > LIMIT_BYTES
        guard_result(x)
        rejection = observe(guard_result, x)
        stats["dense_guard"] = rejection.value
        stats["guard_cap_bytes"] = LIMIT_BYTES
        stats["guard_measured_allocated_bytes"] = rejection.bytes
        @assert rejection.bytes < dense_bytes
        compact = bench!(rows, "fit_blocked", c, x, fit_blocked, x)
        stats["blockrows"] = BLOCK
        stats["primary_blocked_bytes"] = (BLOCK+x.cols+1) * (x.cols+1) * sizeof(Float64)
        eq, q = only(model.equations), only(compact.equations)
        @assert eq.selected == q.selected
        stats["max_abs_coefficient_delta"] = maximum(abs, eq.coefficients - q.coefficients)
        stats["max_abs_ERR_delta"] = maximum(abs(a.err-b.err) for (a,b) in zip(eq.path,q.path))
        @assert max(stats["max_abs_coefficient_delta"], stats["max_abs_ERR_delta"]) < 1e-10
    end
    stats
end

function summaries(samples)
    result = NamedTuple[]
    for cold in filter(x -> x.run == 0, samples)
        warm = [s for s in samples if s.run > 0 && s.case==cold.case && s.operation==cold.operation]
        med(field) = sort(getproperty.(warm, field))[cld(length(warm),2)]
        push!(result, (; case=cold.case, operation=cold.operation, candidates=cold.candidates,
                       first_ms=1000*cold.seconds, first_compile_ms=1000*cold.compile_seconds,
                       median_ms=1000*med(:seconds), median_bytes=med(:allocated_bytes),
                       median_allocations=med(:allocations), peak_bytes=last(warm).process_peak_bytes))
    end
    result
end

function main(dir)
    ispath(dir) && error("Use a fresh output directory")
    mkpath(dir)
    samples = NamedTuple[]
    data = Dict{String,Any}(
        "started_utc"=>string(Dates.now(Dates.UTC)),
        "julia"=>string(VERSION), "llvm"=>string(Base.libllvm_version),
        "kernel"=>string(Sys.KERNEL), "arch"=>string(Sys.ARCH),
        "cpu"=>strip(first(Sys.cpu_info()).model), "cpu_target"=>string(Sys.CPU_NAME),
        "logical_cpus"=>Sys.CPU_THREADS, "physical_memory_bytes"=>Int(Sys.total_memory()),
        "julia_threads"=>Threads.nthreads(), "blas_threads"=>BLAS.get_num_threads(),
        "blas"=>string(BLAS.get_config()), "seed"=>SEED, "repeats"=>REPEATS,
        "package_load_seconds"=>LOAD_TIME.time, "package_load_bytes"=>LOAD_TIME.bytes)
    files = vcat(["Project.toml", "perf/run.jl"],
                 ["src/"*f for f in readdir(joinpath(ROOT,"src")) if endswith(f,".jl")])
    data["sha256"] = Dict(f => bytes2hex(sha256(read(joinpath(ROOT,f)))) for f in files)
    for c in CASES
        println("Benchmarking ", c.name)
        data[c.name] = inspect_case!(samples,c)
    end
    write_rows(joinpath(dir,"samples.csv"), samples)
    summary = summaries(samples)
    write_rows(joinpath(dir,"summary.csv"), summary)
    data["singular_fit"] = rank_check()
    data["dispatch"] = dispatch_checks(dir)
    data["process_peak_bytes"] = Int(Sys.maxrss())
    open(joinpath(dir,"audit.toml"),"w") do io
        TOML.print(io, data; sorted=true)
    end
    for row in summary
        println(row.case, " ", row.operation, " ", round(row.median_ms; digits=3),
                " ms, ", row.median_bytes, " allocated bytes")
    end
    println("Dispatch checks ", data["dispatch"])
    println("Process peak ", data["process_peak_bytes"], " bytes")
end

length(ARGS)==1 || error("Pass one new output directory")
main(only(ARGS))
