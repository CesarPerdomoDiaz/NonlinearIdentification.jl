# Reuse the pinned source-only compatibility check. Neither the optional solver
# package nor its full dependency graph is imported by this separate experiment.
include("run.jl")
length(ARGS)==4 || error("usage: source_forward.jl DATA SOURCE_CACHE STANDARD_RUN NEW_RUN")
const DATA_ROOT,SOURCE_CACHE,BASE_RUN,NEW_RUN = abspath.(ARGS)
ispath(NEW_RUN) && error("Use a new run directory")
BLAS.set_num_threads(1)
empty!(ARGS)
push!(ARGS,SOURCE_CACHE)
module Tagged
include(joinpath(@__DIR__,"..","comparisons","source_kernels.jl"))
end

function direct(s,train,budget)
    n = RULES[s].n
    spec = NARX(dictionary(s,"polynomial"); warmup=n)
    # Pass identical post-warm-up rows to the tagged solver to isolate its
    # numerical choices from the package's lag and prediction operations.
    coef = map(axes(first(train).y,1)) do j
        data = designmatrix(spec,train;output=j)
        # UpdatableQRFactorizations allocates a quadratic rotation buffer in
        # the row count. The joint QR factor preserves every candidate's RSS.
        R = qr!(hcat(data.X,data.y)).R
        B = R[:,1:end-1]
        z = R[:,end]
        coef = collect(Tagged.ForwardKernels.fr(B,z;sparsity=budget))
        @assert isapprox(norm(data.X*coef-data.y),norm(B*coef-z);rtol=1e-8,atol=1e-9)
        coef
    end
    fitted(spec,train,coef)
end

function forwardstudy(s,amp)
    base = joinpath(BASE_RUN,s,amp)
    cfg = joinpath(base,"frozen.toml")
    frozen = TOML.parsefile(cfg)
    frozen["source_sha256"]==dataset_digest(s) || error("Dataset has changed")
    for (name,digest) in frozen["files"]
        name=="compressed.jl" && continue  # inactive in the mandatory run
        filedigest(joinpath(@__DIR__,name)) == digest || error("Changed benchmark file $name")
    end
    budget = frozen["budgets"]["selected_simulation"]
    folder = mkpath(joinpath(NEW_RUN,s,amp))
    train = [x.d for x in loadsplit(DATA_ROOT,s,"train",amp)]
    timed = @timed direct(s,train,budget)
    m = timed.value
    kind = "compressed_kernel"
    frozen["models"] = [kind]
    frozen["reference_sha256"] = filedigest(cfg)
    frozen["row_transform"] = "unpivoted QR of joint [X y], retain R"
    frozen["kernel_revision"] = Tagged.PINS["fr"]["ref"]
    frozen["kernel_blob"] = Tagged.PINS["fr"]["blob"]
    frozen["entry_sha256"] = filedigest(@__FILE__)
    f = joinpath(folder,"frozen.toml")
    write_toml(f,frozen)
    save_model(joinpath(folder,kind*".toml"),m)
    write(joinpath(folder,kind*".txt"),equation(m)*"\n")
    model = (;kind,m,seconds=timed.time,bytes=timed.bytes)
    test = [x.d for x in loadsplit(DATA_ROOT,s,"test",amp)]
    cp(joinpath(base,"signals.csv"),joinpath(folder,"signals.csv"))
    evaluate(folder,s,amp,[model],filedigest(f),test)
    println(read(joinpath(folder,"summary.csv"),String))
end

mkpath(NEW_RUN)
write_toml(joinpath(NEW_RUN,"run.toml"),Dict("julia"=>string(VERSION),
    "utc"=>string(now(UTC)),"blas_threads"=>BLAS.get_num_threads(),
    "reference_run_sha256"=>filedigest(joinpath(BASE_RUN,"run.toml")),
    "kernel_pins_sha256"=>filedigest(joinpath(@__DIR__,"..","comparisons","kernel_sources.toml"))))
for s in SYSTEMS, amp in amplitudes(s)
    forwardstudy(s,amp)
end

