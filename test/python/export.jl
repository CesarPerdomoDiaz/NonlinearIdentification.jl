# Write synthetic cross-language fixtures to a fresh directory.
using NonlinearIdentification, LinearAlgebra, TOML
@assert Threads.nthreads() == BLAS.get_num_threads() == 1

function signals(phase, n)
    k = (1:n) .+ phase
    y = [1000 .+ 4sin.(0.21k) .+ mod.(k, 3)  0.003cos.(0.37k) .- 0.001sin.(k)]
    u = [mod.(7k, 19) .- 8  (mod.(11k, 17) .- 8) ./ 8]
    if phase == 9
        # Held-out synthetic impulses exercise cross-products and large z scores.
        u[5, 1], u[7, 2], y[8, 1], y[11, 2] = 64, -5, 800, -0.125
    end
    return Experiment(
        y, u, 0.125; orientation = :samples, id = "cycle-$phase",
        ynames = (:position, :speed), yunits = ("mm", "mm/s"),
        unames = (:motor, :load), uunits = ("V", "N")
    )
end

function export_cases(dir)
    mkdir(dir)
    training = signals(0, 89)
    spec = NARX(
        [
            [constant(), Y(1, 2), Y(3, 1), U(1, 1) * U(2, 2), U(3, 2)^2],
            [U(2, 1), Y(2, 1), Y(1, 2), Y(1, 1) * U(2, 2)^2],
        ]; warmup = 4
    )
    recursive = Model(
        spec, training, [
            [0.25, 0.25, 0.125, 0.5, -0.0625],
            [-0.5, 0.125, 0.25, -0.0078125],
        ]
    )
    direct = fitdirect(spec, training; horizon = 3, preprocess = :standardize)
    @assert recursive.warmup == direct.warmup == 4 && direct.model.warmup == 6
    @assert all(eq -> eq.stop === :fixed, direct.model.equations)
    save_model(joinpath(dir, "coupled.toml"), recursive)
    save_model(joinpath(dir, "scaled.toml"), direct)
    cases = map((2, 9)) do phase
        d = signals(phase, 18)
        run = simulate(recursive, d.u; history = prefix(d, 4))
        points = [forecast(direct, d; origin = o) for o in 4:length(d)]
        @assert run.status === :ok && all(p -> p.status === :ok, points)
        Dict(
            "id" => d.id, "u" => collect.(eachcol(d.u)), "y" => collect.(eachcol(d.y)),
            "simulated" => collect.(eachcol(run.values[:, 5:end])),
            "forecasts" => [p.values for p in points]
        )
    end
    open(joinpath(dir, "references.toml"), "w") do io
        TOML.print(io, Dict("cases" => collect(cases)); sorted = true)
    end
    return println("Julia $VERSION wrote two synthetic reference runs to ", dir)
end

export_cases(only(ARGS))
