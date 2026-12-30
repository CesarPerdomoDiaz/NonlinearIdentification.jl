module SyntheticSavedChecks
using Test, LinearAlgebra, NonlinearIdentification
isempty(ARGS) || error("Synthetic test accepts no input")
const ROOT = dirname(Base.active_project())
realpath(pathof(NonlinearIdentification)) ==
    realpath(joinpath(ROOT, "src", "NonlinearIdentification.jl")) || error("Wrong project")
BLAS.set_num_threads(1)
Threads.nthreads() == BLAS.get_num_threads() == 1 || error("Use a single thread")
include(joinpath(ROOT, "benchmarks", "loaders.jl"))
include(joinpath(ROOT, "benchmarks", "models.jl"))
include("saved_checks.jl")

function invented(s, n=224)
    channels = s == "mirror" ? 3 : 1
    u = [sin(i*k*k/41) + 0.2cos((2i+1)*k^3/71) for i in 1:channels, k in 1:n]
    y = zeros(channels, n)
    for k in 3:n, i in 1:channels
        j = mod1(i+1, channels)
        y[i,k] = 0.105 + 0.19y[i,k-1] - 0.07y[i,k-2] + 0.55u[i,k-1] +
                 0.11u[i,k-2] + 0.05u[j,k-1]*u[i,k-1] + 0.013sin(i*k^3/29)
    end
    Experiment(y, u, 0.125; id="invented", yunits=fill(RULES[s].unit, channels))
end

@testset "synthetic history, trace and deterministic suffix" begin
    mktempdir(@__DIR__) do dir
        path, file = joinpath(dir, "invented.f64"), joinpath(dir, "invented.toml")
        for (s,kind,budget) in (("tanks","mean",0), ("tanks","selected_simulation",8),
                                ("emps","selected_prediction",4), ("silverbox","domain",0),
                                ("wiener_hammerstein","domain",0), ("mirror","polynomial",0),
                                ("mirror","arx",0), ("mirror","fir12",0))
            d = invented(s)
            n = RULES[s].n
            fit = fitkind(s, kind, [d], budget)
            save_model(file, fit)
            m = load_model(file)
            @test isnothing(check_equation(m, d, s, kind))
            original = blind_simulation(fit, d, n)
            @test original.status === :ok
            write(path, reinterpret(UInt8, vec(original.values[:, n+1:end])))
            # A post-origin measurement dependency would change the replay or fail.
            d.y[:, n+1:end] .= NaN
            @test isnothing(check_suffix(m, d, path, nothing))
            h = prefix(d, n)
            original.values[1,n+1] += 1
            @test_throws ErrorException check_path(m, h, d.u, original, nothing)
            if budget > 0
                trace = m.equations[1].path
                trace[1] = merge(trace[1], (forced=true,))
                @test_throws ErrorException check_equation(m, d, s, kind)
            elseif kind == "mean"
                manual = fitted(NARX([constant()]; warmup=n), invented(s),
                                copy(m.equations[1].coefficients))
                @test_throws ErrorException check_equation(manual, d, s, kind)
                write(path, zeros(UInt8, filesize(path)))
                @test_throws ErrorException check_suffix(m, d, path, nothing)
            end
        end
        # A prediction three units in the last place away must be rejected.
        d = invented("tanks")
        m = fitkind("tanks", "arx", [d], 0)
        h = prefix(d, RULES["tanks"].n)
        r = simulate(m, d.u; history=h, limit=LIMIT)
        @test isnothing(check_path(m, h, d.u, r, nothing))
        r.values[1,end] += 3eps(r.values[1,end])
        @test_throws ErrorException check_path(m, h, d.u, r, nothing)
        d = invented("emps", 26)
        d.y[1,20] = 3.0
        m = fitted(NARX([Y(1)^3]; warmup=20), d, [1.0])
        h = prefix(d,20)
        expected = [27.,19683.,NaN,NaN,NaN,NaN]
        write(path, reinterpret(UInt8,expected))
        @test isnothing(check_suffix(m, d, path, 23))
        @test_throws ErrorException check_suffix(m, d, path, 24)
        r = simulate(m, d.u; history=h, limit=LIMIT)
        r.values[1,end] = 0.0
        @test_throws ErrorException check_path(m, h, d.u, r, 23)
        r.values[1,end] = NaN
        r.valid[23] = true
        @test_throws ErrorException check_path(m, h, d.u, r, 23)
    end
end
end
