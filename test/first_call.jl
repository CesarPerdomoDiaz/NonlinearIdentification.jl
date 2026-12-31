using NonlinearIdentification, Test, Random, LinearAlgebra

# The first fit of a session took 5 to 12 s of compilation. A fresh process is
# needed, because this one may have compiled the path already. Count compile
# time instead of elapsed time, so that a busy machine cannot fail the test.
@testset "Compilation left to a fresh session" begin
    script = raw"""
        using NonlinearIdentification
        Base.cumulative_compile_timing(true)
        function compiling(f)
            before = first(Base.cumulative_compile_time_ns())
            value = f()
            println((first(Base.cumulative_compile_time_ns()) - before) / 1e9)
            value
        end
        u = sin.((1:400) ./ 5)
        y = zeros(400)
        for k in 2:400
            y[k] = 0.7y[k-1] + 0.4u[k-1] + 0.1u[k-1]^2
        end
        d = compiling(() -> Experiment(y, u, 0.1; id="a"))
        s = compiling(() -> NARX(ylags=1:2, ulags=1:3, basis=PolynomialBasis(2)))
        compiling(() -> fit(NARX([constant(), Y(1), U(1)]), d))
        compiling(() -> fit(s, d))
        m = compiling(() -> fit(s, d, FROLS(max_terms=4)))
        compiling(() -> metrics(predict(m, d), d))
        compiling(() -> metrics(simulate(m, d.u; history=prefix(d, m.warmup)), d))
        compiling(() -> scorecard(m, d; horizons=[1, 5]))
        compiling(() -> tune([(s, LeastSquares()), (s, FROLS(max_terms=4))], d;
                             split=:chronological, cutoffs=[200, 300]))
        compiling(() -> sprint(show, MIME"text/plain"(), m))
        noisy = Experiment(y .+ [0.05sin(k^2) for k in 1:400], u, 0.1; id="noisy")
        compiling(() -> fit(NARX(elags=1:1), [noisy], ELS()))
        compiling(() -> refine(fit(NARX([constant(), Y(1), U(1)]), d), d))
        """
    if Base.JLOptions().use_compiled_modules == 1
        # Coverage makes Julia 1.10 ignore the stored native code. Keep the other
        # flags, so that the child finds the cache of this process.
        flags = filter(x -> !startswith(x, "--code-coverage") && x != "--pkgimages=no",
                       Base.julia_cmd().exec)
        cmd = `$flags --startup-file=no --project=$(Base.active_project()) -e $script`
        seconds = parse.(Float64, split(readchomp(cmd)))
        @test length(seconds) == 12
        @test maximum(seconds[3:5]) < 0.5
        @test sum(seconds) < 3
    else
        @test_skip "no package image to test"
    end
end

# Several commands of this repository load the source without a cache. There
# the tutorial path has no use and must not be compiled.
@testset "Loading from source skips the workload" begin
    script = raw"""
        using NonlinearIdentification
        const NI = NonlinearIdentification
        print(any(!isnothing, Base.specializations(only(methods(NI._tutorial_path)))))
        """
    cmd = `$(Base.julia_cmd()) --startup-file=no --compiled-modules=no --project=$(Base.active_project()) -e $script`
    @test readchomp(cmd) == "false"
end

@testset "The precompiled path leaves no trace" begin
    NI = NonlinearIdentification
    settings() = (copy(Random.default_rng()), precision(BigFloat), rounding(BigFloat),
                  BLAS.get_num_threads(), pwd(), copy(ENV))
    mktempdir() do folder
        cd(folder) do
            out = joinpath(folder, "out.txt")
            state = settings()
            # Any output, including a warning, would appear during installation.
            open(out, "w") do io
                redirect_stdio(; stdout=io, stderr=io) do
                    Base.CoreLogging.with_logger(Base.CoreLogging.SimpleLogger(io)) do
                        @test isnothing(NI._tutorial_path())
                    end
                end
            end
            @test settings() == state
            @test isempty(read(out, String))
            @test readdir(folder) == ["out.txt"]
        end
    end
    # A failure here costs start-up time only. Loading must go on.
    @test @test_logs isnothing(NI._run_quietly(() -> error("broken workload")))
    @test_throws InterruptException NI._run_quietly(() -> throw(InterruptException()))
end
