# This is deliberately separate from Pkg.test. It must start in a clean process.
using Pkg, Test
length(ARGS) == 3 || error("Pass a Git URL, a full commit SHA and a new analysis directory")
url, revision, dest = ARGS
occursin(r"^[0-9a-f]{40}$", revision) || error("An immutable Git revision is required")
project = abspath(dest)
ispath(project) && error("Use a new analysis directory")
Pkg.activate(project)
Pkg.add(url=url, rev=revision)
using NonlinearIdentification

@testset "Install the requested Git revision" begin
    pkg = Base.PkgId(NonlinearIdentification)
    @test string(pkg.uuid) == "5f54c329-f716-4fb8-847b-4f0e3a9dfce7"
    info = Pkg.dependencies()[pkg.uuid]
    @test info.is_tracking_repo
    @test info.git_revision == revision
    @test realpath(info.source) == realpath(pkgdir(NonlinearIdentification))
    @test realpath(info.source) != realpath(joinpath(@__DIR__, ".."))
    @test isfile(joinpath(project, "Manifest.toml"))
    println("Loaded ", revision, " from ", info.source)
end

# The tutorial comes from this checkout, while both processes load the pinned library.
include(joinpath(@__DIR__, "..", "examples", "trials", "run.jl"))
@testset "Reproduce the installed-package tutorial" begin
    result = ActuatorTrials.study(joinpath(project, "results"))
    @test result.excluded == Dict("train-b" => 26)
    @test length(result.replay) == 79
    @test all(s -> s.n == 75, result.scores)
    @test [s.rmse for s in result.scores] ≈ [0.0086110413062, 0.0278890753996, 0.0266483126662] atol=1e-10 rtol=0
end

# Examples shipped with the package must also run from an unrelated directory.
@testset "Run the installed examples in fresh processes" begin
    root = pkgdir(NonlinearIdentification, "examples")
    mktempdir() do dir
        cd(dir) do
            julia = `$(Base.julia_cmd()) --startup-file=no --project=$project`
            for script in ("quickstart.jl", "five_minutes.jl", "delay_study.jl", "forecast_information.jl",
                           joinpath("kite", "first_fit.jl"))
                @test success(pipeline(`$julia $(joinpath(root, script))`; stdout=devnull, stderr=stderr))
            end
            @test success(pipeline(`$julia $(joinpath(root, "trials", "run.jl")) study`; stdout=devnull, stderr=stderr))
            @test readdir() == ["study"]
        end
    end
end
