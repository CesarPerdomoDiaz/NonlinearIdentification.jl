# Run each method in a fresh process. Installation is always a separate explicit step.
# Normal mode fails if any package is missing. --offline selects the two local checks.
using TOML

# CompressedSensing 1.0.1 depends on WoodburyFactorizations, which overwrites a
# LinearAlgebra method. Julia refuses to precompile such a package, so load this
# route from source wherever no cache exists. The solver itself is unchanged.
loadflags(name) = name != "forward" ? `` :
    VERSION >= v"1.11" ? `--compiled-modules=existing` : `--compiled-modules=no`

function main(args)
    offline = "--offline" in args
    paths = filter(!=("--offline"), args)
    length(paths) == 1 || error("Usage: julia --project=. comparisons/run.jl NEW_DIR [--offline]")
    out = abspath(only(paths))
    ispath(out) && error("Use a new output directory to avoid overwriting evidence")
    mkpath(out)
    root = dirname(@__DIR__)
    routes = ["offline", "companion"]
    optional = ["control","sparse","forward"]
    offline || append!(routes,optional)
    status = Dict{String,String}()
    for name in routes
        external = name in optional
        project = external ? joinpath(@__DIR__,name) : root
        script = external ? joinpath(project,"run.jl") : joinpath(@__DIR__,name*".jl")
        log = joinpath(out,name*".log")
        ok = open(log,"w") do io
            cmd = `$(Base.julia_cmd()) $(loadflags(name)) --startup-file=no --project=$project $script $out`
            success(pipeline(cmd; stdout=io,stderr=io))
        end
        status[name] = ok ? "passed" : "failed"
        println(name, " ", status[name], " (", log, ")")
        if external
            for file in ("Project.toml","Manifest.toml")
                source = joinpath(project,file)
                isfile(source) && cp(source, joinpath(out,name*"-"*file))
            end
        end
    end
    if offline
        for name in optional
            status[name] = "not run (--offline)"
        end
    end
    open(joinpath(out,"status.toml"),"w") do io
        TOML.print(io,status; sorted=true)
    end
    any(==("failed"),values(status)) && error("Review failed comparisons in $out")
end
main(ARGS)
