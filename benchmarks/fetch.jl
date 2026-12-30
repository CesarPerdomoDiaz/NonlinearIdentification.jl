# Explicit opt-in, separate from the model runner. Only pinned bytes enter the cache.
using Downloads
include("sources.jl")
isempty(ARGS) && error("usage: julia benchmarks/fetch.jl DIRECTORY [silverbox tanks wiener_hammerstein emps mirror]")
root = abspath(first(ARGS))
isdir(root) || mkpath(root)
systems = length(ARGS) == 1 ? SYSTEMS : ARGS[2:end]
all(in(SYSTEMS),systems) || error("Unknown dataset")
failures = String[]
for s in systems, name in filenames(s)
    target = joinpath(root,name)
    try
        if !isfile(target)
            mktempdir(root) do tmp
                path = joinpath(tmp,name)
                Downloads.download(SOURCES[name]["url"],path; timeout=120)
                checkedfile(path,name)
                mv(path,target)
            end
        end
        checkedfile(target,name)
        println(name,"  ",SOURCES[name]["sha256"])
    catch err
        err isa InterruptException && rethrow()
        @error "Could not verify source" name exception=err
        push!(failures,name)
    end
end
isempty(failures) || error("Unavailable or incorrect files: $(join(failures,", "))")

