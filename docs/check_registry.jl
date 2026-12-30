# Look for the package name and UUID in the installed copy of the General registry.
# Update the copy first (`] registry update`), then run
#
#     julia --project=. docs/check_registry.jl
import Pkg, TOML
using Dates

project = TOML.parsefile(joinpath(@__DIR__,"..","Project.toml"))
name, uuid = project["name"], Base.UUID(project["uuid"])
registries = filter(r -> r.name == "General",Pkg.Registry.reachable_registries())
isempty(registries) && error("the General registry is not installed")
for r in registries
    known = Dict(id => p.name for (id,p) in r.pkgs)
    # The search must find a package that is registered.
    "ControlSystemIdentification" in values(known) || error("the copy of the registry is incomplete")
    alike = [n for n in values(known) if lowercase(n) == lowercase(name)]
    println("General, tree ",r.tree_info,", file of ",Date(unix2datetime(mtime(r.path))),": ",length(known)," packages")
    println("  name ",name,isempty(alike) ? " is unused" : " is TAKEN")
    println("  UUID ",uuid,haskey(known,uuid) ? " is TAKEN by $(known[uuid])" : " is unused")
end
