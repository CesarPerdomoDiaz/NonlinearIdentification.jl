# Optional source retrieval only. This command never evaluates downloaded code.
using Downloads, SHA, TOML
dest = abspath(only(ARGS))
ispath(dest) && error("Use a fresh cache path")
pins = TOML.parsefile(joinpath(@__DIR__,"kernel_sources.toml"))
for (key,p) in sort(collect(pins); by=first)
    url = join(["https://raw.githubusercontent.com",p["repo"],p["ref"],p["path"]],'/')
    io = IOBuffer()
    Downloads.download(url, io)
    raw = take!(io)
    blob = bytes2hex(sha1([codeunits("blob $(length(raw))\0"); raw]))
    blob == p["blob"] || error("Git blob mismatch for $url")
    path = joinpath(dest,p["repo"],p["path"])
    mkpath(dirname(path))
    write(path,raw)
    println(key, " ", blob, " ", url)
end
