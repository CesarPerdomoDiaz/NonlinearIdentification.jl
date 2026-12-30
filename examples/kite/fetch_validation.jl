# Optional fetch for the pre-final validation set only.
using Downloads, SHA, Printf
include("data.jl")

function fetch_validation(dir)
    ispath(dir) && error("choose a new destination")
    metadata = readlines(joinpath(@__DIR__,"validation_blobs.csv"))
    length(metadata)==10 || error("invalid validation metadata")
    mkpath(dir)
    for (cycle,line) in zip(56:65,metadata)
        id,oid = split(line,',')
        parse(Int,id)==cycle || error("unexpected cycle")
        file = @sprintf("20191008_%04d.csv",cycle)
        url = "https://raw.githubusercontent.com/awegroup/Flightdata08102019/$REVISION/$file"
        Downloads.download(url,joinpath(dir,file);timeout=120)
        _,check=rawcycle(dir,cycle,oid)
        println(file," ",check.sha256)
    end
    cp(joinpath(@__DIR__,"ATTRIBUTION.md"),joinpath(dir,"ATTRIBUTION.md"))
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && fetch_validation(only(ARGS))
