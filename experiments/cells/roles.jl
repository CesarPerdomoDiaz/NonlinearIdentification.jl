# Give every cell its role from file names and laboratories alone, before a measurement is opened.
#
#     julia experiments/cells/roles.jl experiments_meta.csv listing.json
#
# Writes `cells.csv` next to this file. `experiments_meta.csv` is file 47627029 of the archive and
# `listing.json` is https://api.figshare.com/v2/articles/25975315.
using SHA

const SALT = "cells-20261226/"

function files(listing)
    s = read(listing,String)
    folders = Dict(m[1] => m[2] for m in eachmatch(r"\"(\d+)\": ?\"Multi-Stage_Aging_Study/Stage_([12])\"",s))
    # For one file only the uploader gave an MD5 value.
    entry = r"\"id\": ?(\d+), ?\"name\": ?\"(TP_[kz]\d\d_\d\d)\.zip\", ?\"size\": ?(\d+).*?\"supplied_md5\": ?\"([0-9a-f]{32})\""
    [(id=m[1],stage=folders[m[1]],name=m[2],bytes=m[3],md5=m[4]) for m in eachmatch(entry,s)]
end

function laboratories(meta)
    lines = split(replace(read(meta,String),"\ufeff"=>"","\r"=>""),'\n';keepempty=false)
    mark = count(==(';'),first(lines)) > 3 ? ';' : ','
    at(name) = findfirst(==(name),strip.(split(first(lines),mark)))
    serial,lab,stage = at("serial"),at("lab"),at("stage")
    # Weights, resistances and voltages stand in the same file. They are not read.
    Dict((String(c[stage]),String(c[serial])) => String(c[lab]) for c in split.(lines[2:end],mark))
end

function roles(meta,listing)
    labs = laboratories(meta)
    cells = [(;f...,lab=labs[(f.stage,f.name)]) for f in files(listing)]
    length(cells) == length(labs) == 279 || error("expected 279 cells, found $(length(cells)) files and $(length(labs)) entries")
    order(c) = bytes2hex(sha256(SALT*c.id))
    transfer = sort(filter(c -> c.lab == "SIE",cells);by=order)
    others = sort(filter(c -> c.lab != "SIE",cells);by=order)
    role(i) = i <= 6 ? "development" : i <= 85 ? "calibration" : "assessment"
    [[(;role=role(i),c...) for (i,c) in enumerate(others)]; [(;role="transfer",c...) for c in transfer]]
end

if abspath(PROGRAM_FILE) == @__FILE__
    table = roles(ARGS...)
    open(joinpath(@__DIR__,"cells.csv"),"w") do io
        println(io,"role,lab,stage,cell,file,bytes,md5")
        foreach(c -> println(io,join((c.role,c.lab,c.stage,c.name,c.id,c.bytes,c.md5),',')),table)
    end
    for r in ("development","calibration","assessment","transfer"), l in ("HM","INT","SIE")
        n = count(c -> c.role == r && c.lab == l,table)
        n > 0 && println(r,' ',l,' ',n)
    end
end
