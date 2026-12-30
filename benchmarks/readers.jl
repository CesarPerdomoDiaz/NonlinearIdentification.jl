# Deliberately narrow decoders for these exact SHA-256-checked public recordings.
# No evaluation of source text or pickles. For general MATLAB use MAT.jl instead.
import Zlib_jll, p7zip_jll
include("sources.jl")
Base.ENDIAN_BOM == 0x04030201 || error("Use a little-endian host for this benchmark")

function inflate_matrix(payload)
    dest = Vector{UInt8}(undef, 2_000_000)
    n = Ref{Culong}(length(dest))
    code = ccall((:uncompress,Zlib_jll.libz), Cint,
                 (Ptr{UInt8},Ref{Culong},Ptr{UInt8},Culong), dest,n,payload,length(payload))
    code == 0 || error("Invalid or oversized compressed MATLAB matrix")
    resize!(dest,Int(n[]))
end

function matelement(io)
    tag = read(io,UInt32)
    compact = Int(tag >> 16)
    if compact != 0
        compact <= 4 && bytesavailable(io) >= 4 || error("Bad compact MAT tag")
        return Int(tag & 0x0000ffff),read(io,4)[1:compact]
    end
    n = Int(read(io,UInt32))
    padding = tag == 15 ? 0 : mod(-n,8)
    n + padding <= bytesavailable(io) || error("Truncated MAT tag")
    values = read(io,n)
    skip(io,padding)
    return Int(tag),values
end

function matarrays(raw)
    length(raw) >= 128 && raw[125:128] == UInt8[0,1,73,77] ||
        error("Expected little-endian MATLAB 5")
    io = IOBuffer(raw)
    seek(io,128)
    out = Dict{String,Matrix{Float64}}()
    while !eof(io)
        tag, body = matelement(io)
        if tag == 15
            buf = IOBuffer(inflate_matrix(body))
            tag, body = matelement(buf)
            eof(buf) || error("Unexpected compressed payload")
        end
        tag == 14 || error("Expected numeric matrix")
        field = IOBuffer(body)
        f,flags = matelement(field)
        d,dims = matelement(field)
        a,name = matelement(field)
        t,values = matelement(field)
        (f,d,a) == (6,5,1) && length(flags)==8 && flags[1]==6 &&
            length(dims)==8 && eof(field) || error("Unexpected MAT matrix format")
        key = String(name)
        haskey(out,key) && error("Duplicate MAT variable $key")
        nr,nc = Int.(reinterpret(Int32,dims))
        T = t == 9 ? Float64 : t == 2 ? UInt8 : t == 4 ? UInt16 : error("Unsupported MAT values")
        0 < nr <= 188000 && 0 < nc <= 188000 && nr*nc*sizeof(T) == length(values) ||
            error("Bad dimensions for $key")
        out[key] = reshape(Float64.(reinterpret(T,values)),nr,nc)
    end
    out
end

function npyarray(raw,nr)
    io = IOBuffer(raw)
    read(io,8) == UInt8[0x93,78,85,77,80,89,1,0] || error("Expected NPY version 1")
    header = String(read(io,Int(read(io,UInt16))))
    dims = (8192,3,nr,2)
    occursin("'descr': '<f8'",header) && occursin("'fortran_order': False",header) &&
        occursin("'shape': $dims",header) || error("Unexpected NPY tensor layout")
    bytesavailable(io) == prod(dims)*8 || error("Wrong NPY payload size")
    # Python C order [time, channel, realization, period] -> Julia [channel,time,r,p].
    permutedims(reshape(reinterpret(Float64,read(io)), reverse(dims)),(3,4,2,1))
end

function mirrorbytes(root,name)
    path = joinpath(root,name)
    isfile(path) && return checkedfile(path,name)
    # Optional original archive, never expanded to the filesystem.
    file = joinpath(root,"combined_data.npz")
    isfile(file) || error("Missing $name and combined_data.npz")
    filesize(file)==19532226 || error("Wrong pinned NPZ size")
    blob = bytes2hex(sha1(vcat(codeunits("blob 19532226\0"),read(file))))
    blob == "1b0650c8cd5b89282eec130034c6c9f0d0971f30" || error("Wrong pinned NPZ blob")
    cmd = `$(p7zip_jll.p7zip()) x -so $(abspath(file)) $name`
    checkbytes(read(cmd),name)
end

function getmat(root, name)
    # Support both a flat verified cache and the original nested archive paths.
    paths = [joinpath(root,name)]
    name == "SNLS80mV.mat" && push!(paths,joinpath(root,"SilverboxFiles",name))
    name == "dataBenchmark.mat" && push!(paths,joinpath(root,"CascadedTanksFiles",name))
    found = filter(isfile,paths)
    length(found)==1 || error("Expected exactly one $name in $root")
    matarrays(checkedfile(only(found),name))
end

