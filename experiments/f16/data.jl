# Read the recordings of the F-16 ground vibration test from the archive of the provider.
# The test recordings stay closed until `choice.toml` exists, see PROTOCOL.md.
using NonlinearIdentification
using SHA: sha256
import Zlib_jll, p7zip_jll

const ARCHIVE = "F16GVT_Files.zip"
const FOLDER = "F16GVT_Files/BenchmarkData"
const TRAIN = [["F16Data_FullMSine_Level$l" for l in (1, 3, 5, 7)]; ["F16Data_SineSw_Level$l" for l in (1, 3, 5, 7)]]
const TEST = [["F16Data_FullMSine_Level$(l)_Validation" for l in (2, 4, 6)]; ["F16Data_SineSw_Level$(l)_Validation" for l in (2, 4, 6)]]

# One element of a MATLAB 5 file: its type and its bytes.
function element(io)
    tag = read(io, UInt32)
    small = Int(tag >> 16)
    small != 0 && return Int(tag & 0xffff), read(io, 4)[1:small]
    n = Int(read(io, UInt32))
    bytes = read(io, n)
    length(bytes) == n || error("the MAT file is cut off")
    tag == 15 || skip(io, mod(-n, 8))
    return Int(tag), bytes
end

function inflate(bytes)
    size = max(8 * length(bytes), 1_000_000)
    while size < 200_000_000
        out, n = Vector{UInt8}(undef, size), Ref{Culong}(size)
        code = ccall((:uncompress, Zlib_jll.libz), Cint, (Ptr{UInt8}, Ref{Culong}, Ptr{UInt8}, Culong), out, n, bytes, length(bytes))
        code == 0 && return resize!(out, Int(n[]))
        code == -5 || error("the MAT file cannot be unpacked")     # -5: the output needs more room
        size *= 2
    end
    error("a matrix of the MAT file is too large")
end

const NUMBERS = Dict(1 => Int8, 2 => UInt8, 3 => Int16, 4 => UInt16, 5 => Int32, 6 => UInt32, 7 => Float32, 9 => Float64, 12 => Int64, 13 => UInt64)

# All plain numeric matrices of a MATLAB 5 file.
function matfile(bytes)
    bytes[127:128] == b"IM" || error("expected a little-endian MATLAB 5 file")
    io, out = IOBuffer(bytes), Dict{String, Matrix{Float64}}()
    seek(io, 128)
    while !eof(io)
        tag, body = element(io)
        tag == 15 && ((tag, body) = element(IOBuffer(inflate(body))))
        tag == 14 || continue
        part = IOBuffer(body)
        class = element(part)[2][1]
        shape = Int.(reinterpret(Int32, element(part)[2]))
        name = String(element(part)[2])
        6 <= class <= 15 && length(shape) == 2 || continue
        kind, values = element(part)
        out[name] = reshape(Float64.(reinterpret(NUMBERS[kind], values)), shape...)
    end
    return out
end

"""One recording: the force in N as input, the acceleration at the shaker as output, as in the official loader."""
function recording(folder, name)
    name in TRAIN || name in TEST && isfile(joinpath(@__DIR__, "choice.toml")) ||
        error("$name stays closed until the choice is written down")
    raw = read(`$(p7zip_jll.p7zip()) x -so $(joinpath(folder, ARCHIVE)) $FOLDER/$name.mat`)
    d = matfile(raw)
    return Experiment(
        d["Acceleration"][1, :], vec(d["Force"]), 1 / only(d["Fs"]); id = replace(name, "F16Data_" => ""),
        ynames = "acceleration", unames = "force", uunits = "N"
    )
end
