using SHA, TOML

const SOURCES = TOML.parsefile(joinpath(@__DIR__, "sources.toml"))
const SYSTEMS = ("silverbox", "tanks", "wiener_hammerstein", "emps", "mirror")
const MATFILES = Dict("silverbox" => ["SNLS80mV.mat"], "tanks" => ["dataBenchmark.mat"],
    "wiener_hammerstein" => ["WienerHammerBenchMark.mat"],
    "emps" => ["DATA_EMPS.mat", "DATA_EMPS_PULSES.mat"])
const AMPS = ("100mV","200mV","300mV")
filenames(s) = s == "mirror" ? sort(filter(n -> endswith(n,".npy"),collect(keys(SOURCES)))) : MATFILES[s]
filedigest(path) = open(io -> bytes2hex(sha256(io)), path)
dataset_digest(s) = bytes2hex(sha256(join([n * " " * SOURCES[n]["sha256"] for n in filenames(s)], "\n")))

function checkbytes(data, name)
    meta = SOURCES[name]
    length(data) == meta["bytes"] && bytes2hex(sha256(data)) == meta["sha256"] ||
        error("Size or SHA-256 mismatch for $name. Check the pinned version and Git LFS.")
    data
end

function checkedfile(path, name)
    isfile(path) || error("Missing $name in $(dirname(path)). Run benchmarks/fetch.jl or use a verified local cache.")
    filesize(path) == SOURCES[name]["bytes"] || error("Wrong size for $name")
    checkbytes(read(path), name)
end

