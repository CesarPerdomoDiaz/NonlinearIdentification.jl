# CC BY 4.0 flight observations. See ATTRIBUTION.md.
const TS = 0.1
const GUARD = 10
const REVISION = "d5a8c1b17fdeaa2ed817501f55ed636a4731ee63"
const CSVFILE = joinpath(@__DIR__, "reelout_01_55.csv")
const CSVHASH = "7c47b6294150a371a5214c81bbf4c062c0bb95fe03289b9b6211ac9c883279e5"
const FIELDS = split("time kite_heading kite_actual_steering airspeed_apparent_windspeed kite_actual_depower flight_phase pattern_section")
digest(file) = bytes2hex(open(sha256, file))
wrapped(a) = atan(sin(a), cos(a))

struct Episode
    cycle::Int
    segment::Int
    t::Vector{Float64}
    h::Vector{Float64}
    s::Vector{Float64}
    v::Vector{Float64}
    depower::Vector{Float64}
    section::Vector{Int}
    geometry::Vector{Float64}
end

function episode(c, n, rows)
    a = reduce(hcat, rows)
    all(isfinite, a[1:6,:]) || error("nonfinite data in cycle $c")
    all(x -> abs(x - TS) < 1e-5, diff(a[1,:])) || error("sampling gap in cycle $c")
    length(rows) > GUARD + 20 || error("insufficient warmup for all horizons")
    Episode(c, n, a[1,:], a[2,:], a[3,:] ./ 100, a[4,:], a[5,:],
            Int.(a[6,:]), a[7,:])
end

function development()
    digest(CSVFILE) == CSVHASH || error("modified flight extract")
    groups = [Vector{Float64}[] for _ in 1:55]
    open(CSVFILE) do io
        split(readline(io), ',') == ["cycle"; FIELDS] || error("unexpected extract fields")
        lastcycle = 1
        for line in eachline(io)
            r = split(line, ',')
            length(r) == 8 && r[7] == "pp-ro" || error("unexpected row")
            c = parse(Int, r[1])
            c in (lastcycle, lastcycle+1) || error("missing or reordered cycle")
            lastcycle = c
            push!(groups[c], [parse.(Float64, r[[2,3,4,5,6,8]]); NaN])
        end
    end
    records = [episode(c, 1, groups[c]) for c in 1:55]
    @assert sum(length(e.t) for e in records) == 50492
    @assert all(records[i].t[end] < records[i+1].t[1] for i in 1:54)
    return records
end

function trial(e; variant=:raw)
    # Rate at raw index 1 is unavailable. This slot is never used by any term
    # (largest output lag 2, first target 11), nor in any scoring calculation.
    rate = [0.0; wrapped.(diff(e.h)) ./ TS]
    if variant == :smooth
        # Causal two-sample mean, 50 ms extra delay. No samples cross a boundary.
        rate[3:end] .= (rate[2:end-1] .+ rate[3:end]) ./ 2
    end
    # A shift delays the realized steering by a further sample, never advances it.
    # The first row would lack s[-1], so timing sweeps use a common guard of 11.
    s = variant == :delayed_steering ? [e.s[1]; e.s[1:end-1]] : e.s
    return Experiment(rate, permutedims(hcat(s,e.v)), TS;
                      id="flight-$(e.cycle)-$(e.segment)", timestamps=e.t, atol=1e-5,
                      ynames=["heading_rate"], unames=["steering","speed"],
                      yunits=["rad/s"], uunits=["fraction","m/s"])
end

# Reconstruct the nose in North-East-Down axes independently of the heading channel.
# This check is possible only for the full files.
function geometry(east, north, height, pitch, yaw)
    a, b = atan(east, north), atan(height, hypot(east,north))
    x, y, z = cosd(pitch)*cosd(yaw), cosd(pitch)*sind(yaw), -sind(pitch)
    up = -sin(b)*(x*cos(a) + y*sin(a)) - cos(b)*z
    side = x*sin(a) - y*cos(a)
    return hypot(up,side) < 1e-10 ? NaN : atan(side,up)
end

# Read one exact, independently identified Git blob. Never glob a flight directory.
function rawcycle(dir, c, expected_sha)
    file = joinpath(dir, @sprintf("20191008_%04d.csv", c))
    bytes = read(file)
    oid = bytes2hex(sha1([codeunits("blob $(length(bytes))\0"); bytes]))
    oid == expected_sha || error("cycle $c differs from pinned blob (check CRLF conversion)")
    sha = bytes2hex(sha256(bytes))
    io = IOBuffer(bytes)
    header = split(replace(readline(io), '\ufeff'=>""), ',')
    names = split(readline(joinpath(@__DIR__, "source_fields.txt")), ',')
    length(header)==51 && sort(header)==sort(names) || error("source schema changed")
    field = Dict(n=>i for (i,n) in enumerate(header))
    required = [field[k] for k in [FIELDS[1:5]; "pattern_section"]]
    proj = [field[k] for k in split("kite_pos_east kite_pos_north kite_height kite_0_pitch kite_0_yaw")]
    previous = -Inf
    count, outside, invalid, gaps, discarded = 0, 0, 0, 0, 0
    records = Episode[]
    rows = Vector{Float64}[]
    function flushrows!()
        if length(rows) > GUARD + 20
            push!(records, episode(c, length(records)+1, rows))
        else
            discarded += length(rows)
        end
        empty!(rows)
    end
    number(s) = something(tryparse(Float64,s), NaN)
    for line in eachline(io)
        count += 1
        r = split(line, ',')
        length(r) == 51 || error("malformed source row $count in cycle $c")
        t = number(r[field["time"]])
        isfinite(t) && t > previous || error("non-monotone time in cycle $c at $count")
        if isfinite(previous) && abs(t - previous - TS) >= 1e-5
            gaps += 1
            flushrows!()
        end
        previous = t
        if r[field["flight_phase"]] != "pp-ro"
            outside += 1
            flushrows!()
            continue
        end
        values = number.(r[required])
        if !all(isfinite,values)
            invalid += 1
            flushrows!()
            continue
        end
        push!(rows, [values; geometry(number.(r[proj])...)])
    end
    flushrows!()
    isempty(records) && error("no sufficiently long pp-ro run in cycle $c")
    @assert sum(length(e.t) for e in records) + outside + invalid + discarded == count
    return records, (;cycle=c, blob=oid, sha256=sha, count, outside, invalid, gaps, discarded)
end

function nextcycles(dir, range; approved_digest=nothing)
    range in (56:65,66:87) || error("invalid split")
    if range == 66:87
        approved_digest isa AbstractString && occursin(r"^[0-9a-f]{64}$",approved_digest) ||
            error("final split is gated by a verified freeze")
    end
    records, checks = Episode[], NamedTuple[]
    ids = Dict{Int,String}()
    git = joinpath(dir,".git")
    if !ispath(git)
        if range == 56:65
            for line in eachline(joinpath(@__DIR__, "validation_blobs.csv"))
                c, oid = split(line,',')
                ids[parse(Int,c)] = oid
            end
        else
            # A local cache requires externally supplied metadata from the same
            # pinned revision. Never infer expected digests from the data itself.
            lines = readlines(joinpath(dir,"final_blobs.csv"))
            length(lines) == 23 && lines[1] == "revision,cycle,git_blob_sha1" ||
                error("invalid final blob manifest")
            for (c,line) in zip(range,lines[2:end])
                fields = split(line,',')
                length(fields) == 3 && fields[1]==REVISION && fields[2]==string(c) &&
                    occursin(r"^[0-9a-f]{40}$",fields[3]) ||
                    error("missing or inconsistent GitHub metadata for cycle $c")
                ids[c] = fields[3]
            end
        end
    end
    for c in range
        filename = @sprintf("20191008_%04d.csv",c)
        oid = ispath(git) ? readchomp(`git -C $dir rev-parse $(REVISION):$(filename)`) : ids[c]
        segments, check = rawcycle(dir,c,oid)
        append!(records,segments)
        push!(checks,check)
    end
    @assert all(records[i].t[end] < records[i+1].t[1] for i in 1:length(records)-1)
    records, checks
end
