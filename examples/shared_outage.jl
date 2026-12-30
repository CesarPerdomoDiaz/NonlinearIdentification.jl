# A fixed-roster wrapper for this experiment. See docs/shared_outage.md.
if !isdefined(@__MODULE__, :ClusterCheck)
    include("cluster_check.jl")
end

module SharedOutage
using NonlinearIdentification
import ..ClusterCheck
import ..CalibrationReplay as CR

const ARMS = (:independent, :common, :batches, :shift)
const ROSTER = [string(i,"-",v) for i in 7:26 for v in 1:2]
function masks(flags::AbstractVector{Bool})
    length(flags) == 20 || throw(DimensionMismatch("expected twenty outage flags"))
    (copy(flags), fill(first(flags),20), [fill(first(flags),19); last(flags)],
     [falses(19); last(flags)])
end

# Use record IDs, so removal of a visit or an entire unit cannot shift the
# identities of later rows. Check both roles even if calibration is incomplete.
function inventory(observed)
    rows = Dict(d.id => d for d in observed)
    length(rows) == length(observed) || throw(ArgumentError("duplicate visit"))
    all(in(ROSTER),keys(rows)) || throw(ArgumentError("unexpected visit"))
    cal = [rows[id] for id in ROSTER[1:38] if haskey(rows,id)]
    fresh = [rows[id] for id in ROSTER[39:40] if haskey(rows,id)]
    (;cal,fresh,issued=length(cal)==38,incomplete=length(fresh)!=2)
end

# These simulations assign unit labels positionally. Verify the complete
# input order before masking could hide a swap or a missing visit.
const DEVELOPMENT = [string(i,"-",v) for i in 1:6 for v in 1:2]
function checkroles(dev,cal,fresh)
    for (records,expected) in ((dev,DEVELOPMENT),(cal,ROSTER[1:38]),(fresh,ROSTER[39:40]))
        [d.id for d in records] == expected ||
            throw(ArgumentError("visits must match the ordered unit roster"))
    end
    nothing
end

function fitband(dev,cal)
    specs = (affine=NARX([constant(),U(1)]),quadratic=NARX([constant(),U(1),U(1)^2]))
    band = calibrate_runs(specs,dev,cal;horizon=2,margin=0.001,
        limit=3.,training_units=repeat(1:6;inner=2),
        calibration_units=repeat(7:25;inner=2),visits=2)
    @assert band.rank == 18 && all(isfinite,band.scores)
    band
end

function panel(s)
    units = [ClusterCheck.pair(s,i) for i in 1:26]
    dev = reduce(vcat,units[1:6])
    checkroles(dev,reduce(vcat,units[7:25]),units[26])
    observations = map(masks([CR.draw!(s)<0.05 for _ in 1:20])) do flags
        inventory([d for (i,pair) in enumerate(units[7:end]) for (v,d) in enumerate(pair)
                   if v==1 || !flags[i]])
    end
    # The shift arm always has all calibration visits. Every other issued arm
    # uses these very same records. Neither fit nor rank uses assessment rows.
    band = fitband(dev,observations[4].cal)
    arms = map(observations) do a
        hit = false
        if a.issued && !a.incomplete
            actual = assess_unit(band,a.fresh;unit=26)
            @assert !actual.failed
            hit = actual.covered
        end
        (;a.issued,a.incomplete,hit)
    end
    (;arms,width=band.radius,linear=band.selection.chosen===:affine)
end

function replay()
    s = Ref(UInt32(418123))
    rows = [panel(s) for _ in 1:1024]
    linear = count(r->r.linear,rows)
    q = 0.95
    pr_issue = (q^19,q,q,1.)
    pr_hit = (0.9q^20,0.9q,0.9q^2,0.9q)
    results = map(1:4) do i
        issued = [r.arms[i].issued for r in rows]
        incomplete = [r.arms[i].incomplete for r in rows]
        hits = [r.arms[i].hit for r in rows]
        for (x,p) in ((issued,pr_issue[i]),(hits,pr_hit[i]))
            @assert abs(count(x)/length(x)-p) <= 4sqrt(p*(1-p)/length(x))
        end
        (;arm=ARMS[i], issued=count(issued), incomplete=count(incomplete),
          issued_incomplete=count(issued .& incomplete), hits=count(hits),
          issuance=CR.summary(issued),coverage=CR.summary(hits),
          conditional=CR.summary(hits[issued]),halfwidth=CR.summary([r.width for r in rows[issued]]))
    end
    # Frozen results from the independent cell-mean reference.
    @assert linear == 209
    @assert [a.issued for a in results] == [391,974,974,1024]
    @assert [a.incomplete for a in results] == [45,50,45,45]
    @assert [a.issued_incomplete for a in results] == [12,0,41,45]
    @assert [a.hits for a in results] == [345,869,831,873]
    widths = [0.3276129220037611,0.32628457329028204,0.32628457329028204,0.32644727165157766]
    @assert maximum(abs,[a.halfwidth.mean for a in results]-widths) < 1e-10
    (;linear,quadratic=length(rows)-linear,results)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(SharedOutage.replay())
end
