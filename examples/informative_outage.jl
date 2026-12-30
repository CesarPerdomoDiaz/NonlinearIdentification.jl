# Synthetic paired study. See docs/paired_studies.md for the estimands.
if !isdefined(@__MODULE__, :SharedOutage)
    include("shared_outage.jl")
end
module InformativeOutage
using NonlinearIdentification
import ..SharedOutage as SO
import ..ClusterCheck
import ..CalibrationReplay as CR

function policy(issued,incomplete,covered,radius)
    hit = issued && !incomplete && covered
    latent = issued && incomplete && covered
    (;issued,incomplete,hit,latent,radius=issued ? radius : Inf)
end

function panel(s)
    dev = reduce(vcat,[ClusterCheck.pair(s,i) for i in 1:6])
    loss = falses(20)
    roster = map(1:20) do i
        g = 0.6 + 0.4*(CR.draw!(s)-0.5)
        loss[i] = abs(g-0.6)>0.19
        ClusterCheck.pair(s,i+6,g)
    end
    random = [CR.draw!(s)<0.05 for _ in 1:20]
    masks = (falses(20),random,loss,[loss[1:19];false])
    # Compute potential scores once. Selection sees development only.
    # An unobserved calibration visit invalidates its whole unit's score.
    cal = reduce(vcat,roster[1:19])
    SO.checkroles(dev,cal,roster[20])
    band = SO.fitband(dev,cal)
    @assert band.score_units == string.(7:25)
    fresh = assess_unit(band,roster[20];unit=26)
    @assert !fresh.failed
    arms = map(masks) do flag
        observed = SO.inventory([d for (i,pair) in enumerate(roster) for (j,d) in enumerate(pair)
                                 if j==1 || !flag[i]])
        scores = ifelse.(flag[1:19],Inf,band.scores)
        radius = sort(scores)[band.rank]
        ok = isfinite(radius)
        @assert ok == (count(flag[1:19])<=1)
        @assert observed.issued == all(isfinite,scores)
        @assert observed.incomplete == flag[20]
        covered = fresh.score <= radius
        @assert covered == (count(x->x<fresh.score,scores)<band.rank)
        a = policy(observed.issued,observed.incomplete,covered,radius)
        b = policy(ok,observed.incomplete,covered,radius)
        @assert !a.issued || (b.issued && a.hit==b.hit && a.radius==band.radius)
        (a,b)
    end
    (;arms,linear=band.selection.chosen===:affine)
end

function replay()
    s = Ref(UInt32(418124))
    rows = [panel(s) for _ in 1:2048]
    linear = count(r->r.linear,rows)
    @assert linear == 439
    # Issued, incomplete, issued incomplete, operational hits, latent hits.
    expected = [2048 0 0 1860 0; 2048 0 0 1860 0; 778 113 39 676 31; 1551 113 84 1371 73;
                764 114 44 647 24; 1538 114 90 1345 55; 764 0 0 671 0; 1538 0 0 1400 0]
    widths = [0.3271207063120776,0.3271207063120776,0.3288118312291802,0.3392729861279266,
              0.319790660786172,0.330510806572934,0.319790660786172,0.330510806572934]
    results = map(1:4) do i
        arms = [r.arms[i] for r in rows]
        policies = map(1:2) do j
            x = [a[j] for a in arms]
            issued = [r.issued for r in x]
            incomplete = [r.incomplete for r in x]
            hits = [r.hit for r in x]
            counts = [count(issued),count(incomplete),count(issued .& incomplete),count(hits),count(r->r.latent,x)]
            width = CR.summary([r.radius for r in x if r.issued])
            k = 2*(i-1)+j
            @assert counts == expected[k,:]
            @assert isfinite(width.mean) && abs(width.mean-widths[k]) < 1e-10
            (;counts,width,issuance=CR.summary(issued),operational=CR.summary(hits),conditional=CR.summary(hits[issued]))
        end
        (;strict=policies[1],conservative=policies[2],
          extra_hits=CR.summary([b.hit-a.hit for (a,b) in arms]),
          extra_issued=CR.summary([b.issued-a.issued for (a,b) in arms]))
    end
    (;linear,quadratic=length(rows)-linear,results)
end
end
if abspath(PROGRAM_FILE)==@__FILE__
    println(InformativeOutage.replay())
end
