# See docs/cluster_check.md and the separate Node.js reference.
if !isdefined(@__MODULE__, :CalibrationReplay)
    include("run_calibration_replay.jl")
end

module ClusterCheck
using NonlinearIdentification
import ..CalibrationReplay as CR

function pair(s,i,gain=0.6 + 0.4*(CR.draw!(s)-0.5))
    [first(CR.sample!(s,string(i,"-",v),gain)) for v in 1:2]
end

function panel(s)
    units = [pair(s,i) for i in 1:26]
    flags = [CR.draw!(s)<0.05 for _ in 1:20]
    dev,cal,fresh = reduce(vcat,units[1:6]),reduce(vcat,units[7:25]),units[26]
    specs = (affine=NARX([constant(),U(1)]),quadratic=NARX([constant(),U(1),U(1)^2]))
    tu = repeat(1:6;inner=2)
    opts = (;horizon=2,margin=0.001,limit=3.)
    grouped = (;training_units=tu,calibration_units=repeat(7:25;inner=2),visits=2)
    clean = calibrate_runs(specs,dev,cal;opts...,grouped...)
    naive = calibrate_runs(specs,dev,cal;opts...,groups=tu)
    @assert clean.rank == 18 && naive.rank == 36
    @assert clean.selection.chosen == naive.selection.chosen
    a = assess_unit(clean,fresh;unit=26)
    b = assess_run.(Ref(naive),fresh)
    @assert !a.failed && !any(x -> x.failed,b)
    @assert a.score ≈ maximum(x -> x.score,b)

    # Only now corrupt the inputs. Verify the last origin even on panels
    # where no finite interval will be issued for the assessment unit.
    for j in findall(flags), d in units[j+6]
        d.u[1,36] = 1000.
        p = forecast(clean.selection.model,d;origin=36,limit=opts.limit)
        @assert p.status !== :ok
    end
    failures = count(flags[1:19])
    fault = try
        calibrate_runs(specs,dev,cal;opts...,grouped...)
    catch err
        err isa ArgumentError && err.msg == "cannot issue finite widths at this rank" &&
            failures >= 2 || rethrow()
        nothing
    end
    issued = !isnothing(fault)
    @assert issued == (failures < 2)
    if issued
        @assert clean.selection.chosen == fault.selection.chosen
        @assert isinf.(fault.scores) == flags[1:19]
        c = assess_unit(fault,fresh;unit=26)
        @assert c.failed == flags[20]
    end
    (;linear=clean.selection.chosen===:affine,issued,failed=flags[20],
      hits=(a.covered,all(x -> x.covered,b),issued && c.covered),
      widths=(clean.radius,naive.radius,issued ? fault.radius : Inf),
      peak=a.score,loss=[d.loss for d in clean.selection.summary])
end

function replay()
    s = Ref(UInt32(418122))
    results = [panel(s) for _ in 1:1024]
    firstpanel = first(results)
    @assert maximum(abs,firstpanel.loss-[0.1247975542387219,0.12360515179316478]) < 1e-10
    @assert abs(firstpanel.peak-0.21045168186311786) < 1e-10
    @assert maximum(abs,collect(firstpanel.widths)-[0.31085656121485705,
        0.30870032512950674,0.32523008830595024]) < 1e-10
    linear = count(r -> r.linear,results)
    issued = filter(r -> r.issued,results)
    failed = count(r -> r.failed,results)
    failed_issued = count(r -> r.failed,issued)
    hits = [count(r -> r.hits[j],results) for j in 1:3]
    coverage = [CR.summary([r.hits[j] for r in results]) for j in 1:3]
    conditional = CR.summary([r.hits[3] for r in issued])
    issuance = CR.summary([r.issued for r in results])
    halfwidth = [CR.summary([r.widths[j] for r in results if isfinite(r.widths[j])]) for j in 1:3]
    @assert abs(coverage[1].mean-0.9) <= 4sqrt(0.09/length(results))
    @assert (linear,length(issued),failed,failed_issued) == (213,754,59,40)
    @assert hits == [912,896,657]
    @assert maximum(abs,[x.mean for x in halfwidth]-
        [0.3263976845251042,0.3175627313097289,0.33713470596440165]) < 1e-10
    (;panels=length(results),linear,issued=length(issued),failed,failed_issued,hits,
      coverage,conditional,issuance,halfwidth)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(ClusterCheck.replay())
end
