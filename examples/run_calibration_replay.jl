# Cross-check the balanced-design reference in run_calibration_reference.js.
module CalibrationReplay
using NonlinearIdentification

function draw!(s)
    x = s[]
    x = xor(x,x << 13)
    x = xor(x,x >> 17)
    x = xor(x,x << 5)
    s[] = x
    Float64(x)/4294967296
end

function sample!(s,id,gain=0.6+0.4*(draw!(s)-0.5))
    u = repeat([-1.,0.,1.],12)
    for i in 36:-1:2
        j = 1+floor(Int,i*draw!(s))
        u[i],u[j] = u[j],u[i]
    end
    # Two-step protocol from docs/run_calibration_check.md. The scalar
    # oracle supplies only the 36 aligned pairs (u[t],y[t+2]).
    y = zeros(38)
    e = 0.
    for i in eachindex(u)
        e = 0.8*e + 0.12*(draw!(s)-0.5)
        y[i+2] = gain*u[i]+0.035*u[i]^2+e
    end
    Experiment(y,[u;0.;0.],1.;id),gain
end

function summary(values)
    n = length(values)
    mean = sum(values)/n
    se = n == 1 ? missing : sqrt(sum(x -> abs2(x-mean),values)/(n*(n-1)))
    (;mean,se)
end

function replay(panels=2048)
    panels isa Integer && !(panels isa Bool) && panels > 0 ||
        throw(ArgumentError("panels must be a positive integer"))
    s = Ref(UInt32(418121))
    candidates = (affine=NARX([constant(),U(1)]),
                  quadratic=NARX([constant(),U(1),U(1)^2]))
    covered = zeros(Int,3,panels)
    widths = zeros(3,panels)
    linear = 0
    for i in 1:panels
        dev = [first(sample!(s,k)) for k in 1:6]
        records = [sample!(s,k) for k in 7:25]
        fresh = first(sample!(s,26))
        # Deliberate negative control. Labels conceal a shared gain.
        shared = [first(records[1]); [first(sample!(s,k,last(records[1]))) for k in 27:44]]
        clean = calibrate_runs(candidates,dev,first.(records); horizon=2,margin=0.001)
        reused = calibrate_runs(candidates,dev,shared; horizon=2,margin=0.001)
        @assert clean.rank == reused.rank == 18
        @assert reused.selection.chosen == clean.selection.chosen
        linear += clean.selection.chosen === :affine
        shifted = deepcopy(fresh)
        shifted.y[1,3:end] .+= 0.45 .* fresh.u[1,1:end-2]
        scores = (assess_run(clean,fresh),assess_run(clean,shifted),assess_run(reused,fresh))
        @assert !any(x -> x.failed,scores)
        covered[:,i] .= map(x -> x.covered,scores)
        widths[:,i] .= (only(clean.widths),only(clean.widths),only(reused.widths))
        if i == 1
            @assert clean.selection.chosen === :quadratic
            actual = [clean.selection.summary[1].loss,clean.selection.summary[2].loss,
                      clean.radius,reused.radius,scores[1].score,scores[2].score]
            expected = [0.13830291227715574,0.1371042846614303,0.2880013479177129,
                        0.16443288670488526,0.21289508961730602,0.459084197139081]
            @assert maximum(abs,actual-expected) < 1e-10
            # Check all three predicted cell means and actual target indices.
            cells = [-0.5506364888844536,-0.006173915452029539,0.6179578868667158]
            for t in 1:36
                p = run_interval(clean,fresh;origin=t)
                @assert p.target == t+2 && p.status === :ok
                @assert abs(only(p.values)-cells[Int(fresh.u[1,t])+2]) < 1e-10
            end
        end
    end
    hits = vec(sum(covered;dims=2))
    coverage = summary.(eachrow(covered))
    halfwidth = summary.(eachrow(widths))
    paired = [summary(row .- covered[1,:]) for row in eachrow(covered)]
    if panels == 2048
        @assert linear == 598 && hits == [1837,56,1342]
        @assert abs(coverage[1].mean-0.9) <= 4sqrt(0.9*0.1/panels)
        # Aggregate parity with the independent Node reference. Paired
        # errors depend on the joint hit pattern across the three scenarios.
        expected_widths = [0.3133118401307728,0.3133118401307728,0.2503005472173418]
        expected_se = [0.,0.007998308219518399,0.010096537721647482]
        @assert maximum(abs,[x.mean for x in halfwidth]-expected_widths) < 1e-10
        @assert maximum(abs,[x.se for x in paired]-expected_se) < 1e-10
    end
    (;panels,linear,quadratic=panels-linear,hits,coverage,halfwidth,paired)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(CalibrationReplay.replay())
end
