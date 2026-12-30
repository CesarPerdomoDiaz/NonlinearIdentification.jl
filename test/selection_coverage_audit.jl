module SelectionCoverageAudit
using Test, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","joint_visit_bands.jl"))
const J = JointVisitBands
const NI = NonlinearIdentification

# Four types. A type has one nonzero reading in two visits, five ticks
# and two channels. Both leads see the SAME reading at a shared target.
# An independent rule may use the visit and origin, never the future type.
const spikes = ((1,3,1,1),(1,5,2,3),(2,3,2,1),(2,5,1,3))
const rules = [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4),(1,),(2,),(3,),(4,)]
scale(h,j) = (h==1 ? 1 : 2) * (j==1 ? 1//1 : 1//5)

function joint_score(M,i)
    truth = zeros(Rational{Int},2,5,2)
    v,t,j,_ = spikes[i]
    truth[v,t,j] = scale(1,j)
    exact,displayed = 0//1,0.
    for visit in 1:2, h in (1,3), o in 2:5-h, output in 1:2
        s = scale(h,output)
        y = truth[visit,o+h,output]
        active = any(k -> spikes[k]==(visit,o+h,output,h),M)
        x = active ? -(h==1 ? 1//2 : 1//1)*s : 0//1
        exact = max(exact,abs(x-y)/s)
        # Compare with the example's inverse of its displayed interval.
        r = J.required(Float64(x),Float64(y),Float64(s))
        displayed = max(displayed,r)
    end
    exact,displayed
end

@testset "Freeze before ranking a joint score" begin
    @test J.LEADS == (1,3) && J.HISTORY == 2 && J.LEVEL == 3//4
    @test all(J.SCALES[k][j] == Float64(scale(h,j))
              for (k,h) in enumerate(J.LEADS) for j in 1:2)
    scores = [joint_score(M,i) for M in rules,i in 1:4]
    S = first.(scores)
    @test S == [i in M ? 3//2 : 1//1 for M in rules,i in 1:4]
    @test last.(scores) == Float64.(S)
    k = NI._run_rank(3//4,3)
    @test k == 3
    units = 1:4
    panels = collect(Iterators.product(units,units,units))
    fixed = zeros(Int,length(rules))
    chosen = Int[]
    adaptive = switched = issued = issued_miss = shifted = 0
    distinct = frozen_distinct = two_distinct = all_distinct = 0
    for C in panels
        radii = [sort([S[m,i] for i in C])[k] for m in eachindex(rules)]
        # First minimum, with pairs listed before singletons.
        w = argmin(radii)
        push!(chosen,w)
        # Alternate failure rule. A type in M prevents service. Switch
        # to the first model that could issue on all calibration units.
        available = findfirst(M -> all(i -> !(i in M),C),rules)
        @test available == w
        # A separate, fixed rule with informative censoring. Only the
        # first two types lose their observations, with an infinite upper score.
        upper = sort([i<=2 ? Inf : Float64(S[1,i]) for i in C])[k]
        for t in units
            hits = S[:,t] .<= radii
            fixed .+= hits
            adaptive += hits[w]
            switched += !(t in rules[available])
            issued += isfinite(upper)
            issued_miss += isfinite(upper) && S[1,t]>upper
            # Type is also an observed input category. Changing its
            # frequency alone can violate score exchangeability.
            t==1 && (shifted += hits[7])
            if allunique((C...,t))
                distinct += 1
                frozen_distinct += hits[7]
                two_distinct += hits[radii[7]<=radii[8] ? 7 : 8]
                all_distinct += hits[w]
            end
        end
    end
    @test length(panels)==64
    @test fixed == [fill(240,6);fill(229,4)]
    @test count(<=(6),chosen)==40
    @test adaptive == switched == 152
    @test adaptive//256 == 19//32 < J.LEVEL
    # Cartesian product with an independent panel for final calibration.
    # Each pilot choice indexes its full fixed-rule hit count.
    fresh = sum(fixed[w] for w in chosen)//(64*256)
    @test fresh == 1887//2048 > J.LEVEL
    @test (issued,issued_miss,issued-issued_miss) == (32,16,16)
    @test issued_miss//256 == 1//16 <= 1-J.LEVEL
    @test (issued-issued_miss)//issued == 1//2 < J.LEVEL
    @test shifted//64 == 37//64 < J.LEVEL
    @test (distinct,frozen_distinct,two_distinct,all_distinct)==(24,18,12,0)
end

@testset "Rank comparisons honor the stored floating precision" begin
    rank = NI._run_rank
    @test rank(0.9,9) == 9
    @test rank(nextfloat(0.8),9) == 9
    @test rank(4//5,9) == 8
    @test_throws ArgumentError rank(nextfloat(0.9),9)
    levels = (BigFloat(7//10,RoundNearest;precision=160),
              BigFloat(66666668//100000000,RoundNearest;precision=160))
    # At two significant bits the nearest values to 4/5 and 5/7
    # are both 3/4. Rounding the numerator and denominator first fails.
    low = BigFloat(0.75,RoundNearest;precision=2)
    for bits in (2,24,160), mode in (RoundNearest,RoundUp,RoundDown)
        setprecision(BigFloat,bits) do
            setrounding(BigFloat,mode) do
                @test all(level -> rank(level,5)==5,levels)
                @test_throws ArgumentError rank(first(levels),2)
                @test rank(low,6)==5
                @test NI._run_fraction(4//5,low)==low
                @test NI._run_fraction(5//7,low)==low
                @test precision(BigFloat)==bits && rounding(BigFloat)==mode
            end
        end
    end
end

# Only hand-declared channel shapes, coefficients and calibration-role
# input logs. No fitting, fixture, assessment, or outcome replay.
function packet_case()
    roles = (:development,:development,:calibration,:calibration,:calibration,:assessment)
    slots = [(;role,unit="u$i",ids=("u$i-x","u$i-y"),starts=(0.,2.)) for (i,role) in enumerate(roles)]
    p = J.Plan(slots;samples=5,period=J.TS)
    s = first(filter(a -> a.role===:calibration,p.slots))
    meta = Experiment(zeros(2,5),zeros(2,5),J.TS;ynames=J.OUTPUTS,unames=J.LAYOUT.inputs,
                      yunits=J.UNITS,uunits=J.LAYOUT.input_units)
    function law(h)
        # At either lead, pressure equals the inlet at the origin.
        m = fitted(NARX([U(h,2)];warmup=h+1),meta,[[1.],[0.]])
        (model=DirectModel(m,h),limit=J.LIMIT)
    end
    dev = (plan=p,selections=map(law,J.LEADS))
    time = [0.,0.25,0.5,0.75,1.]
    packets = (;s.id,tick=collect(1:5),ready=copy(time),value=[1.,9.,8.,3.,1.])
    r = (;s.role,s.unit,s.visit,s.id,period=J.TS,layout=J.LAYOUT,time,drive=ones(5),
         packets,dispatch=trues(2,5),partial=true,y=fill(missing,2,5))
    dev,s,r
end
function keep_ticks(r,idx)
    q = r.packets
    merge(r,(packets=(;q.id,tick=q.tick[idx],ready=q.ready[idx],value=q.value[idx]),))
end
log_for(dev,r) = first(J.inventory(dev.plan,:calibration,[r])).visits[1].log

@testset "Incomplete packet evidence cannot establish a miss" begin
    dev,s,r = packet_case()
    complete = J.inputs(dev.plan,s,J.delivered(r,2);live=true)
    cut = keep_ticks(r,[1,3,4,5])
    ordinary = log_for(dev,merge(cut,(partial=false,)))
    censored = log_for(dev,cut)
    for k in 1:2
        real = first(J.cells(dev,s,complete,k,2,0.5))
        held = first(J.cells(dev,s,ordinary,k,2,0.5))
        unknown = first(J.cells(dev,s,censored,k,2,0.5))
        @test real.center==9. && real.lower <= 9. <= real.upper
        @test held.center==1. && held.upper < 9.
        @test unknown.status===:unknown && unknown.reason===:input_log_incomplete
        @test ismissing(unknown.center) && ismissing(unknown.upper)
    end
    @test J.point(dev,censored,1,3).status===:unknown
    @test J.point(dev,censored,1,4).status===:ok
    absent = keep_ticks(r,[3,4,5])
    @test J.point(dev,log_for(dev,absent),1,2).status===:unknown
    @test J.point(dev,log_for(dev,merge(absent,(partial=false,))),1,2).status===:failed
    off = deepcopy(cut)
    off.dispatch[1,2] = false
    @test J.point(dev,log_for(dev,off),1,2).reason===:suppressed
    mask = Union{Float64,Missing}[1.,missing,1.,1.,1.]
    drive = merge(r,(drive=mask,))
    packet = merge(r,(packets=merge(r.packets,(value=mask,)),))
    for log in (drive,packet)
        @test J.point(dev,log_for(dev,log),1,2).status===:unknown
        @test J.point(dev,log_for(dev,merge(log,(partial=false,))),1,2).status===:failed
    end

    # Enumerate retained packet subsets and all possible completions.
    # An unrecorded packet could arrive at its own tick or be absent.
    # Distinct readings make changes to the chosen input observable.
    bits(mask,i) = !iszero(mask & (1 << (i-1)))
    for ready in (r.time,[0.,0.5,0.5,1.25,1.])
        full = merge(r,(packets=merge(r.packets,(;ready)),))
        for kept in 0:31
            cutlog = keep_ticks(full,[i for i in 1:5 if bits(kept,i)])
            a = log_for(dev,cutlog)
            for i in 1:5
                possibilities = Set{Int}()
                for extra in 0:31
                    iszero(kept & extra) || continue
                    latest = 0
                    for t in 1:i
                        if (bits(kept,t) && ready[t]<=r.time[i]) || bits(extra,t)
                            latest = t
                        end
                    end
                    good = latest>0 && r.time[i]-r.time[latest]<=J.AGE
                    push!(possibilities,good ? latest : 0)
                end
                @test a.unknown_inlet[i] == (length(possibilities)>1)
            end
        end
    end
end
end # module
