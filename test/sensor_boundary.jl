using Test
if !isdefined(@__MODULE__, :SensorBoundary)
    include(joinpath(@__DIR__,"..","examples","sensor_boundary.jl"))
end
if !isdefined(@__MODULE__, :WeightedAblation)
    include(joinpath(@__DIR__,"..","examples","weighted_ablation.jl"))
end

@testset "Sensor variance boundary (development only)" begin
    S = SensorBoundary
    B,W = S.B,S.W
    @test S.fixture()
    @test_throws ArgumentError S.main(["--other"])
    @test_throws ArgumentError S.main(["--replay","extra"])
    @test S.check_table(S.EXPECTED)===S.EXPECTED
    @test S.P.CELLS[5]==(:step,:both,true) && S.P.CELLS[7]==(:step,:reference,true)
    @test S.CELLS==(5,7) && S.ARMS==(:K,:R,:B,:C,:BC)
    @test B.ORIGINS==[b+t+1 for b in 0:1500:4500 for t in 83:1498]

    @testset "Every origin, candidate floor and reset" begin
        # The second block has one residual of 10 and 299 of 1.
        residual = [t==299 ? 10. : t<299 ? 2. : 1. for _ in 1:4 for t in 83:1498]
        known = W.weights(:both)
        w = S.weights(residual,known)
        clock = zeros(6000,5)
        clock[B.ORIGINS,:] .= w
        expected = zeros(6000,5)
        for i in 1:6000
            t = mod(i-1,1500)
            83<=t<=1498 || continue
            k = inv(t<299 ? .0612 : t==299 ? .05256 : .000612)
            raw = t<299 ? .25 : t<=598 ? 300/399 : 1.
            b = t==299 ? .25 : raw
            c = 300<=t<=598 ? 1. : raw
            expected[i,:] .= (k,raw,b,c,t==299 ? b : c)
        end
        @test all(isapprox.(clock,expected;rtol=2e-15,atol=0.))
        @test count(w[:,3] .!= w[:,2])==4
        @test count(w[:,4] .!= w[:,2])==4*299
        @test count(w[:,5] .!= w[:,2])==4*300
        @test all(isapprox.(W.weights(:reference),inv(.0612);rtol=2e-15))

        residual .= 0
        residual[217] = 2.
        w = S.weights(residual,known)
        @test w[:,1]==known
        @test w[217,2] ≈ 75. && w[217,4]==w[217,2]
        @test w[217,3] ≈ 3540000. && w[217,5]==w[217,3]
        @test all(isapprox.(w[218:516,4:5],3540000.;atol=1e-8,rtol=0.))
        @test all(==(1.),w[1417:end,2:5])
        @test_throws DimensionMismatch S.weights(residual[2:end],known)
        @test_throws ArgumentError S.weights(fill(NaN,5664),known)
        @test_throws ErrorException S.weights(residual,zeros(5664))
        @test_throws ErrorException S.weights(fill(floatmax(Float64),5664),known)
    end

    @testset "Fixed assignments, signed scores and scalar reconstruction" begin
        # Original scalar Node pilot on development draws only. The Julia
        # replay uses a separate QR fit, not these rounded reference values.
        beta = S.calibrate()
        reference = [(8.550807452433196e-6,.004183245628333876,.19295373013100633),
                     (.002167717516005355,.004302071371306805,.18830827236436468)]
        @test all(maximum(abs,beta[j] .- reference[j]) < 1e-12 for j in 1:2)
        base,noise = B.sample(Ref(UInt64(S.PILOT)))
        r = S.held(base)
        for w in B.WINDOWS
            @test r[w][1:60] == base[w][1:60]
            for (lo,hi,width) in ((61,300,12),(301,1500,15))
                @test r[w][lo:hi]==repeat(base[w][lo:width:hi];inner=width)
            end
        end
        for j in 0:19
            p = B.SHIFTS[j+1]
            @test p[1:60]==1:60
            @test p[61:300]==circshift(collect(61:300),12j)
            @test all(p[t:t+299]==circshift(collect(t:t+299),15j) for t in 301:300:1201)
        end
        values = S.panel(base,noise,beta)
        @test_throws DimensionMismatch S.panel(base[1:end-1],noise,beta)
        # Only the first draw of each post-prefix dwell is assigned.
        other = copy(base)
        for w in B.WINDOWS, t in 60:1499
            mod(t,t<300 ? 12 : 15)==0 || (other[first(w)+t] += 10.)
        end
        @test S.panel(other,noise,beta)==values
        for (i,schedule) in enumerate((:both,:reference))
            data = B.record(r,noise,schedule,true,.75)
            known = W.weights(schedule)
            Z = W.projections(r,true,.75,beta[i])
            scores = values[i]
            original = WeightedAblation.scores(Z,data,known) # no assessment
            @test scores[:,1:2,1] ≈ original[:,[1,3]] atol=1e-10
            @test scores[:,1:2,2] ≈ original[:,[5,7]] atol=1e-10
            v,u = S.scalar_record(base,noise,i==1)
            @test maximum(abs,u-data.u)<1e-12 && maximum(abs,v-data.e)<1e-12
            for k in 1:2
                e,w = S.scalar_weights(v,u,i==1,.2*(k-1))
                @test maximum(abs,e[B.ORIGINS]-data.E[:,k])<1e-12
                @test all(isapprox.(w[B.ORIGINS,:],S.weights(data.E[:,k],known);rtol=1e-11))
            end
            ref = S.scalar(base,noise,i==1,beta[i])
            check = S.audit(scores,ref)
            @test check.scores==200 && check.decisions==10 && check.max_error<1e-8
            # Reassign only r. Rotating the plant, residuals or weights too
            # would break equivariance across the entire signed orbit.
            moved = reduce(vcat,[r[w][B.SHIFTS[8]] for w in B.WINDOWS])
            shifted = W.projections(moved,true,.75,beta[i])
            @test S.scores(shifted,data.E,known) ≈ circshift(scores,(-7,0,0)) atol=1e-11
            @test_throws ErrorException S.audit(circshift(scores,(1,0,0)),ref)
            @test_throws ErrorException S.audit(scores[:,:,[2,1]],ref)
            @test_throws DimensionMismatch S.scores(Z[2:end,:],data.E,known)
            Z[:,20] .= 0
            @test_throws ErrorException S.scores(Z,data.E,known)
            Z[1,20] = Inf
            @test_throws ErrorException S.scores(Z,data.E,known)
        end
    end

    @testset "Strict signed rank and independent decision audit" begin
        ref = fill(-2.,20,5,2)
        ref[1,1,1] = -1.
        @test count(S.decisions(ref))==1 && S.decisions(ref)[1,1]
        bad = copy(ref)
        bad[1,5,2] = nextfloat(-2.) # within tolerance, but breaks an identity tie
        @test_throws ErrorException S.audit(bad,ref)
        bad[1,5,2] = -2.
        bad[20,5,2] -= 2.9e-8
        @test S.audit(bad,ref).decisions==10
        bad[20,5,2] = -2. - 3.1e-8
        @test_throws ErrorException S.audit(bad,ref)
        @test_throws ErrorException S.audit(ref,ref[1:19,:,:])
        @test_throws ErrorException S.decisions(fill(NaN,20,5,2))
    end

    @testset "Paired accounting, Wilson intervals and unchanged gates" begin
        bits = falses(256,5,2)
        for (j,h) in enumerate((5,6,20,21,0))
            bits[1:h,j,1] .= true
        end
        bits[1:204,1,2] .= true
        bits[1:205,2,2] .= true
        bits[2:206,3,2] .= true
        bits[1:204,4,2] .= true
        bits[1:206,5,2] .= true
        row = S.summarize(bits)
        @test row.null_pass==[false,true,true,false,false]
        @test row.power_pass==[false,true,true,false,true]
        @test row.pairs==[(:B,:R),(:C,:R),(:BC,:R),(:BC,:K)]
        @test row.counts[:,2]==[204,205,205,204,206]
        @test row.rates==row.counts ./ 256
        @test first(row.intervals[5,1])≈0. atol=1e-16
        @test last(row.intervals[5,1])≈3.841458820694124/(256+3.841458820694124)
        @test [p.discordant for p in row.contrasts]==[2,1,1,2]
        @test [p.change for p in row.contrasts]==[0,-1,1,2] ./ 256
        @test all(p.se ≈ sqrt((p.discordant/256-p.change^2)/255) for p in row.contrasts)
        @test_throws DimensionMismatch S.summarize(bits[1:1,:,:])

        # Invented reference table only. Reject impossible input before
        # sampling, and catch feasible but wrong discordance after replay.
        table = repeat([5 6 20 21 0 204 205 205 204 206 2 1 1 2],2,1)
        rows = [(;cell=c,row...) for c in (5,7)]
        @test S.compare(rows,S.check_table(table))===rows
        @test_throws ErrorException S.compare(reverse(rows),table)
        @test_throws ArgumentError S.check_table(table[:,1:13])
        table[2,11] = 1
        @test_throws ArgumentError S.check_table(table)
        table[2,11] = 4
        @test_throws ErrorException S.compare(rows,S.check_table(table))
        table[2,11] = 104
        @test_throws ArgumentError S.check_table(table)
    end
end

if !isdefined(@__MODULE__, :AssignmentDependence)
    include(joinpath(@__DIR__,"..","examples","assignment_dependence.jl"))
end

@testset "Assignment dependence (invented fixtures only)" begin
    A = AssignmentDependence
    B = A.B
    @test length(A.STARTS)==400 && length(A.ROWS)==392
    @test B.ORIGINS[A.ROWS]==[i+5 for i in A.STARTS if mod1(i,1500)>=85]
    @test_throws ArgumentError A.study(Ref(UInt64(0)))

    @testset "Raw dwell competitor, reset clock and direction" begin
        base = zeros(6000)
        noise = [isodd(i) ? -.2 : .3 for i in 1:6000]
        expected = copy(noise)
        reverse_expected = copy(noise)
        for (k,i) in enumerate(A.STARTS)
            base[i] = -2.
            base[i+1] = mod(k,3)+1.
            base[i+1]==2. && continue # ties must retain the original value
            expected[i+6] = base[i+1]<2. ? -abs(noise[i+6]) : abs(noise[i+6])
            reverse_expected[i+6] = -expected[i+6]
        end
        raw,original = copy(base),copy(noise)
        @test A.innovations(base,noise,:clean)==noise
        @test A.innovations(base,noise,:negative)==expected
        @test A.innovations(base,noise,:positive)==reverse_expected
        @test A.innovations(-base,noise,:negative)==expected
        @test A.innovations(base,-noise,:positive)==-expected
        @test A.innovations(A.SB.held(base),noise,:negative)==noise
        @test base==raw && noise==original
        @test_throws ArgumentError A.innovations(base[2:end],noise,:clean)
        @test_throws ArgumentError A.innovations(base,noise,:other)
        @test_throws ArgumentError A.innovations(base,fill(Inf,6000),:negative)
    end

    @testset "Odd, even and pooled moments" begin
        # Enumerate four independent finite variables. The four magnitude
        # pairs contribute (4-1)/4 to E[X² sign(|X|-|Y|)]. Pad with x=1,
        # u=0 so only the 64 enumerated rows contribute to each moment.
        for λ in (-1,1)
            X,U = ones(392),zeros(392)
            i = 0
            for x in (-2.,-1.,1.,2.), y in (-2.,-1.,1.,2.), v in (-1.,1.), g in (-1.,1.)
                i += 1
                X[i] = x
                cmp = sign(abs(x)-abs(y))
                U[i] = .15*v+.6*(iszero(cmp) ? g : λ*cmp*abs(g))
            end
            levels = repeat(X,1,20)
            plan = (;X=levels,squared=levels.^2 .- 1,Z=ones(5664,20),lengths=fill(sqrt(5664),20))
            residual = zeros(5664,2)
            residual[A.ROWS,1] .= .4 .* U
            result = A.scores(plan,residual,false)
            _,D,L,H = result.moments
            @test D ≈ -.6*λ*.75*64/392 atol=1e-14
            @test abs(L)<1e-14 && abs(H)<1e-14
            @test result.values[1,3]==D && result.values[1,4]==D^2
            @test all(==(20),B.FA.ranks(result.values))
        end
    end

    @testset "Scalar audit, antithetic reversal and alignment" begin
        base = [cos(.031*i)*(mod1(i,1500)<=300 ? 1. : .1) for i in 1:6000]
        noise = [.4*sin(.137*i) for i in 1:6000]
        beta = (.002,.004,.19)
        plan = A.design(base,beta)
        @test all(plan.X[k,1] ≈ base[i-5]/(mod1(i,1500)<=300 ? 1. : .1)
                  for (k,i) in enumerate(B.ORIGINS[A.ROWS]))
        a = A.innovations(base,noise,:negative)
        b = A.innovations(base,-noise,:positive)
        neg = B.record(plan.r,a,:reference,true)
        pos = B.record(plan.r,b,:reference,true)
        left,right = A.scores(plan,neg.E,false),A.scores(plan,pos.E,false)
        @test left.values[:,[1,3]] ≈ -right.values[:,[1,3]] atol=1e-10
        @test left.values[:,[2,4,5,6]] ≈ right.values[:,[2,4,5,6]] atol=1e-10
        @test_throws ErrorException A.scalar(base,noise,:negative,beta,circshift(a,1))
        @test_throws ErrorException A.design(base,(0.,0.,0.))
        @test_throws ErrorException A.scores(plan,neg.E[1:end-1,:],false)
        ref = zeros(20,6)
        bad = copy(ref)
        bad[1,6] = eps()
        @test_throws ErrorException A.audit(bad,ref)
        @test_throws ErrorException A.audit(ref,ref[1:19,:])
        bad[1,6] = -1e-7
        @test_throws ErrorException A.audit(bad,ref)
        check = A.fixture()
        @test check.scores==400 && check.decisions==20 && check.max_error<=1e-8
    end

    @testset "Only clean arms are screened" begin
        bits = falses(256,6,3)
        bits[1:12,:,1] .= true
        bits[1:12,1,2] .= true
        bits[2:13,2,2] .= true
        bits[1:40,3,3] .= true
        shifted = falses(256,2)
        shifted[1:204,1] .= true
        shifted[1:205,2] .= true
        m = zeros(256,4,3)
        rep = A.summarize(bits,shifted,m)
        @test all(r.pass for r in rep.truth[1].rates)
        @test all(isnothing(r.pass) for a in rep.truth[2:3] for r in a.rates)
        @test length(rep.changes)==12 && rep.changes[2].discordant==2
        @test rep.truth[2].contrasts[1].discordant==2
        @test rep.truth[3].contrasts[2].change == -40/256
        @test [r.pass for r in rep.power]==[false,true]
        @test rep.shifted_Q_minus_S.change==1/256
        @test isnothing(rep.truth[2].means[1].target)
        @test rep.truth[2].means[2].target ≈ .6*(2/pi)^(3/2)
        @test rep.truth[3].means[2].target ≈ -.6*(2/pi)^(3/2)
        @test rep.truth[2].means[2].flag && !rep.truth[2].means[3].flag
        @test_throws ErrorException A.summarize(bits[1:255,:,:],shifted,m)
    end
end
