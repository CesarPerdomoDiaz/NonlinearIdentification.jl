module StatisticalAuditTests
using Test, LinearAlgebra, Random, NonlinearIdentification

# Independent small-system reference on the stored binary observations.
function oracle(A,y,counts=[length(y)],L=0)
    X,Y = Rational{BigInt}.(A), Rational{BigInt}.(y)
    G = inv(X'*X)
    P = G*X'
    beta = P*Y
    e = Y-X*beta
    sigma2 = dot(e,e)/(length(y)-size(A,2))
    V = sigma2*G
    K = zeros(eltype(X),length(y),length(y))
    off = 0
    for m in counts
        for i in off+1:off+m, j in off+1:off+m
            K[i,j] = max(0,L+1-abs(i-j))//(L+1)
        end
        off += m
    end
    U = P*Diagonal(e)
    C = U*K*U'
    (;beta=Float64.(beta),V=Float64.(V),C=Float64.(C),ols=sqrt.(Float64.(diag(V))),
      hac=sqrt.(Float64.(diag(C))),sigma=sqrt(Float64(sigma2)))
end

function observed(A,y,counts=[length(y)])
    p = size(A,2)
    spec = NARX([U(0,j) for j in 1:p];contemporaneous=collect(1:p))
    stops = cumsum(counts)
    ds = map(enumerate(stops)) do (i,k)
        rows = (k-counts[i]+1):k
        Experiment(y[rows],permutedims(A[rows,:]),1.;id="trial$i")
    end
    spec,ds
end

const meanonly = (mean=NARX([constant()]),)
trial(id,x;n=6) = Experiment(fill(x,n),0.25;id)

@testset "Statistical audit" begin
NI = NonlinearIdentification

@testset "Direct HAC from origin-indexed rows and a dense within-record kernel" begin
    function record(i,n)
        t = 1:n
        y = hcat(mod.(t.^2 .+ 3i,13) .- 6,mod.(t.^3 .+ i.*t,19) .- 9)
        u = hcat(mod.(3 .* t .+ i,7) .- 3,mod.(t.^2 .+ i.*t,11) .- 5)
        Experiment(permutedims(y),permutedims(u),0.125;id=i,ynames=(:a,:b))
    end
    ds = record.(1:3,[7,10,15])
    combine(a,b) = a-2b
    for (guard,h) in ((0,3),(5,1))
        s = NARX([[Y(4)],[constant(),U(1,2),basis(:combine,combine,Y(2),U(3))*U(1)]];
                 warmup=guard)
        # Equation one imposes four history samples on both equations.
        # Build equation two directly at each origin, without designmatrix.
        start = max(4,guard)
        rows = [(d,o) for d in ds for o in start:length(d)-h]
        A = [ones(length(rows)) [d.u[2,o] for (d,o) in rows] [
             (d.y[1,o-1]-2*d.u[1,o-2])*d.u[1,o] for (d,o) in rows]]
        y = [d.y[2,o+h] for (d,o) in rows]
        counts = length.(ds) .- (start+h-1)
        for L in (0,2,maximum(counts)-1)
            g = oracle(A,y,counts,L)
            r = hac_uncertainty(s,ds;output=2,horizon=h,lags=L)
            @test (r.warmup,r.nrows,r.dof,r.output) == (start+h-1,length(y),length(y)-3,"b")
            @test r.terms == [constant(),U(h,2),basis(:combine,combine,Y(h+1),U(h+2))*U(h)]
            @test r.coefficients ≈ g.beta rtol=2e-13
            @test r.covariance ≈ g.C rtol=2e-13
            @test all(isapprox.(r.stderr,g.hac;rtol=2e-13))
            @test (oracle(A,y,[length(y)],L).C == g.C) == iszero(L)
        end
        @test_throws ArgumentError hac_uncertainty(s,ds;output=2,horizon=h,lags=maximum(counts))
        # An intercept-only direct fit still requires one origin sample.
        z = [d.y[2,k] for d in ds for k in h+1:length(d)]
        g = oracle(ones(length(z),1),z,length.(ds) .- h,2)
        r = hac_uncertainty(meanonly.mean,ds;output=2,horizon=h,lags=2)
        @test (r.warmup,r.nrows) == (h,length(z))
        @test r.covariance ≈ g.C rtol=2e-13
    end
end

@testset "Compressed Bartlett windows equal explicit lag pairs" begin
    counts = [1,2,4,8]
    block = [i for i in eachindex(counts) for _ in 1:counts[i]]
    X = [mod(7i + 3j + i*j,13)-6 for i in 1:3,j in eachindex(block)]
    for L in 0:maximum(counts)-1
        K = [block[i]==block[j] ? max(0,L+1-abs(i-j)) : 0
             for i in eachindex(block),j in eachindex(block)]
        ref = X*K*X'
        exact = NI._bartlett_covariance(BigInt.(X),counts,L;normalize=false)
        approx = NI._bartlett_covariance(Float64.(X),counts,L)
        @test Symmetric(exact,:U) == ref
        @test Symmetric(approx,:U) ≈ ref/(L+1) rtol=16eps()
    end
end

@testset "Argument boundaries before rank testing, shifts and sampling" begin
    x = [1.,-3.,2.,-4.,5.,-1.,-1.]
    y = reverse(x)
    d = Experiment(y,x,1.)
    s = NARX([constant(),U(3)])
    tiny = ldexp(big(1.),-1800)
    for rtol in (true,false,-tiny,tiny,1.,Inf,NaN,missing,"0")
        @test_throws ArgumentError hac_uncertainty(s,d;lags=0,rtol)
        @test_throws ArgumentError ols_uncertainty(reshape(x,:,1),y;rtol)
    end
    @test hac_uncertainty(s,d;lags=UInt(3),rtol=0).dof == 2
    for lags in (true,false,1.,-1,4,typemax(UInt),missing)
        @test_throws ArgumentError hac_uncertainty(s,d;lags)
    end
    for output in (true,0,1.0,2,typemax(UInt),missing)
        @test_throws ArgumentError hac_uncertainty(s,d;lags=0,output)
    end
    for max_bytes in (true,0,-1,NaN,missing)
        @test_throws ArgumentError hac_uncertainty(s,d;lags=0,max_bytes)
    end
    for horizon in (true,0,1.,typemax(Int)-1,typemax(UInt))
        @test_throws ArgumentError hac_uncertainty(s,d;lags=0,horizon)
    end
    @test_throws ArgumentError hac_uncertainty(NARX([U(typemax(Int))]),d;lags=0,horizon=2)
    @test_throws ArgumentError paired_bootstrap(x,y;block=true,draws=2)
    @test_throws ArgumentError paired_bootstrap(x,y;level=tiny,draws=2)
    @test_throws ArgumentError paired_bootstrap(x,y;draws=typemax(UInt))
    @test_throws ArgumentError paired_bootstrap(x,y;seed=false,draws=2)
    records = [trial(i,Float64(i)) for i in 1:3]
    @test_throws ArgumentError selection_stability(meanonly,records;horizon=1,draws=typemax(UInt))
    @test_throws ArgumentError selection_stability(meanonly,records;horizon=1,draws=2,seed=true)
    m = fitted(meanonly.mean,d,[0.])
    @test_throws ArgumentError ensemble(m,x;seed=1,draws=true)
    @test_throws ArgumentError ensemble(m,x;seed=true,draws=1)
    @test_throws ArgumentError ensemble(m,zeros(40);seed=712,draws=1,sigma=nextfloat(0.))
    @test all(iszero,only(ensemble(m,x;seed=712,draws=1,sigma=0.)).values)
end

@testset "Exact scores keep stored bits across precision changes" begin
    a = [big(1.)+big(2.)^-100,big(1.)]
    b = ones(2)
    z = nextfloat(0.)
    @test NI._empirical_quantile([-2z,z],0.5) == 0.
    @test NI._empirical_quantile([z,2z],0.5) == 2z
    lo = BigFloat(floatmin(Float64))
    @test_throws ArgumentError paired_bootstrap(fill(lo,2),fill(lo+big(2.)^-1080,2);draws=2)
    for p in (24,256)
        setprecision(BigFloat,p) do
            @test paired_bootstrap(a,b;draws=2).estimate == 2.0^-101
            @test paired_bootstrap(b,a;draws=2).estimate == -2.0^-101
            @test paired_bootstrap(fill(floatmax(),3),zeros(3);draws=2).estimate == floatmax()
            @test precision(BigFloat) == p
        end
    end
end

@testset "Weak design with an almost saturated coefficient" begin
    t = collect(1.:12.)
    z,v = mod.(t,3).-1, mod.(t,5).-2
    w = [0.;ones(11)] .* (1 .+ 2.0^-26 .* v)
    y = sin.(t)
    for k in (0,23,30)
        A = hcat(ones(12),z,z .+ 2.0^-k .* w)
        for (counts,L) in (([12],0),([12],5),([1,2,9],6))
            spec,ds = observed(A,y,counts)
            g = oracle(A,y,counts,L)
            h = hac_uncertainty(spec,ds;lags=L)
            o = ols_uncertainty(A,y)
            @test all(isapprox.(h.stderr,g.hac;rtol=2e-7))
            @test all(isapprox.(o.stderr,g.ols;rtol=2e-7))
            @test o.sigma ≈ g.sigma rtol=2e-12
            @test h.nrows == sum(counts)
        end
    end
end

@testset "Paired scores, complete blocks and signed cancellation" begin
    # Draw the same block starts but form each reference from exact scores.
    for (a,b,block) in (
        (fill(floatmax(),3),zeros(3),1),
        (fill(nextfloat(0.),4),zeros(4),1),
        ([1e16,1.,-1e16,1.,1e-100],zeros(5),2),
        ([1e16,0.],[1.,1e16],1),
        (fill(2^54+1,3),fill(2^54,3),1),
        ([1e16,1.,1e-100,-1e16,-1.],zeros(5),2),
        ([3.,2.,-7.,2.,5.,1.,-4.,6.],[-3.,0.,1.,1.,4.,2.,2.,0.],3))
        r = paired_bootstrap(a,b;block,draws=4,seed=10)
        q = Rational{BigInt}.(a) - Rational{BigInt}.(b)
        n = length(q)
        @test r.estimate == Float64(sum(q)/n)
        rng = Random.Xoshiro(10)
        for rep in r.replicates
            starts = [rand(rng,1:(n-block+1)) for _ in 1:block:n]
            indices = [k+i for k in starts for i in 0:block-1][1:n]
            @test rep == Float64(sum(q[indices])/n)
        end
        @test isfinite(r.lower) && isfinite(r.upper)
        allequal(q) && @test r.lower == r.estimate == r.upper
    end
    @test_throws ArgumentError paired_bootstrap(fill(floatmax(),3),fill(-floatmax(),3);draws=2)
    d = Experiment([1e16,1.,-1e16],0.25)
    m = fit(NARX([constant()]),Experiment(zeros(6),0.25))
    @test only(metrics(predict(m,d),d)).bias == -1/3
end

@testset "A strictly positive CV loss cannot pass an exact gate" begin
    ds = [trial(i,x) for (i,x) in enumerate((0.,1e-100,2e-100))]
    r = compare_direct(meanonly,ds;horizon=1,max_loss=0.,scales=1e300)
    @test isnothing(r.chosen)
    @test only(r.summary).loss > 0
    @test all(f -> f.loss > 0,r.history.mean.folds)
    exact = compare_direct(meanonly,[trial(i,0.) for i in 1:3];horizon=1,max_loss=0.,scales=1e300)
    @test exact.chosen == :mean && only(exact.summary).loss == 0.
    z = fit(meanonly.mean,trial("train",0.))
    d = Experiment([nextfloat(0.);zeros(7)],0.25)
    @test only(metrics(predict(z,d),d)).rmse > 0
    direct = fitdirect(meanonly.mean,trial("train",0.);horizon=1)
    spike = Experiment([0.;nextfloat(0.);zeros(7)],0.25)
    row = first(cadence_report(direct,spike))
    @test row.rmse > 0 && row.baseline_rmse > 0
    # The normalized loss and fit remain ordinary even if raw RMSE rounds
    # below the Float64 range. Scaling both the data and divisor must agree.
    for a in (nextfloat(0.),8*nextfloat(0.),1.)
        data = [Experiment([zeros(8);a],zeros(9),1.;id=i) for i in 1:3]
        cv = compare_direct((zero=NARX([U(1)]),),data;horizon=1,max_loss=0.5,scales=a)
        @test cv.chosen == :zero
        @test only(cv.summary).loss ≈ inv(sqrt(8.)) rtol=2e-14
        scores = only(first(cv.history.zero.folds).scores)
        quality = only(scores.by_output).fit
        @test quality isa Float64 && isapprox(quality,100*(1-sqrt(8/7));atol=1e-12)
    end
end

@testset "Gaussian innovations keep their declared channel and magnitude" begin
    for T in (Float32,Float64)
        d = Experiment(zeros(T,2,6),zeros(T,6),0.25;ynames=(:travel,:force))
        m = fit(meanonly.mean,d)
        path(sigma) = only(ensemble(m,d.u;seed=441,draws=1,sigma)).values
        @test path((travel=1.,force=0.)) == path([1.,0.])
        @test path(0.25) == path([0.25,0.25])
        @test all(iszero,path(0.))
        @test_throws ArgumentError path((force=1.,travel=0.))
        @test_throws ArgumentError path("00")
        @test_throws ArgumentError path(Set([0.,1.]))
        @test_throws ArgumentError path(false)
        @test_throws DimensionMismatch path([1.])
        if T == Float32
            @test_throws ArgumentError path([1e-100,0.])
        else
            @test any(!iszero,path([1e-100,0.]))
        end
    end
end

@testset "Whole-group copies, record weights and partial validation" begin
    levels = [0.,2.,7.,13.]
    ns = [6,7,5,8]
    ds = [trial(i,levels[i];n=ns[i]) for i in eachindex(levels)]
    groups = [:a,:a,:b,:c]
    for weighting in (:records,:rows)
        a = selection_stability(meanonly,ds;groups,horizon=1,draws=4,seed=12,weighting,
                                probe=trial("held",0.),preprocess=:standardize)
        mass = weighting == :records ? ones(Int,4) : ns .- 1
        avg(ix) = sum(mass[ix].*levels[ix])/sum(mass[ix])
        @test a.group_order == [:a,:b,:c]
        pergroup = Float64[]
        for (i,g) in enumerate(a.group_order)
            train,held = findall(!=(g),groups),findall(==(g),groups)
            f = a.original.history.mean.folds[i]
            @test f.train_ids == string.(train)
            @test f.validation_ids == string.(held)
            @test only(f.scaling.ycenter) ≈ sum(ns[train].*levels[train])/sum(ns[train])
            push!(pergroup,sum(abs.(levels[held].-avg(train)))/length(held))
            @test f.loss ≈ last(pergroup)
        end
        @test only(a.original.summary).loss ≈ sum(pergroup)/3
        for r in a.replicates
            if allequal(r.sample)
                @test r.status == :insufficient_groups
            else
                ix = [i for j in r.sample for i in findall(==(a.group_order[j]),groups)]
                @test r.status == :ok && only(r.values) ≈ avg(ix)
            end
        end
    end
    # Literal identity treats signed zeros as distinct and true as 1.0.
    # Reject collisions before low-level group assignment and resampling.
    for ambiguous in ([0.,-0.,1.,2.],Any[true,1.,2.,3.],Any["1.0",1.,2.,3.])
        @test_throws ArgumentError selection_stability(meanonly,ds;horizon=1,draws=2,groups=ambiguous)
        @test_throws ArgumentError compare_direct(meanonly,ds;horizon=1,groups=ambiguous)
    end
    @test_throws ArgumentError selection_stability(meanonly,ds;horizon=1,draws=2,
        groups=NamedTuple{(Symbol("2"),Symbol("1"),Symbol("3"),Symbol("4"))}(Tuple(groups)))
    # An otherwise exact one-step equation exceeds the prediction limit at
    # a late origin of one unit. No prefix-only score can rescue this candidate.
    driven = (input=NARX([U(1)]),)
    run(id,u) = Experiment([0.;u[1:end-1]],u,1.;id)
    ordinary = [run(i,[1.,-1.,1.,-1.,1.,-1.]) for i in 1:3]
    bad = run(4,[1.,-1.,1.,-1.,10.,0.])
    cv = compare_direct(driven,[ordinary;bad];horizon=1,limit=2.,groups=[:a,:a,:b,:c])
    @test isnothing(cv.model) && only(cv.summary).failed_folds == 1
    score = only(last(cv.history.input.folds).scores)
    @test score.nfinite == 4 && score.n == 5 && score.first_invalid == 6 && isinf(score.loss)
    probe = run("p",[1.,-1.,1.,-1.,0.,10.])
    a = selection_stability(driven,ordinary;horizon=1,limit=2.,seed=12,draws=4,probe)
    @test a.accepted == count(r -> r.status === :probe_failed,a.replicates) > 0
    @test isnothing(a.spread) && all(r -> isempty(r.values),a.replicates)
end

@testset "Simultaneous within a declared unit, roster external" begin
    tr = [trial(i,0.) for i in 1:4]
    spike(i,x) = Experiment([zeros(5);x],0.25;id="c$i")
    ca = [spike(i,x) for (i,x) in enumerate((9.,8.,1.,1.,2.,2.,3.,3.))]
    labels = [:A,:B,:A,:B,:C,:C,:D,:D]
    band(ds,g) = calibrate_runs(meanonly,tr,ds;horizon=1,level=3//5,
                               training_units=[:a,:a,:b,:b],calibration_units=g,visits=2)
    b = band(ca,labels)
    @test b.scores == [9.,8.,2.,3.] && b.rank == 3 && b.radius == 8.
    # Both assignments pass all count checks. A positional permutation can
    # pool the two largest scores, narrowing the band for the wrong roster.
    shifted = band(ca,[:A,:A,:B,:B,:C,:C,:D,:D])
    @test shifted.radius == 3.
    fresh = [spike(9,4.),spike(10,8.)]
    @test assess_unit(b,fresh;unit=:E).covered
    @test !assess_unit(shifted,fresh;unit=:E).covered
    @test_throws ArgumentError assess_unit(b,fresh[1:1];unit=:E)
    @test_throws ArgumentError band(ca[2:end],labels[2:end])
    @test length(band(ca[1:6],labels[1:6]).scores) == 3
    @test band([trial(d.id,0.;n=5) for d in ca],labels).radius == 0.
    @test_throws ArgumentError assess_unit(b,[trial("x",0.;n=5),last(fresh)];unit=:E)
end

@testset "Separate horizons may miss on different units" begin
    function event(i)
        u = ones(8)
        i == 2 && (u[5] += 8.)
        a = [0.;u[1:end-1]]
        y = permutedims(hcat(a,2a))
        i == 1 && (y[1,2] += 9.)
        i in (3,4) && (y[2,end] += 2(i-1))
        Experiment(y,u,0.25;id=i,ynames=(:travel,:force),yunits=("m","N"))
    end
    train,cal = event.(10:12),event.(1:4)
    function single(h)
        calibrate_runs((input=NARX([U(1)]),),train,cal;horizon=h,level=3//5,
                       scales=(travel=1.,force=2.))
    end
    a,b = single(1),single(3)
    @test a.scores ≈ [9.,0.,2.,3.] atol=1e-12
    @test b.scores ≈ [0.,8.,2.,3.] atol=1e-12
    passes = (a.scores .<= a.radius) .& (b.scores .<= b.radius)
    @test count(passes) == 2
    @test sort(max.(a.scores,b.scores))[3] ≈ 8.
end


@testset "Repeated held groups retain their validation mass" begin
    # In a [B,C,C] draw, leave-B-out loss is 0 and leave-C-out loss
    # is 6. A uniform average over distinct folds would give 3 instead of 4.
    ds = [trial(i,x) for (i,x) in enumerate((20.,0.,-6.,6.))]
    args = (;horizon=1,groups=[:A,:B,:C,:C],weighting=:records,draws=4,seed=12)
    lo = selection_stability(meanonly,ds;args...,max_loss=3.5)
    hi = selection_stability(meanonly,ds;args...,max_loss=4.5)
    for (a,b) in zip(lo.replicates,hi.replicates)
        @test a.sample == b.sample
        levels = ((20,), (0,), (-6,6))
        groups = a.sample
        if allequal(groups)
            @test a.status == b.status == :insufficient_groups
            continue
        end
        loss = sum(groups) do g
            others = [x for j in groups if j != g for x in levels[j]]
            mu = sum(others)//length(others)
            sum(x -> abs(x-mu),levels[g])/length(levels[g])
        end / length(groups)
        @test a.status == (loss <= 7//2 ? :ok : :rejected)
        @test b.status == (loss <= 9//2 ? :ok : :rejected)
    end
end

@testset "Dropped rows censor other outputs and restart history" begin
    y = zeros(2,21)
    y[1,18] = 9.
    audit(z) = split_gaps(z,nothing,1.;runs=repeat([:A,:B,:C];inner=7))
    hold(data) = assess_direct(meanonly,data;horizon=1,holdout=:C,preprocess=:none)
    full = hold(audit(y))
    y[2,18] = NaN
    gapped = audit(y)
    partial = hold(gapped)
    @test only(gapped.dropped).index == 18
    @test full.status == partial.status == :scored
    @test full.comparison.summary == partial.comparison.summary
    @test first(full.scores).n == 6 && first(full.scores).rmse > 0
    @test sum(s.n for s in partial.scores if s.output == first(full.scores).output) == 4
    @test all(s -> s.rmse == 0.,partial.scores)
    @test_throws ArgumentError hold(merge(gapped,(groups=circshift(gapped.groups,1),)))
    @test_throws ArgumentError assess_direct(meanonly,gapped;horizon=1,holdout=:C,
                                             groups=[:A,:B,:C,:D])
end

@testset "Finite issuance is a conditioning event" begin
    # Exhaust the four possible fresh indices of one exchangeable multiset.
    train = [Experiment(ones(6),ones(6),1.;id=i) for i in 1:3]
    records = [Experiment(ones(6),[1.,1.,1.,1.,x,1.],1.;id="cal$i")
               for (i,x) in enumerate((1.,1.,1.,10.))]
    function calibrate(idx)
        calibrate_runs((input=NARX([U(1)]),),train,records[idx];horizon=1,level=3//4,limit=2.)
    end
    for i in 1:3
        @test_throws ArgumentError calibrate(setdiff(1:4,[i]))
    end
    b = calibrate(1:3)
    held = last(records)
    @test assess_run(b,held).failed && !assess_run(b,held).covered
    @test run_interval(b,held;origin=4).status == :ok
    @test all(isnan,run_interval(b,held;origin=5).upper)
end

end # audit
end # module
