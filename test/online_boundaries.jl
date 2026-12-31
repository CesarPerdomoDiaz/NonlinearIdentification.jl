module OnlineBoundaryTests
using Test, LinearAlgebra
using ..NonlinearIdentification

# The next ring slot and inactive factors are disposable scratch. Compare
# the complete committed state, including every usable lag and low QR part.
function committed(a)
    active = [mod1(a.slot-j,a.warmup+1) for j in (min(a.seen,a.warmup)-1):-1:0]
    (a.nrows,a.seen,a.slot,a.gaps,a.t0,a.last_time,a.y[:,active],a.u[:,active],deepcopy(a.factors))
end

@testset "Transactional online trial boundaries" begin
    s = NARX([[constant()],[basis(:root,sqrt,U(0))]];contemporaneous=[1])
    d = Experiment(zeros(2,1),[1.],1.)
    a = OnlineQR(s,d;on_gap=:reset,forgetting=.91)
    for k in 10:13
        push!(a,[k,2.],1.;timestamp=k)
    end
    saved = committed(a)
    old = fit(a)
    @test_throws EstimationError push!(a,Experiment(ones(2,1),[-1.],1.))
    @test committed(a) == saved
    @test_throws ArgumentError push!(a,[3.,5.],1.;timestamp=11)
    @test committed(a) == saved
    @test equation(fit(a)) == equation(old)

    # A failure later in the new trial retains the accepted prefix.
    ref = deepcopy(a)
    reset_history!(ref)
    push!(ref,[1.,1.],4.)
    @test_throws EstimationError push!(a,Experiment(ones(2,3),[4.,-1.,9.],1.))
    @test committed(a) == committed(ref)
    push!(a,[2.,3.],9.)
    push!(ref,[2.,3.],9.)
    @test committed(a) == committed(ref)

    # A rejected first packet after wrap must not overwrite live slot 1.
    for h in (nothing,3)
        d = Experiment([0.],[0.],1.)
        a = OnlineQR(NARX([Y(2),U(1)]),d;horizon=h,forgetting=.97)
        n = 2*(a.warmup+1)+2
        for k in 1:n
            push!(a,k,k+1;timestamp=k)
        end
        ref = deepcopy(a)
        d.u[1] = NaN
        @test_throws ArgumentError push!(a,d)
        @test committed(a) == committed(ref)
        for k in n+1:n+a.warmup+1
            push!(a,k,k+1;timestamp=k)
            push!(ref,k,k+1;timestamp=k)
            @test committed(a) == committed(ref)
        end
        valid = Experiment([3.,5.,4.],[1.,2.,3.],1.)
        push!(a,valid)
        reset_history!(ref)
        for k in 1:length(valid)
            push!(ref,valid.y[k],valid.u[k])
        end
        @test committed(a) == committed(ref)
    end
end

@testset "Online acquisition times must survive conversion" begin
    t = Int64(2)^53
    d = Experiment([0.],2.)
    a = OnlineQR(NARX([Y(1)]),d;on_gap=:reset)
    @test_throws ArgumentError push!(a,2.;timestamp=t+1)
    @test iszero(a.seen) && isnothing(a.last_time)
    push!(a,1.;timestamp=t)
    saved = committed(a)
    # Three seconds is the excluded 1.5-period boundary. Conversion
    # rounds it up to four, which used to start a spurious new history.
    for time in (t+3,big(t)+3,nextfloat(BigFloat(t+2)),big(t)+5//big(2))
        @test_throws ArgumentError push!(a,2.;timestamp=time)
        @test committed(a) == saved
    end
    push!(a,2.;timestamp=BigFloat(t+2))
    @test a.nrows==1 && a.gaps==0
    push!(a,3.;timestamp=t+6)
    @test a.nrows==1 && a.gaps==1 && a.seen==1
end

@testset "A paused callback cannot expose a second writer" begin
    # These are cooperative tasks on one thread. The channel controls the
    # exact interleaving without sleeps or reliance on timing.
    entered = Ref(false)
    resume = Channel{Nothing}(1)
    function gate(v)
        if v==4. && !entered[]
            entered[] = true
            take!(resume)
        end
        sqrt(v)
    end
    spec = NARX([basis(:root,gate,U(0))];contemporaneous=[1])
    d = Experiment([0.],[0.],1.)
    a = OnlineQR(spec,d)
    plan = OnlineSubset(a,spec)
    @test_throws ArgumentError fit(plan)
    push!(a,2.,1.;timestamp=0)
    old = fit(plan)
    saved = committed(a)
    task = @async push!(a,4.,4.;timestamp=1)
    while !entered[] && !istaskdone(task)
        yield()
    end
    try
        @test entered[]
        @test_throws ArgumentError push!(a,30.,9.;timestamp=1)
        @test_throws ArgumentError push!(a,d)
        @test_throws ArgumentError reset_history!(a)
        @test_throws ArgumentError fit(a)
        @test_throws ArgumentError fit(plan)
        @test committed(a)==saved
    finally
        put!(resume,nothing)
        wait(task)
    end
    @test a.nrows==a.seen==2 && a.last_time==1
    R = UpperTriangular(only(a.factors))
    @test R'*R ≈ [5. 10.;10. 20.] rtol=8eps()
    @test_throws ArgumentError push!(a,1.,1.;timestamp=1)
    @test_throws EstimationError push!(a,1.,-1.;timestamp=2)
    @test_throws ArgumentError fit(a,FROLS(forced=[2]))
    push!(a,7.,9.;timestamp=2)
    @test only(only(fit(plan).equations).coefficients) ≈ 31/14
    @test only(only(old.equations).coefficients) == 2.
    # Reader reservations can coexist and exclude writers until release.
    NonlinearIdentification._online_access(a,false) do
        @test only(only(fit(a).equations).coefficients) ≈ only(only(fit(plan).equations).coefficients) rtol=4eps()
        @test_throws ArgumentError reset_history!(a)
    end
    @test reset_history!(a) === a
    @test a.nrows==3 && a.seen==0
end
end
