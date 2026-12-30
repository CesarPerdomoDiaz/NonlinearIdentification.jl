using Test, LinearAlgebra, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","servo_training.jl"))
include(joinpath(@__DIR__,"..","examples","servo_scores.jl"))
const S = ServoFriction
const T = ServoTraining
BLAS.set_num_threads(1)

# Reference solution independent of the safeguarded Newton iteration.
function bisect(law,rhs)
    left,right = -20.,20.
    for _ in 1:80
        v = (left+right)/2
        if v+S.A*S.force(law,v) < rhs
            left = v
        else
            right = v
        end
    end
    (left+right)/2
end

@testset "Constitutive law and the discrete power port" begin
    @test S.H^2*S.K < 4S.M
    for kind in S.METHODS
        lo,hi = S.bounds(kind)
        adverse = [isodd(i) ? hi[i] : lo[i] for i in eachindex(lo)]
        for p in (lo,hi,adverse,first(S.starts(kind)))
            law = S.Law(kind,p)
            for x in (-3.,-.4,-.01,0.,.1,.37,4.)
                @test S.force(law,x) == -S.force(law,-x)
                if kind !== :signed
                    @test x*S.force(law,x) >= -1e-14
                end
                a = S.solve_speed(kind,law.p,x)
                @test a ≈ bisect(law,x) atol=2e-13
                @test 1+S.A*S.smooth_force(kind,law.p,a)[2] > 0
            end
            for (q0,q1,u0,u1) in ((.1,.095,.1,-.8),(.02,.021,-2.,1.5),(.1,.13,0.,0.))
                q2 = S.advance(law,q1,q0,u1,u0)
                v = (q2-q0)/(2S.H)
                work = S.H*v*((u1+u0)/2-S.force(law,v))
                @test S.energy(q1,q2)-S.energy(q0,q1) ≈ work atol=2e-13
            end
        end
    end
    signed = S.Law(:signed,fill(-.35,8))
    @test S.energy(.01,S.advance(signed,.01,0.,0.,0.)) > S.energy(0.,.01)
    @test_throws ArgumentError S.Law(:table,signed.p)
    @test_throws ArgumentError S.Law(:dry,[1.,NaN,.1])
    @test_throws ArgumentError S.Law(:wrong,[.5])
    # Averaging an affine segment exactly reproduces the linear force.
    slope = .51
    linear = S.Law(:table,slope .* S.KNOTS)
    for v in range(-2.,2.;length=41)
        @test S.force(linear,v) ≈ slope*v atol=2e-15
    end
    for x in S.KNOTS, offset in (-S.ROUNDING,0.,S.ROUNDING)
        v = x + offset
        p = first(S.starts(:table))
        _,deriv = S.smooth_force(:table,p,v)
        law = S.Law(:table,p)
        fd = (S.force(law,v+1e-7)-S.force(law,v-1e-7))/(2e-7)
        @test isapprox(deriv,fd;atol=2e-5)
    end
end

@testset "Deterministic training observations only" begin
    for (i,d) in enumerate(T.training())
        fine = T.fixture(i;substeps=16)
        @test maximum(abs,d.y-fine.y)<1e-6
        @test maximum(abs,d.u-fine.u)<1e-4
        @test length(d.u)==length(d.r)==length(d.y)-1
        @test all(k->d.u[k]==S.command(T.CTRL,d.r[k],d.y[k],d.y[max(1,k-1)]),eachindex(d.u))
        prepared = S.training_record(d.id,d.y,d.u)
        @test vec(prepared.y)[S.P+1:end]==d.y[S.P+1:end]
        @test vec(prepared.y)[1:S.P]==d.y[1:S.P]
        @test prepared.availability==[:measured]
        @test prepared.u[end]==0
    end
    @test_throws ArgumentError T.fixture(5)
    @test_throws DimensionMismatch S.Origin(zeros(8),zeros(8))
    @test_throws ArgumentError S.Origin(zeros(7),fill(S.SAT+1,7))
    @test_throws DimensionMismatch S.training_record("bad",zeros(11),ones(11))
end

@testset "Support, partial observation and exact-law control" begin
    # Build an exactly representable training identity using only the applied
    # forces of the four development runs and a zero boundary state.
    true_law = S.Law(:weakening,[.4,.28,.09,.38,.24])
    runs = map(T.training()) do d
        q = zeros(length(d.y))
        for k in S.P:length(d.u)
            s = (q[k]-q[k-1])/S.H + S.H/(2S.M)*((d.u[k]+d.u[k-1])/2-S.K*q[k])
            q[k+1] = q[k-1]+2S.H*bisect(true_law,s)
        end
        @test maximum(abs,q)<S.LIMIT
        S.training_record(d.id,q,d.u)
    end
    fit = S.fitlaw(:weakening,runs)
    @test fit.status === :ok
    @test fit.info.rank==5
    @test collect(fit.law.p) ≈ collect(true_law.p) atol=1e-6 rtol=0
    @test fit.runs[fit.best].loss < 1e-15
    # If shoulder amplitude is zero, the width cannot be recovered.
    info = S.sensitivity(:weakening,runs,[.4,.28,.09,0.,.24])
    @test info.rank<5 && info.ratio==0.
    # Nonzero constant slip is also insufficient. A held force equal
    # to the midpoint spring load plus steady friction sustains the ramp.
    speed = .15
    a = first(S.starts(:table))
    b = copy(a)
    b[end] = .25
    A,B = S.Law(:table,a),S.Law(:table,b)
    @test S.force(A,speed) == S.force(B,speed)
    @test S.force(A,2.4) != S.force(B,2.4)
    ramp = [speed*S.H*k for k in 0:49]
    drive = [S.K*(ramp[k]+ramp[k+1])/2+S.force(A,speed) for k in 1:49]
    boundary = S.Origin(ramp[1:S.P],drive[1:S.P])
    for candidate in (A,B)
        held = S.replay(candidate,boundary,drive[S.P+1:end])
        @test held.positions ≈ ramp[S.P+1:end] rtol=0 atol=1e-12
    end
    thin = S.training_record("constant_slip",ramp,drive)
    @test S.sensitivity(:table,[thin],a).rank < 8
    idle = [S.training_record("idle",zeros(25),zeros(24))]
    unexcited = S.fitlaw(:dry,idle)
    @test unexcited.status===:singular && isnothing(unexcited.law)
end

@testset "Training fit and controller memory" begin
    rows = T.training()
    observed = T.observed(rows)
    @test propertynames(observed[1])==(:id,:y,:u)
    training = ServoExchange.training_text(observed)
    frozen = ServoExchange.calibrate(training;training_sha=ServoExchange.digest(training))
    fits = frozen.fits
    @test frozen.model_sha==ServoExchange.digest(frozen.model)
    @test all(f->f.status===:ok,ServoExchange.laws(frozen.model,ServoExchange.digest(training)))
    for result in fits
        @test result.status===:ok
        result.status===:ok || continue
        law = result.law
        d = T.diagnostics(result,rows)
        @test d.logged^2 ≈ result.runs[result.best].loss rtol=2e-10
        @test result.info.rank==length(law.p)
        @test isfinite(d.closed)
        row = rows[1]
        origin = S.Origin(row.y[1:S.P],row.u[1:S.P])
        r = row.r[S.P+1:end]
        z = S.forecast(law,origin,T.CTRL,r)
        @test z.status===:ok
        @test z.forces[1] == row.u[S.P]
        @test z.positions[1]==S.advance(law,row.y[S.P],row.y[S.P-1],row.u[S.P],row.u[S.P-1])
        alternate = S.Origin([zeros(S.P-2); row.y[S.P-1:S.P]],
                             [zeros(S.P-2); row.u[S.P-1:S.P]])
        @test S.forecast(law,alternate,T.CTRL,r)==z
        @test z.forces[2] == S.command(T.CTRL,r[1],z.positions[1],origin.y[end])
        @test S.replay(law,origin,z.forces[2:end]).positions==z.positions
        @test S.forecast(law,origin,T.CTRL,Float64[]).positions==z.positions[1:1]
        # Same prefix and planned reference, radically different hidden suffix.
        fill!(view(row.u,S.P+1:length(row.u)),0.)
        fill!(view(row.y,S.P+1:length(row.y)),.8)
        @test S.forecast(law,origin,T.CTRL,r).positions==z.positions
        rows[1] = T.fixture(1)
        # A new command first affects position one time step later.
        ra,rb = copy(r),copy(r)
        ra[8],rb[8] = 1.,-1.
        a,b = (S.forecast(law,origin,T.CTRL,x) for x in (ra,rb))
        @test a.positions[1:8]==b.positions[1:8]
        @test a.positions[9]>b.positions[9]
        @test_throws ArgumentError S.forecast(law,origin,T.CTRL,[NaN])
        @test_throws ArgumentError S.replay(law,origin,[Inf])
        @test S.advance(law,.2,.1,.4,.7)==S.advance(law,.2,.1,.7,.4)
        @test S.advance(law,.2,.1,.4,.7)!=S.advance(law,.2,.1,.4,-.7)
    end
    # Guard the entire run. A failed trial must never become a short finite score.
    bad = S.Origin(collect(range(-1.3,1.3;length=7)),zeros(7))
    out = S.replay(S.Law(:viscous,[0.]),bad,zeros(8))
    @test out.status===:diverged && out.first_bad==1 && all(isnan,out.positions)
end

@testset "Strict blind interface and training-only handoff" begin
    X = ServoExchange
    rows = T.training()
    # Test the exchange independently of solver status with fixed starts.
    fits = [(kind=k,status=:ok,law=S.Law(k,first(S.starts(k)))) for k in S.METHODS]
    packet = T.packets(rows,fits)
    sha = X.digest(packet.training)
    model = packet.model
    pinned = X.digest(model)
    issue(text) = X.issue(model,text;training_sha=sha,model_sha=pinned,plan_sha=X.digest(text))
    short = X.training_text(T.observed(rows)[1:3])
    @test_throws ArgumentError X.calibrate(short;training_sha=X.digest(short))
    @test_throws ArgumentError X.number("0x1.0p0")
    @test_throws ArgumentError X.number(" 1.0")
    @test X.number("-.25e+02")==-25.
    @test X.read_training(packet.training)==T.observed(rows)
    @test_throws ArgumentError X.read_training(replace(packet.training,"train1\t3\t"=>"train1\t3\t0\t"))
    @test_throws ArgumentError X.read_training(replace(packet.training,"train1\t2\t"=>"train1\t1\t"))
    @test_throws ArgumentError X.read_training(replace(packet.training,"\tNA\n"=>"\t0.0\n"))
    @test_throws ArgumentError X.calibrate(packet.training;training_sha=repeat("0",64))
    @test length(X.laws(model,sha))==5
    @test_throws ArgumentError X.laws(model,repeat("0",64))
    txt = packet.issue[1].plan
    @test_throws ArgumentError X.issue(model*" ",txt;training_sha=sha,model_sha=pinned,plan_sha=X.digest(txt))
    @test_throws ArgumentError X.issue(model,txt;training_sha=sha,model_sha=pinned,plan_sha=X.digest(packet.issue[2].plan))
    @test_throws ArgumentError X.law_text(packet.training,fits[1:4])
    @test_throws ArgumentError X.training_text([rows[1],rows[1]])
    for (d,x) in zip(rows,packet.issue)
        plan = X.plan(x.plan)
        @test plan.id==d.id
        @test plan.origin.u==Tuple(d.u[1:S.P])
        @test plan.origin.y==Tuple(d.y[1:S.P])
        @test plan.reference==d.r[S.P+1:end]
        @test x.output==issue(x.plan)
        @test length(X.fields(x.output))==1+length(fits)*(1+length(d.y)-S.P)
        @test occursin(X.digest(x.plan),x.output)
        @test_throws ArgumentError issue(x.plan*"force\t8\t0.0\n")
        @test_throws ArgumentError issue(replace(x.plan,"reference\t8\t"=>"reference\t8\t1.1\t"))
        @test_throws ArgumentError issue(replace(x.plan,"reference\t8\t"=>"reference\t9\t"))
        @test_throws ArgumentError issue(replace(x.plan,"prefix\t1\t"=>"force\t1\t"))
        @test_throws ArgumentError issue(replace(x.plan,"\n"=>"\r\n"))
        @test_throws ArgumentError issue(replace(x.plan,"\t22.0\t"=>"\tNaN\t"))
    end
    bad = S.Origin(collect(range(-1.3,1.3;length=7)),zeros(7))
    receipt = issue(X.plan_text("guard",bad,T.CTRL,zeros(8)))
    @test occursin("status\tviscous\tdiverged\t1",receipt)
    @test occursin("viscous\t16\tNA\tNA",receipt)
    failures = [k===:table ? (;kind=k,status=:singular,law=nothing) : fits[i]
                for (i,k) in enumerate(S.METHODS)]
    partial = X.law_text(packet.training,failures)
    receipt = X.issue(partial,txt;training_sha=sha,model_sha=X.digest(partial),plan_sha=X.digest(txt))
    @test occursin("status\ttable\tsingular\t1",receipt)
    @test occursin("table\t211\tNA\tNA",receipt)
    @test occursin("status\tdry\tok\t0",receipt)

    R = ServoScores
    pin(m,p,x) = (;training=sha,model=X.digest(m),plan=X.digest(p),receipt=X.digest(x))
    for (d,x) in zip(rows,packet.issue)
        y,u = d.y[S.P+1:end],d.u[S.P+1:end]
        lock = pin(model,x.plan,x.output)
        metrics = R.score(model,x.plan,x.output,lock,y,u;truth=T.truth)
        @test all(z->z.status===:ok,metrics)
        deltas = R.margins(metrics)
        @test !ismissing(deltas)
        qd,qg,qt,qf = (a.metrics.position.rmse for a in metrics[2:5])
        fd,fg = (a.curves.main.rmse for a in metrics[2:3])
        @test deltas.force_fraction ≈ (fd-fg)-.2fd
        @test deltas.force_absolute ≈ fd-(fg+.020)
        @test deltas.position_fraction ≈ (qd-qg)-.2qd
        @test deltas.position_absolute ≈ qd-(qg+.00050)
        @test deltas.table_allowance ≈ min(qt-qg,qf-qg)+.00050
        @test ismissing(R.margins(R.score(model,x.plan,x.output,lock,y,u)))
        for (f,item) in zip(fits,metrics)
            plan = X.plan(x.plan)
            z = S.forecast(f.law,plan.origin,plan.controller,plan.reference)
            @test item.metrics.position.n==length(y)
            @test item.metrics.force.n==length(y)-1
            @test item.metrics.position.rmse ≈ norm(z.positions-y)/sqrt(length(y))
            @test item.metrics.force.rmse ≈ norm(z.forces[2:end]-u)/sqrt(length(u))
            @test item.curves.main.n==30 && ismissing(item.curves.tail)
        end
        @test_throws ArgumentError R.score(model,x.plan,x.output*" ",lock,y,u)
        @test_throws ArgumentError R.score(model,x.plan*" ",x.output,lock,y,u)
        @test_throws DimensionMismatch R.score(model,x.plan,x.output,lock,y,u[2:end])
        corrupt = replace(x.output,"viscous\t8\t"=>"viscous\t9\t")
        @test_throws ArgumentError R.score(model,x.plan,corrupt,pin(model,x.plan,corrupt),y,u)
    end
    p = packet.issue[1].plan
    raw = rows[1]
    result = R.score(partial,p,receipt,pin(partial,p,receipt),raw.y[S.P+1:end],raw.u[S.P+1:end];truth=T.truth)
    @test ismissing(result[4].metrics) && ismissing(R.margins(result))
    @test !ismissing(result[2].metrics)
    @test R.errors(collect(1.:20.),zeros(20)).p95==19.
    # Optional latent-state and tail diagnostics on this same training run.
    n,q,v,_,_,_ = T.TRAIN[1]
    states = [q]
    vmax = abs(v)
    for force in raw.u
        q,v = T.evolve(q,v,force,8)
        push!(states,q)
        vmax = max(vmax,abs(v))
    end
    x = packet.issue[1]
    complete = R.score(model,x.plan,x.output,pin(model,x.plan,x.output),raw.y[S.P+1:end],
                       raw.u[S.P+1:end];latent=states[S.P+1:end],truth=T.truth,vmax)
    @test complete[2].metrics.latent.n==n-S.P
    @test complete[3].curves.tail.n==5
    @test complete[3].curves.main.minimum_power>0
    @test complete[2].metrics.logged_status===:ok
end
