using LinearAlgebra, Test
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
using NonlinearIdentification
include("latent.jl")
include("fixtures.jl")
const B = Latent
const G = B.LatentPlant
const D = DevSignals

row(rows,m,e) = only(r for r in rows if r.method === m && r.endpoint === e)

function independent_path(θ,record,method,endpoint)
    f = method === :linear ? identity : tanh
    x = zeros(length(record.y))
    h = endpoint === :free ? x : record.y
    for k in 3:length(x)
        x[k] = θ[1]*h[k-1] + θ[2]*h[k-2] + θ[3]*f(record.u[k-2])
    end
    x[3:end]
end

# Independent Gaussian conditional mean from all past covariances. No filtering
# code or optimizer. Only the scoring law is checked with these fixed parameters.
function conditional_mean(d)
    a,c,b = D.PARAMETERS
    m = length(d.y)-2
    μ = independent_path([a+c,-a*c,b],d,:package,:free)
    hx = [i-j >= 2 ? (a^(i-j-1)-c^(i-j-1))/(a-c) : 0. for i in 1:m, j in 1:m]
    hs = [i > j ? c^(i-j-1) : 0. for i in 1:m, j in 1:m]
    sx,ss,sv = G.SIGMA
    C = sx^2*hx*hx' + ss^2*hs*hs' + sv^2*I
    z = d.y[3:end] - μ
    out = copy(μ)
    for i in 2:m
        j = 1:i-1
        out[i] += dot(C[i,j],C[j,j] \ z[j])
    end
    out
end

function parse_errors(node)
    node isa Expr || return false
    node.head in (:error,:incomplete) || any(parse_errors,node.args)
end

println("Developer checks only. Julia ",VERSION,", threads ",Threads.nthreads(),
        ", BLAS ",BLAS.get_num_threads())
@testset "Hidden actuator developer controls" begin
    @testset "Clock, excitation and independent shocks" begin
        l, r = D.fixture(:train), D.fixture(:changed)
        @test keys(l) == (:u,:y)
        @test dot(l.u,r.u) ≈ 0 atol=1e-12
        @test sum(abs2,l.u) ≈ sum(abs2,r.u) ≈ 32sum(abs2,G.AMPLITUDES)
        @test all(iszero,l.u[1:2]) && all(iszero,r.y[1:2])
        @test_throws ArgumentError B.fit_all((; l.u,l.y,truth=D.PARAMETERS))
        @test_throws ArgumentError B.check_record((u=l.u,y=fill(1.,D.N)))
        @test_throws ArgumentError G.generate(D.PARAMETERS,l.u,zeros(3,D.N))
        u = zeros(8)
        u[3] = 1.
        y = G.generate(D.PARAMETERS,u,zeros(3,6)).y
        @test all(iszero,y[1:4]) && y[5] ≈ D.PARAMETERS[3]*tanh(1.)
        for (i,k) in enumerate((5,4,3))
            shock = zeros(3,6)
            shock[i,1] = 1
            v = G.generate(D.PARAMETERS,zeros(8),shock).y
            @test all(iszero,v[1:k-1]) && v[k] == G.SIGMA[i]
            i == 3 && @test all(iszero,v[4:end])
        end
    end

    @testset "Noiseless positive and negative controls" begin
        a,c,b = D.PARAMETERS
        for (arm,correct,other) in ((:saturation,:package,:linear),(:linear,:linear,:package))
            fits = B.fit_all(D.fixture(:train;arm,noisy=false))
            d = D.fixture(:changed;arm,noisy=false)
            scores = B.score_all(fits,d)
            @test length(scores) == 6
            @test only(f.fit.θ for f in fits if f.method === correct) ≈ [a+c,-a*c,b] atol=1e-11
            for endpoint in B.ENDPOINTS
                @test row(scores,correct,endpoint).rmse < 1e-11
                @test row(scores,other,endpoint).rmse > 1e-6
                skip = row(scores,:pem,endpoint)
                @test skip.status === :not_run && ismissing(skip.rmse)
            end
        end
    end

    @testset "Noisy fits, masks, cost, causality and score arithmetic" begin
        train = D.fixture(:train)
        fits = B.fit_all(train)
        d = D.fixture(:changed)
        scores = B.score_all(fits,d)
        @test all(r -> r.targets == 3:D.N && r.n == D.N-2, scores)
        @test all(f -> f.targets == 3:D.N, fits)
        @test_throws ArgumentError B.score_all(fits[1:2],d)
        future_y = copy(d.y)
        future_y[23:end] .+= 0.5
        future_u = copy(d.u)
        future_u[22:end] .+= 0.5
        ys = B.score_all(fits,(u=d.u,y=future_y))
        us = B.score_all(fits,(u=future_u,y=d.y))
        for route in fits[1:2]
            @test route.status === :ok
            @test route.cost.design_rank == 3 && route.cost.ls_solves == route.cost.attempts == 1
            @test route.cost.bytes > 0 && route.cost.seconds >= 0
            name = route.method
            transform = name === :linear ? identity : tanh
            X = hcat(train.y[2:end-1],train.y[1:end-2],transform.(train.u[1:end-2]))
            θ = X \ train.y[3:end]
            @test route.fit.θ ≈ θ atol=1e-11
            for e in B.ENDPOINTS
                s = row(scores,name,e)
                @test s.status === :ok && s.nfinite == s.n && s.input === :scheduled
                @test s.values ≈ independent_path(θ,d,name,e) atol=1e-10
                err = s.values - d.y[3:end]
                @test s.rmse ≈ sqrt(sum(abs2,err)/64)
                @test s.p95 == sort(abs.(err))[61] && s.bias ≈ sum(err)/64
                @test row(us,name,e).values[1:21] == s.values[1:21]
                @test row(us,name,e).values[22] != s.values[22]
                @test row(ys,name,e).values[1:21] == s.values[1:21]
                @test (row(ys,name,e).values == s.values) == (e === :free)
            end
        end
        # A bad observation at 12 first changes the prediction at 13.
        bad = copy(d.y)
        bad[12] = 1e6
        failed = B.score_all(fits,(u=d.u,y=bad))
        for m in (:linear,:package)
            s = row(failed,m,:one_step)
            @test s.status === :limit && s.first_failed == 13 && s.nfinite == 10
            @test isinf(s.rmse) && isinf(s.p95) && ismissing(s.bias)
            @test all(isnan,s.values[11:end])
            @test row(failed,m,:free).values == row(scores,m,:free).values
        end
    end

    @testset "State scoring law only, without PEM fitting" begin
        d = D.fixture(:changed)
        out = zeros(D.N)
        B.state_path!(out,D.PARAMETERS,d.u,nothing)
        @test out ≈ D.fixture(:changed;noisy=false).y atol=1e-13
        B.state_path!(out,D.PARAMETERS,d.u,d.y)
        @test out[3:end] ≈ conditional_mean(d) atol=1e-11
        changed = copy(d.y)
        changed[23:end] .+= 1
        alt = zeros(D.N)
        B.state_path!(alt,D.PARAMETERS,d.u,changed)
        @test alt[3:23] == out[3:23] && alt[24] != out[24]
    end

    @testset "Failure accounting and optional interface" begin
        d = D.fixture(:train)
        targets = 3:D.N
        # A deliberately failing adapter also checks exactly what crosses the boundary.
        function rejects(u,y,w)
            @test u == d.u[targets] && y == d.y[targets]
            B.count_call!(w,true)
            B.count_call!(w,false)
            (; p=zeros(3),res=(iterations=5, f_calls=9, g_calls=3, x_converged=false))
        end
        failed = B.fit_route(:pem,d,targets,rejects)
        @test failed.status === :nonconverged && failed.cost.iterations == 5
        @test failed.cost.transitions == failed.cost.observations == 1
        @test failed.cost.f_calls == 9 && failed.cost.g_calls == 3
        @test B.fit_route(:pem,d,targets,(u,y,w)->(;res=(;))).status === :unknown_convergence
        @test B.fit_route(:pem,d,targets,(u,y,w)->error("injection")).status === :fit_error
        @test_throws ArgumentError B.fit_route(:pem,d,4:D.N,rejects)
        @test_throws ArgumentError B.score_route(failed,d,4:D.N,:free)
        overrun = B.fit_route(:pem,d,targets,(u,y,w)->begin
            w.transitions=w.cap+1
            error("wrapped budget exception")
        end)
        @test overrun.status === :budget
        extreme = B.fit_route(:pem,d,targets,(u,y,w)->begin
            B.count_call!(w,true)
            B.count_call!(w,false)
            (;p=[floatmax(Float64),0.,2.],res=(;converged=true))
        end)
        @test extreme.status === :ok && extreme.fit.radius == floatmax(Float64)
        challenged = B.score_route(extreme,D.fixture(:changed),targets,:free)
        @test challenged.status === :nonfinite && challenged.first_failed == 6
        @test challenged.nfinite == 3 && isfinite(challenged.values[3])
        w = B.Work(cap=1)
        B.count_call!(w,true)
        @test_throws B.Failure B.count_call!(w,false)
        B.solver_report!(w,(x_converged=false,f_converged=true))
        @test w.convergence && ismissing(w.iterations)
        for endpoint in B.ENDPOINTS
            s = B.score_route(failed,d,targets,endpoint)
            @test s.status === :nonconverged && s.nfinite == 0 && isinf(s.rmse)
        end
        flat = (;u=zeros(D.N),y=zeros(D.N))
        lost = B.score_all(B.fit_all(flat; pem=rejects),d)
        @test length(lost) == 6 && all(r -> r.status === :rank && isinf(r.rmse),lost)
        @test_throws B.Failure B.issue!(zeros(8),3,NaN)
        for f in ("juliacontrol_adapter.jl","developer.jl")
            @test !parse_errors(Meta.parseall(read(joinpath(@__DIR__,f),String)))
        end
    end
end
