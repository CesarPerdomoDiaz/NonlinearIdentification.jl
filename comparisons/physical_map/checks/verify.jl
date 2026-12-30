using Test, LinearAlgebra
BLAS.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
println("Julia ", VERSION, ", threads ", Threads.nthreads(), ", BLAS ", BLAS.get_num_threads())
import NonlinearIdentification
import NonlinearIdentification as NI
using NonlinearIdentification: Y, U, E, constant, basis
include(joinpath(@__DIR__, "..", "equilibrium_ss.jl"))
using .LocalModels

# Use the model builder behind fitted with a bare layout. No record, fitting,
# forecasts or example runs. Coefficients and points below are algebraic fixtures.
function polynomial(ts, b; ny=1, nu=1, now=Int[], warmup=0, T=Float64, Ts=0.125)
    layout = (; Ts, ynames=["y$i" for i=1:ny], unames=["u$i" for i=1:nu],
              yunits=fill("K",ny), uunits=fill("V",nu), availability=fill(:measured,nu))
    NI._specified(NI.NARX(ts; contemporaneous=now, warmup), layout, b, T)
end

# Independent nonlinear map on absolute lag coordinates. NI._step! evaluates
# the unmodified model at one index. Re-pack registers by slicing the arrays.
function lifted(m, p, q, z)
    ny, nu = length(m.ynames), length(m.unames)
    k = max(p,q)+1
    y, u = zeros(ny,k), zeros(nu,k)
    for lag in 1:p
        y[:,k-lag] = z[(lag-1)*ny+1:lag*ny]
    end
    for lag in 1:q
        u[:,k-lag] = z[p*ny+(lag-1)*nu+1:p*ny+lag*nu]
    end
    u[:,k] = z[p*ny+q*nu+1:end]
    out = zeros(ny)
    NI._step!(out,m,y,u,nothing,k,Inf,false) === :ok || error("NI step failed")
    y[:,k] = out
    vcat(vec(y[:,k:-1:k-p+1]), vec(u[:,k:-1:k-q+1]), out)
end

function check_jacobian(label, m, L)
    x = vcat(repeat(L.ybar,L.p), repeat(L.ubar,L.q))
    z = vcat(x,L.ubar)
    F(z) = lifted(m,L.p,L.q,z)
    @test F(z) ≈ vcat(x,L.ybar) atol=1e-13 rtol=1e-13
    J = [L.A L.B; L.C L.D]
    Jfd = zeros(length(F(z)), length(z))
    for j in eachindex(z)
        h = cbrt(eps(Float64))*max(1.0,abs(z[j]))
        zp, zm = copy(z), copy(z)
        zp[j] += h
        zm[j] -= h
        Jfd[:,j] = (F(zp)-F(zm))/(2h)
    end
    err = maximum(abs, Jfd-J; init=0.0)
    println(label, "  dimensions=", size(J), "  max abs Jacobian error=", err)
    @test err <= 5e-9
end

@testset "Polynomial equilibrium bridge" begin
    @testset "one physical command, one sample of delay" begin
        tau, K, G, v = 0.65, 1.7, 0.42, 1.25
        a = -expm1(-0.125/tau)
        y = K*v + G*v^2
        slope = K + 2G*v
        m = polynomial([Y(1), U(1), U(1)^2], [1-a, a*K, a*G]; warmup=12)
        # Example of retained terms in selection order with nonlocal dictionary indices.
        eq = only(m.equations)
        m.equations[1] = NI.Equation(eq.terms,eq.coefficients,[9,2,7],3,2.0,:budget,NamedTuple[])
        y0, u0 = [y], [v]
        L = equilibrium_ss(m; ybar=y0, ubar=u0)
        @test (L.p,L.q,L.Ts) == (1,1,0.125)
        @test L.A ≈ [1-a a*slope; 0 0]
        @test L.B == [0.0; 1.0;;]
        @test L.C ≈ [1-a a*slope]
        @test iszero(L.D)
        @test only(L.C*L.B) ≈ a*slope
        @test only(L.C*L.A*L.B) ≈ (1-a)*a*slope
        @test only(L.D + L.C*((I-L.A)\L.B)) ≈ slope
        @test L.ranks == [3]
        check_jacobian("thermal polynomial",m,L)
        @test_throws ArgumentError equilibrium_ss(m; ybar=[y+0.01], ubar=u0)
        y0[1] = u0[1] = -3
        m.yunits[1] = m.unames[1] = "changed"
        m.availability[1] = :forecast
        @test L.ybar == [y] && L.ubar == [v]
        @test L.yunits == ["K"] && L.unames == ["u1"] && L.availability == [:measured]
    end

    @testset "mixed delays, powers, cross terms, zeros and direct feedthrough" begin
        t1 = [Y(1)^3, Y(2,2)*U(0,2), Y(1,2)*U(3), U(0)*U(1,2)^2, constant()]
        t2 = [Y(2)*Y(1,2), U(1,2)*Y(1), U(0)^2, U(3,2)*U(0,2), U(0)*U(2), constant()]
        b1 = [0.25, 0.25, 2.0, 0.125, 0.75]
        b2 = [0.25, 0.25, 0.5, 0.125, 0.5, -3.125]
        m = polynomial([t1,t2],[b1,b2]; ny=2, nu=2, now=[1,2], warmup=15, T=Float32)
        L = equilibrium_ss(m; ybar=[2,-1], ubar=[0,3], rtol=0)
        @test (L.p,L.q) == (2,3) && size(L.A) == (10,10)
        @test eltype(L.A) == Float64 && eltype(m.equations[1].coefficients) == Float32
        @test iszero(L.residual)
        @test L.C == [3 0 0 0.75 0 0 0 0 -2 0; 0.75 0.5 -0.25 0 0 0.5 0 0 0 0.375]
        @test L.D == [1.125 -0.25; 0 0.375]
        @test L.A[1:2,:] == L.C && L.B[1:2,:] == L.D
        check_jacobian("coupled 2x2",m,L)
    end

    @testset "FIR, static, autonomous and output-specific residuals" begin
        m = polynomial([U(3)], [2.0])
        L = equilibrium_ss(m; ybar=[4], ubar=[2])
        @test (L.p,L.q) == (0,3)
        @test [only(L.C*(L.A^j)*L.B) for j=0:3] == [0,0,2,0]
        check_jacobian("third input lag",m,L)
        m = polynomial([U(0)^2], [0.5]; now=[1])
        L = equilibrium_ss(m; ybar=[2], ubar=[-2])
        @test size(L.A) == (0,0) && size(L.B) == (0,1) && size(L.C) == (1,0)
        @test only(L.D) == -2
        check_jacobian("static",m,L)
        m = polynomial([Y(1), constant()], [2.0,-1.0]; nu=0)
        L = equilibrium_ss(m; ybar=[1], ubar=Float64[])
        @test only(L.A) == 2 && size(L.B) == (1,0) && size(L.D) == (1,0)
        check_jacobian("autonomous unstable",m,L)
        m = polynomial([[constant()],[constant()]], [[1e9],[0.001]]; ny=2, nu=0)
        @test_throws ArgumentError equilibrium_ss(m; ybar=[1e9,0], ubar=[])
        L = equilibrium_ss(m; ybar=[1e9,0], ubar=[], atol=[0,0.001])
        @test L.residual == [0,0.001]
    end

    @testset "rejections occur before invoking arbitrary functions" begin
        calls = Ref(0)
        callback(args...) = (calls[] += 1; 0.0)
        origin(m; kwargs...) = equilibrium_ss(m; ybar=[0], ubar=[0], kwargs...)
        for term in (Y(1)*E(1), basis(:sat,callback,U(1))*Y(1),
                     basis(:law,NI.BoundMap(callback,(1.0,)),U(1)))
            @test_throws ArgumentError origin(polynomial([term],[0.0]))
        end
        @test iszero(calls[])
        m = polynomial([Y(2)], [0.5])
        @test_throws ArgumentError origin(NI.DirectModel(m,2))
        @test_throws DimensionMismatch equilibrium_ss(m; ybar=[0,0], ubar=[0])
        @test_throws DimensionMismatch equilibrium_ss(m; ybar=[0], ubar=[])
        @test_throws ArgumentError equilibrium_ss(m; ybar=[NaN], ubar=[0])
        @test_throws ArgumentError equilibrium_ss(m; ybar=[0], ubar=[Inf])
        @test_throws ArgumentError origin(m; rtol=Inf)
        @test_throws ArgumentError origin(m; atol=-1)
        @test_throws ArgumentError origin(m; max_matrix_bytes=71)
        @test size(origin(m; max_matrix_bytes=72).A) == (2,2)
        @test_throws ArgumentError origin(polynomial([Y(typemax(Int))],[0.5]))
        @test_throws ArgumentError origin(polynomial([Y(1)],[1.0]; Ts=NaN))
        m.equations[1].coefficients[1] = Inf
        @test_throws ArgumentError origin(m)
        m = polynomial([U(0)],[1.0]; now=[1])
        empty!(m.contemporaneous)
        @test_throws ArgumentError origin(m)
        m = polynomial([U(1),U(1)^2],[1.0,2.0])
        eq = m.equations[1]
        m.equations[1] = NI.Equation(eq.terms,eq.coefficients,[1,2],1,Inf,:rank_deficient,NamedTuple[])
        @test_throws ArgumentError origin(m)
        m = polynomial([U(1)^2],[1.0])
        @test_throws ArgumentError equilibrium_ss(m; ybar=[0], ubar=[1e200])
        @test_throws ArgumentError equilibrium_ss(m; ybar=[0], ubar=[1e-200])
        m = polynomial([constant(),U(1),Y(1)*U(1)],[1.0,1e308,1e308])
        @test_throws ArgumentError equilibrium_ss(m; ybar=[1], ubar=[0.0])
    end
end

@testset "Repeated pole sensitivity at an exact equilibrium" begin
    # Row i is r*y[i] + y[i+1] until the last row, which closes the chain.
    # All y terms refer to the previous sample. u is a constant command.
    t = big(1)//2^27
    r = 127//128
    u = 1+t
    a = u^2-(1+2t)
    @test a == t^2 == (big(1)//64)^9
    d = NI.Experiment(zeros(9,2), fill(Float64(u),2), 1.)
    function matrix(tail,coefficients)
        terms = [[Y(1,i),Y(1,i+1)] for i in 1:8]
        b = [Float64[r,1] for i in 1:8]
        push!(terms,tail)
        push!(b,coefficients)
        m = NI.fitted(NI.NARX(terms; contemporaneous=[1]),d,b)
        L = equilibrium_ss(m;ybar=zeros(9),ubar=[Float64(u)],rtol=0.)
        @test all(iszero,L.residual)
        @test L.C == L.A && all(iszero,L.B) && all(iszero,L.D)
        L.A
    end
    raw = matrix([Y(1,9),Y(1,1)*U(0)^2,Y(1,1)],Float64[r,1,-(1+2t)])
    # With the command held fixed, exact folding gives the same state map.
    folded = matrix([Y(1,9),Y(1,1)],Float64[r,a])
    v = [(big(1)//64)^j for j in 0:8]
    λ = r+1//64
    @test Rational{BigInt}.(folded) * v == λ .* v
    @test λ == 129//128 > 1
    @test raw == folded
end

@testset "Reciprocal scales give the same unstable pole" begin
    term = U(0,1)^179 * U(0,2) * U(0,3)^179 * Y(1)
    m = polynomial([term],[7/8]; nu=3,now=[1,2,3])
    for u in ([1/64,11/8,64.], [1.,11/8,1.])
        L = equilibrium_ss(m;ybar=[0.],ubar=u,rtol=0.)
        @test only(L.A) == 77/64
    end
    large = polynomial([U(0)^513],[1.];now=[1])
    @test_throws ArgumentError equilibrium_ss(large;ybar=[1.],ubar=[1.])
end
