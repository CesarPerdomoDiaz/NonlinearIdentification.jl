module JuliaControlAdapter

# Optional coordinator route. The generator and the standard-library tests
# neither import this module nor instantiate its dependencies.
import ControlSystemIdentification as CSI
import LeastSquaresOptim
import StaticArrays
using LinearAlgebra: Diagonal
import Main.Latent

# The pinned training filter initializes with covariance Q. Verify its
# objective using scalar conditional moments, including the first residual.
function expected_ssr(p,u,y)
    a,c,b = p
    q1,q2,r = Latent.SIGMA .^ 2
    x = s = total = p12 = 0.0
    p11,p22 = q1,q2
    for i in eachindex(y)
        error = y[i]-s
        total += abs2(error)
        v = p22+r
        x += p12/v * error
        s += p22/v * error
        xx,xs,ss = p11-p12*(p12/v),p12*(r/v),p22*(r/v)
        p11,p12,p22 = a*a*xx+q1,a*(xx+c*xs),xx+2c*xs+c*c*ss+q2
        x,s = a*x+b*tanh(u[i]), x+c*s
    end
    total
end

function fit_pem(u,y,work)
    VERSION == v"1.13.5" || error("PEM is registered for Julia 1.13.5")
    # Entries 1:end here are the original ticks 3:N, including the first
    # noisy observation of the known zero state.
    data = CSI.iddata(y,u,Latent.TS)
    function dynamics(x,v,p,t)
        Latent.count_call!(work,true)
        StaticArrays.SVector(p[1]*x[1] + p[3]*tanh(v[1]), x[1] + p[2]*x[2])
    end
    function sensor(x,v,p,t)
        Latent.count_call!(work,false)
        StaticArrays.SVector(x[2])
    end
    Q = Matrix(Diagonal([Latent.SIGMA[1]^2,Latent.SIGMA[2]^2]))
    R = fill(Latent.SIGMA[3]^2,1,1)
    result = CSI.nonlinear_pem(data,dynamics,sensor,collect(Latent.START),
                               zeros(2),Q,R,1; optimize_x0=false)
    res = result.res
    res.converged == LeastSquaresOptim.converged(res) ||
        throw(Latent.Failure(:inconsistent_termination))
    size(res.jacobian) == (length(y),3) || throw(Latent.Failure(:training_rows))
    reference = expected_ssr(result.p,u,y)
    isfinite(res.ssr) && isfinite(reference) &&
        isapprox(res.ssr,reference;atol=1e-10,rtol=1e-8) ||
        throw(Latent.Failure(:training_loss))
    (; p=result.p, res)
end

versions() = (; ControlSystemIdentification=Base.pkgversion(CSI),
              LeastSquaresOptim=Base.pkgversion(LeastSquaresOptim),
              StaticArrays=Base.pkgversion(StaticArrays))

end
