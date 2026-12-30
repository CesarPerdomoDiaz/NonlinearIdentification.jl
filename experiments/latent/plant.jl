module LatentPlant

# No dependency on an estimator, random-number generator or file format.
const TS = 0.05
const SIGMA = (0.012, 0.008, 0.045)
const AMPLITUDES = (1.25, 0.90, 0.60)
const BINS = (train=(1, 5, 11), changed=(2, 7, 15))

function command(band::Symbol, phases, n::Int)
    band in keys(BINS) || throw(ArgumentError("unknown excitation"))
    n >= 8 && length(phases) == 3 && all(p -> 0 <= p < 1, phases) ||
        throw(ArgumentError("expected three phases in cycles and at least eight ticks"))
    f = BINS[band]
    u = zeros(n)
    for k in 3:n
        u[k] = sum(AMPLITUDES[j] * sinpi(2*(f[j]*(k-3)/64 + phases[j])) for j in 1:3)
    end
    u
end

"""Generate one reset record. Each column of ξ supplies the shocks at k=j+2."""
function generate(params, u::Vector{Float64}, ξ::Matrix{Float64}; arm=:saturation)
    arm in (:saturation, :linear) || throw(ArgumentError("unknown plant arm"))
    length(params) == 3 && all(isfinite, params) || throw(ArgumentError("bad dynamics"))
    a, c, b = params
    n = length(u)
    n >= 8 && iszero(u[1]) && iszero(u[2]) && all(isfinite,u) ||
        throw(ArgumentError("expected a reset input"))
    size(ξ) == (3,n-2) && all(isfinite,ξ) || throw(ArgumentError("bad disturbance array"))
    y = zeros(n)
    x = s = 0.0
    for k in 3:n
        y[k] = s + SIGMA[3]*ξ[3,k-2]
        k == n && break
        v = arm === :saturation ? tanh(u[k]) : u[k]
        x, s = a*x + b*v + SIGMA[1]*ξ[1,k-2], x + c*s + SIGMA[2]*ξ[2,k-2]
    end
    all(isfinite,y) || throw(ArgumentError("nonfinite generated signal"))
    (; u=copy(u), y)  # No latent state, truth, arm, noise realization or phase labels.
end

end
