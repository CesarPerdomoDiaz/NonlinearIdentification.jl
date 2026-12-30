module BlockExamples

using LinearAlgebra
using NonlinearIdentification

export fitblock, baselines, fixture, demo

# Static slope +1 fixes the internal gain, including its sign.
function hammerstein(p, x, z)
    b1, b2, a = p
    b1 * (x + a*x^2) + b2 * (z + a*z^2)
end

function wiener(p, x, z)
    b1, b2, a = p
    v = b1*x + b2*z
    v + a*v^2
end

function blockmap(order)
    order === :hammerstein && return ParametricMap(:fir2_h, hammerstein, [U(1), U(2)])
    order === :wiener && return ParametricMap(:fir2_w, wiener, [U(1), U(2)])
    throw(ArgumentError("choose :hammerstein or :wiener"))
end

# Coefficients multiply x, z, x², xz, z² in that order. Scale checks here
# flag numerically fragile starts in this dimensionless example.
function factor_start(order, c)
    tol = sqrt(eps(Float64))
    b = c[1:2]
    scale = norm(c)
    isfinite(scale) && norm(b) > tol * scale ||
        throw(ArgumentError("a resolvable linear part is required for unit static slope"))

    if order === :hammerstein
        # A = b*[1 a]. Both SVD signs cancel when the slope is set to +1.
        F = svd([c[1] c[3]; c[2] c[5]])
        F.S[1] - F.S[2] > tol * F.S[1] ||
            throw(ArgumentError("leading singular direction is ambiguous"))
        abs(F.Vt[1,1]) > tol || throw(ArgumentError("unusable static slope"))
        b = F.U[:,1] * (F.S[1] * F.Vt[1,1])
        a = F.Vt[1,2] / F.Vt[1,1]
        reconstructed = [b[1], b[2], a*b[1], 0.0, a*b[2]]
    elseif order === :wiener
        # Q = a*b*b'. The mixed coefficient contributes twice in v'Qv.
        Q = [c[3] c[4]/2; c[4]/2 c[5]]
        s = norm(b)
        direction = b / s
        a = dot(direction, Q * direction) / s / s
        reconstructed = [b[1], b[2], a*b[1]^2, 2a*b[1]*b[2], a*b[2]^2]
    else
        throw(ArgumentError("choose :hammerstein or :wiener"))
    end
    defect = norm(c - reconstructed) / scale
    isfinite(a) && isfinite(defect) || throw(ArgumentError("rescale the signals"))
    (; initial=[b; a], defect)
end

"""
    fitblock(order, d; maxiter=40)

Fit a two-tap Hammerstein or Wiener model to a dimensionless Float64 SISO
fixture with known zero offset. Inspect `defect` for mismatch with the
unrestricted quadratic and `solution` for local optimization details.
"""
function fitblock(order::Symbol, d::Experiment{Float64}; maxiter=40)
    spec = blockmap(order)
    size(d.y, 1) == size(d.u, 1) == 1 || throw(ArgumentError("expected SISO"))
    x, z = U(1), U(2)
    poly = NARX([x, z, x^2, x*z, z^2])
    report = design_report(poly, d)
    report.full_rank || throw(ArgumentError("input pairs do not span the five terms"))
    relaxed = fit(poly, d)
    eq = only(relaxed.equations)
    eq.rank == report.nterms || throw(ArgumentError("unscaled fit lost rank"))
    (; initial, defect) = factor_start(order, eq.coefficients)
    solution = fitmap(spec, d, initial; objective=:simulation, maxiter)
    solution.converged && isfinite(solution.loss) ||
        error("block fit stopped at $(solution.reason) with loss $(solution.loss)")
    b1, b2, a = solution.parameters
    hypot(b1, b2) > 0 || error("zero FIR leaves the static block undetermined")
    (; model=solution.model, taps=(b1, b2), a, defect, report, relaxed, solution)
end

"""Fit linear and full quadratic baselines on the same eligible samples."""
function baselines(d)
    fir = fit(NARX(ylags=Int[], ulags=1:2), d)
    arx = fit(NARX(ylags=1:2, ulags=1:2), d)
    narx = fit(NARX(ylags=1:2, ulags=1:2, basis=PolynomialBasis(2)), d)
    (; fir, arx, narx)
end

"""Fixed ternary input and expanded polynomials, with optional deterministic disturbance."""
function fixture(order; disturbed=false)
    levels = (-1.0, 0.0, 1.0)
    u = [x for word in Iterators.product(levels, levels, levels, levels) for x in word]
    y = zeros(length(u))
    for k in 2:length(u)
        x, z = u[k-1], (k == 2 ? 0.0 : u[k-2])
        y[k] = if order === :hammerstein
            -3x/4 + z/2 - 3x^2/16 + z^2/8
        elseif order === :wiener
            -3x/4 + z/2 + 9x^2/64 - 3x*z/16 + z^2/16
        else
            throw(ArgumentError("unknown fixture"))
        end
        disturbed && (y[k] += 0.001 * (mod(5k, 13) - 6))
    end
    Experiment(y, u, 1.0; id=string(order), availability=:scheduled)
end

function demo()
    for order in (:hammerstein, :wiener)
        d = fixture(order)
        r = fitblock(order, d)
        # No measured output after the common two-sample initialization.
        sim = simulate(r.model, d.u; history=prefix(d, 2))
        sim.status === :ok && all(sim.valid[3:end]) || error("incomplete rollout")
        println(order, "  taps = ", r.taps, "  a = ", r.a,
                "  coefficient defect = ", r.defect, "  stop = ", r.solution.reason)
    end
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    BlockExamples.demo()
end
