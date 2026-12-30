module InteractionAudit
using NonlinearIdentification, LinearAlgebra, Random

# Independent symmetric channels. The omitted interaction is white in time.
function mix(seed)
    n = 32769
    u = 2 .* rand(Xoshiro(seed), 2, n) .- 1
    x, z = u[1,1:end-1], u[2,1:end-1]
    Experiment([0.; x .+ z .+ x .* z], u, 1.0; id="draw-$seed")
end

function audit()
    train, check = mix(831), mix(907)
    affine = [constant(), U(1,1), U(1,2)]
    linear = fit(NARX(affine), train)
    # Choose the product in advance from the proposed mixing mechanism.
    interaction = fit(NARX([affine; U(1,1)*U(1,2)]), train)
    p = predict(linear, check)
    q = predict(interaction, check)
    r = only(diagnostics(p, check; maxlag=10))
    displayed = [r.acf[2:end]; r.squared_acf[2:end]; vec(r.input);
                 vec(r.squared_input); vec(r.squared_residual)]
    @assert length(displayed) == 86 && all(isfinite, displayed)
    peak = maximum(abs, displayed)
    # The residual is x*z here. Its square grows with x^2 and with z^2, so the
    # comparison of squares at lag one reveals an omitted term.
    pair, band = r.squared_pair[:,2], r.band[2]
    # Match the diagnostic's scored-pair convention at lag one.
    a = check.y[1,3:end] - p.values[1,3:end]
    b = check.u[1,2:end-1] .* check.u[2,2:end-1]
    a .-= sum(a)/length(a)
    b .-= sum(b)/length(b)
    cross = dot(a,b)/(norm(a)*norm(b))
    baseline = only(metrics(p, check)).rmse
    augmented = only(metrics(q, check)).rmse
    # Keep a third record separate from the diagnostic screen.
    confirm = mix(1729)
    score(m) = only(metrics(predict(m, confirm), confirm)).rmse
    (; peak, pair, band, cross, baseline, augmented, final_affine=score(linear),
       final_interaction=score(interaction))
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(InteractionAudit.audit())
end
