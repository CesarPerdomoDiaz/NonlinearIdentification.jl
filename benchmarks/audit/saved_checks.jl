# Include inside SavedReplay after the benchmark definitions, in place of
# its check_equation and check_suffix definitions. No driver or cache access.
function check_equation(model, data, s, kind)
    model isa Model{Float64} && kind in STANDARD_MODELS || error("Unexpected model")
    model.warmup == RULES[s].n && model.Ts == data.Ts &&
        model.ynames == data.ynames && model.unames == data.unames &&
        model.yunits == data.yunits && model.uunits == data.uunits &&
        model.availability == data.availability && isempty(model.contemporaneous) &&
        length(model.equations) == size(data.y, 1) || error("Changed grid, history or channels")
    terms = dictionary(s, kind)
    for eq in model.equations
        # All coefficients on the retained supports are nonzero in the pinned
        # seven-family component tables. A specified/refined fit is not a refit.
        length(eq.selected) == length(eq.coefficients) &&
            all(x -> isfinite(x) && !iszero(x), eq.coefficients) &&
            allunique(eq.selected) && all(i -> i in eachindex(terms), eq.selected) &&
            terms[eq.selected] == eq.terms || error("Wrong terms or coefficients")
        if kind in ("selected_prediction", "selected_simulation")
            n = (s == "emps" && kind == "selected_prediction") ? 4 : 8
            length(eq.selected) == length(eq.path) == eq.rank == n &&
                eq.stop === :budget || error("Changed forward stopping rule")
            for (i, step) in enumerate(eq.path)
                step.index == step.pivot == eq.selected[i] && !step.forced &&
                    step.rank == length(step.coefficients) == i ||
                    error("Changed selection trace")
            end
            isequal(last(eq.path).coefficients, eq.coefficients) ||
                error("Retained fit and trace disagree")
        else
            count = length(terms)
            eq.selected == collect(1:count) && isempty(eq.path) && 0 <= eq.rank <= count &&
                eq.stop === (eq.rank == count ? :fixed : :rank_deficient) ||
                error("Expected an unpenalized full dictionary")
        end
    end
    nothing
end

# Independent local identity for the benchmark's polynomial dictionaries.
# The only observed outputs accessible here are the initialization columns.
function lag_value(t, h, predicted, u, k)::Float64
    t.kind === :one && return 1.0
    if t.kind === :mul
        v = 1.0
        for factor in t.args
            v *= lag_value(factor, h, predicted, u, k)
        end
        return v
    end
    1 <= t.lag <= size(h, 2) || error("Invalid benchmark lag")
    j = k - t.lag
    t.kind === :u && return u[t.channel, j]
    t.kind === :y || error("Unexpected regressor")
    j <= size(h, 2) ? h[t.channel, j] : predicted[t.channel, j]
end

function check_path(m, h, u, r, failure)
    n, last = m.warmup, size(u, 2)
    stop = isnothing(failure) ? last + 1 : failure
    n < stop <= last+1 && (isnothing(failure) || stop <= last) &&
        length(h) == n && r.initialization == n &&
        r.first_invalid === r.failed_step === failure && isnothing(r.horizon) &&
        r.mode === :replay && r.evidence === :history && r.trial_id == h.id &&
        r.status === (isnothing(failure) ? :ok : :diverged) &&
        size(r.values) == (length(m.equations), last) && length(r.valid) == last ||
        error("Unexpected simulation metadata")
    for k in 1:last
        r.valid[k] == (n < k < stop) || error("Wrong scoring mask at $k")
        if !r.valid[k]
            all(isnan, view(r.values, :, k)) || error("Unmasked value at $k")
        end
        n < k <= stop || continue
        crossing = false
        for (j, eq) in enumerate(m.equations)
            # The sum has 256 bits, so this check sees every digit the package
            # loses while adding terms. It does not see rounding inside a term,
            # because lag_value multiplies in Float64 as the package does. Up to
            # December 2026 this line summed in Float64 and demanded the same
            # bits, which also reproduced the digits lost to cancellation.
            y, size = big(0.0), big(0.0)
            for (coef, term) in zip(eq.coefficients, eq.terms)
                part = big(coef) * lag_value(term, h.y, r.values, u, k)
                y += part
                size += abs(part)
            end
            isfinite(y) || error("Nonfinite polynomial at $k")
            crossing |= abs(y) > LIMIT
            # One unit in the last place, plus the second-order term of a
            # compensated sum of this many products.
            bound = eps(Float64(abs(y))) + 4length(eq.terms)^2 * big(eps())^2 / 4 * size
            k == stop || abs(r.values[j,k] - y) <= bound || error("Local identity failed at $k")
        end
        crossing == (k == stop) || error("Incorrect first limit crossing at $k")
    end
    nothing
end

function check_suffix(m, d, path, expected_failure)
    h = prefix(d, m.warmup)
    r = simulate(m, d.u; history=h, limit=LIMIT)
    check_path(m, h, d.u, r, expected_failure)
    # Inspect the simulator's actual failed tail. Never rewrite it to pass a comparison.
    y = r.values[:, m.warmup+1:end]
    !islink(path) && isfile(path) && filesize(path) == sizeof(y) &&
        read(path) == reinterpret(UInt8, vec(y)) || error("Suffix mismatch: " * basename(path))
    nothing
end
