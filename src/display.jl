# The REPL prints these objects after most first commands. Show what identifies
# them within 5 lines and 400 characters, however many channels they hold.
# The two-argument show keeps Julia's constructor form.
_brief(s, n = 40) = (t = escape_string(string(s)); length(t) <= n ? t : first(t, n - 1) * "…")
function _brief_list(items, width = 80)
    isempty(items) && return "none"
    out = ""
    for (i, x) in enumerate(items)
        next = isempty(out) ? _brief(x) : out * ", " * _brief(x)
        i > 1 && length(next) > width && return "$out and $(length(items) - i + 1) more"
        out = next
    end
    return out
end
_count(n, word, words = word * "s") = string(n, " ", n == 1 ? word : words)
_digits(x) = string(round(x; sigdigits = 4))
_with_unit(name, unit) = isempty(unit) ? name : "$name [$unit]"

function _show_channels(io, x)
    print(io, "\n  outputs: ", _brief_list(_with_unit.(x.ynames, x.yunits)))
    return print(
        io, "\n  inputs: ", _brief_list(
            [
                string(_with_unit(n, u), " (", a, ")")
                    for (n, u, a) in zip(x.unames, x.uunits, x.availability)
            ]
        )
    )
end
function Base.show(io::IO, ::MIME"text/plain", d::Experiment)
    print(
        io, "Experiment \"", _brief(d.id), "\", ", _count(length(d), "sample"), " every ", d.Ts,
        " s from ", first(d.timestamps), " to ", last(d.timestamps), " s, ", eltype(d.y)
    )
    return _show_channels(io, d)
end
function Base.show(io::IO, ::MIME"text/plain", h::History)
    print(
        io, "History of \"", _brief(h.id), "\", ", _count(length(h), "sample"), " every ", h.Ts,
        " s from ", h.t0, " s, ", eltype(h.y)
    )
    return _show_channels(io, h)
end

_largest_lag(t::Term) = maximum(_largest_lag, t.args; init = t.lag)
_lag_text(sets) = isempty(sets) ? "none" :
    length(sets) == 1 ? _brief_list(only(sets), 60) : _brief_list(string.("[", join.(sets, ", "), "]"), 60)
function Base.show(io::IO, ::MIME"text/plain", s::NARX)
    p = s.poly
    if isnothing(p)
        n = maximum(ts -> maximum(_largest_lag, ts; init = 0), s.terms; init = 0)
        shared = length(s.terms) == 1
        print(
            io, "NARX with ", shared ? _count(length(only(s.terms)), "term") :
                "$(length(s.terms)) equations", ", warmup ", max(n, s.warmup)
        )
        # Leave a line for the zero-lag inputs.
        shown = length(s.terms) <= 3 ? s.terms : s.terms[1:2]
        for (j, ts) in enumerate(shown)
            print(io, "\n  ", shared ? "" : "output $j: ", _brief_list(ts, 70))
        end
        length(shown) < length(s.terms) && print(io, "\n  and ", length(s.terms) - length(shown), " more")
    else
        n = maximum(l -> maximum(l; init = 0), [s.ylags; s.ulags; [s.elags]]; init = 0)
        print(
            io, "NARX with all monomials up to degree ", p.degree,
            p.intercept ? "" : " without the constant",
            p.allowed === Returns(true) ? "" : ", filtered by `allowed`", ", warmup ", max(n, s.warmup)
        )
        print(io, "\n  output lags: ", _lag_text(s.ylags), "\n  input lags: ", _lag_text(s.ulags))
        isempty(s.elags) || print(io, "\n  noise lags: ", _lag_text([s.elags]))
    end
    return isempty(s.contemporaneous) || print(io, "\n  lag zero allowed for inputs ", _brief_list(s.contemporaneous, 60))
end

function Base.show(io::IO, ::MIME"text/plain", a::OnlineQR)
    print(
        io, "OnlineQR with ", _count(a.nrows, "row"), ", forgetting ", a.forgetting,
        isnothing(a.horizon) ? "" : ", direct horizon $(a.horizon)"
    )
    print(io, "\n  current history: ", _count(a.seen, "sample"), ", warmup ", a.warmup, ", ", _count(a.gaps, "gap"))
    _show_channels(io, a.layout)
    return print(io, "\n  terms per output: ", _brief_list(length.(a.spec.terms)))
end

function Base.show(io::IO, ::MIME"text/plain", s::ChannelScaling)
    print(io, "ChannelScaling, z = (x - center) / scale")
    return _show_scaling(io, s)
end
function _show_scaling(io, s)
    rows(names, units, center, scale) = [
        string(_with_unit(n, u), " center ", _digits(c), " scale ", _digits(v))
            for (n, u, c, v) in zip(names, units, center, scale)
    ]
    print(io, "\n  outputs: ", _brief_list(rows(s.ynames, s.yunits, s.ycenter, s.yscale), 120))
    return print(io, "\n  inputs: ", _brief_list(rows(s.unames, s.uunits, s.ucenter, s.uscale), 120))
end
