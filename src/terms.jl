"""
    Term

A causal scalar regressor. Build terms from [`Y`](@ref), [`U`](@ref),
[`E`](@ref), [`constant`](@ref) and [`basis`](@ref), then combine them with
`*` and nonnegative integer powers, for example `Y(1) * U(2)^2`. Products are
stored in a canonical order, so `U(1) * Y(1) == Y(1) * U(1)`.
"""
struct Term
    kind::Symbol
    channel::Int
    lag::Int
    key::Symbol
    f::Any
    args::Vector{Term}
    function Term(kind, channel, lag, key, f, args)
        kind in (:y, :u, :e, :one, :mul, :basis) || throw(ArgumentError("unknown term"))
        if kind in (:y, :u, :e)
            channel isa Integer && !(channel isa Bool) && channel > 0 || throw(ArgumentError("channels start at 1"))
            lag isa Integer && !(lag isa Bool) && lag >= (kind == :u ? 0 : 1) || throw(ArgumentError("invalid lag for $kind"))
            isempty(args) || throw(ArgumentError("signal terms cannot have children"))
        end
        return new(kind, channel, lag, key, f, args)
    end
end

"""
    Y(lag, channel=1)

Measured or simulated output `channel` at sample `k - lag`. The lag must be
positive, so a current output can never enter its own equation.
"""
Y(lag::Integer, channel::Integer = 1) = Term(:y, channel, lag, :none, nothing, Term[])
"""
    U(lag, channel=1)

Input `channel` at sample `k - lag`. A zero lag is accepted only when the
[`NARX`](@ref) specification lists the channel in `contemporaneous`.
"""
U(lag::Integer, channel::Integer = 1) = Term(:u, channel, lag, :none, nothing, Term[])
"""
    E(lag, channel=1)

The one-step error (noise, innovation) at sample `k - lag`, with a positive lag. Fit equations with such terms by [`ELS`](@ref). They need a
single output.
"""
E(lag::Integer, channel::Integer = 1) = Term(:e, channel, lag, :none, nothing, Term[])
"""
    constant()

The constant regressor 1, used as an intercept.
"""
constant() = Term(:one, 0, 0, :none, nothing, Term[])

"""
    basis(key, f, args::Term...)

A function of one or more signals as a term, for example `basis(:sat, tanh, U(2))` or `basis(:ratio, (a, b) -> a/b, U(1), Y(1))`. `key` is its name in printed equations and files, so use a different one for each
function. [`load_model`](@ref) needs the same name and function again.

`f` gets the numbers of one sample as `Float64` and must return the same result for the same numbers. The package cannot know what `f` loses in its own arithmetic. For small angles write `2sin(x/2)^2` and not
`1-cos(x)`.
"""
function basis(key::Symbol, f, args::Term...)
    !isempty(args) && !isempty(string(key)) || throw(ArgumentError("a basis needs a name and regressors"))
    return Term(:basis, 0, 0, key, f, Term[args...])
end

# Regressor identity depends on the public key. Registries must not overload a key.
Base.broadcastable(t::Term) = Ref(t)
_signature(t::Term) = (t.kind, t.channel, t.lag, t.key, Tuple(_signature(a) for a in t.args))
Base.:(==)(a::Term, b::Term) = _signature(a) == _signature(b)
Base.hash(t::Term, h::UInt) = hash(_signature(t), h)

function Base.:*(a::Term, b::Term)
    a.kind == :one && return b
    b.kind == :one && return a
    args = vcat(a.kind == :mul ? a.args : [a], b.kind == :mul ? b.args : [b])
    sort!(args; by = _signature)
    return Term(:mul, 0, 0, :none, nothing, args)
end
function Base.:^(a::Term, p::Integer)
    0 <= p <= 1024 || throw(ArgumentError("term power must be in 0:1024"))
    p == 0 && return constant()
    p == 1 && return a
    a.kind == :one && return a
    args = a.kind == :mul ? repeat(a.args, p) : fill(a, p)
    sort!(args; by = _signature)
    return Term(:mul, 0, 0, :none, nothing, args)
end
function _format(t, yn = nothing, un = nothing)
    t.kind == :one && return "1"
    if t.kind in (:y, :u, :e)
        names = t.kind == :y ? yn : t.kind == :u ? un : nothing
        name = isnothing(names) ? string(t.kind, t.channel) : names[t.channel]
        return name * (t.lag == 0 ? "[k]" : "[k-$(t.lag)]")
    end
    if t.kind == :basis
        parts = [_format(a, yn, un) for a in t.args]
        params = t.f isa BoundMap ? string(t.f.parameters, ", ") : ""
        return string(t.key, "(", params, join(parts, ", "), ")")
    end
    out = String[]
    # Distinct regressors can share a display label. Only equal terms form powers.
    for a in unique(t.args)
        n = count(==(a), t.args)
        s = _format(a, yn, un)
        push!(out, n == 1 ? s : s * "^$n")
    end
    return join(out, " * ")
end
Base.show(io::IO, t::Term) = print(io, _format(t))
_noise(t::Term) = t.kind == :e || any(_noise, t.args)

"""
    dictionary_size(p, d; intercept=true)

Number of monomials up to degree `d` in `p` variables, before any filtering.
Uses arbitrary precision. Set `intercept=false` to exclude the constant.
"""
function dictionary_size(p::Integer, d::Integer; intercept = true)
    p >= 0 && d >= 0 || throw(ArgumentError("negative size"))
    return binomial(big(p) + d, min(p, d)) - !intercept
end
"""
    PolynomialBasis(degree; intercept=true, max_terms=10_000, allowed=Returns(true))

Generate every monomial up to `degree` from the lags declared in
[`NARX`](@ref). `allowed(term)` returns `false` to drop a candidate. The size
limit `max_terms` applies to the unfiltered dictionary and is checked before
any term is created. See [`dictionary_size`](@ref).
"""
struct PolynomialBasis{F}
    degree::Int
    intercept::Bool
    max_terms::Int
    allowed::F
    function PolynomialBasis(degree::Integer; intercept = true, max_terms = 10_000, allowed = Returns(true))
        0 <= degree <= 64 && max_terms >= 1 || throw(ArgumentError("use degree 0:64 and a positive term cap"))
        return new{typeof(allowed)}(degree, intercept, max_terms, allowed)
    end
end
function _expand(p::PolynomialBasis, primitives, hint = "")
    count = dictionary_size(length(primitives), p.degree; intercept = p.intercept)
    count <= p.max_terms || throw(
        ArgumentError(
            "$count candidates from $(length(primitives)) " *
                "lagged signals exceed cap $(p.max_terms), restrict lags or degree" * hint
        )
    )
    terms = Term[]
    p.intercept && p.allowed(constant()) && push!(terms, constant())
    function grow(t, first, depth)
        for i in first:length(primitives)
            next = t * primitives[i]
            if depth == 1
                p.allowed(next) && push!(terms, next)
            else
                grow(next, i, depth - 1)
            end
        end
        return
    end
    for degree in 1:p.degree
        grow(constant(), 1, degree)
    end
    return terms
end

"""
    NARX(terms; contemporaneous=Int[], warmup=0)
    NARX(; ylags=1:1, ulags=1:1, elags=Int[], basis=PolynomialBasis(1), contemporaneous=Int[], warmup=0)

The terms that may appear in an equation. The first form takes a vector of terms, `NARX([constant(), Y(1), U(2)^2])`, or one vector for each output. The second writes all products of the given lags up to the degree of
the [`PolynomialBasis`](@ref).

# Keywords
- `ylags`, `ulags`: the samples to look back, `1:3` or `[1, 4]`. One list serves all channels. `[1:3, 1:1]` gives channel 1 three lags and channel 2 one. A single number is refused, because it could mean both.
- `elags=1:2` adds the noise terms `E(1)` and `E(2)`, which a noisy sensor needs. Fit them with [`ELS`](@ref). Products such as `U(1)*E(1)` need the first form.
- `contemporaneous=[1]` allows input 1 of the same instant, `U(0)`.
- `warmup`: leave out at least so many samples at the start of each recording. The largest lag is always left out. Use it to score models with different lags on the same samples.
"""
struct NARX
    terms::Vector{Vector{Term}}
    ylags::Vector{Vector{Int}}
    ulags::Vector{Vector{Int}}
    elags::Vector{Int}
    poly::Union{Nothing, PolynomialBasis}
    contemporaneous::Vector{Int}
    warmup::Int
end
# Read one-shot iterators once. Checking and then replaying them can
# discard a channel, changing both the equation and its target mask.
function _ordered_indices(xs)
    (
        xs isa Union{NamedTuple, AbstractDict, AbstractSet, AbstractString} ||
            (xs isa AbstractArray && ndims(xs) != 1) ||
            Base.IteratorSize(typeof(xs)) isa Base.IsInfinite
    ) &&
        throw(ArgumentError("provide a finite sequence in channel order"))
    xs isa Integer && return [xs]
    applicable(iterate, xs) || throw(ArgumentError("expected an index sequence"))
    values = Any[]
    for x in xs
        push!(values, x)
    end
    return values
end
function _index_vector(xs)
    all(x -> x isa Integer && !(x isa Bool), xs) || throw(ArgumentError("expected integer indices"))
    return Int[x for x in xs]
end
function _checkoptions(current, guard)
    channels = _index_vector(_ordered_indices(current))
    all(>(0), channels) && allunique(channels) || throw(ArgumentError("invalid contemporaneous input list"))
    guard isa Integer && !(guard isa Bool) && guard >= 0 || throw(ArgumentError("warmup must be a nonnegative integer"))
    return channels
end
function NARX(terms::AbstractVector; contemporaneous = Int[], warmup = 0)
    channels = _checkoptions(contemporaneous, warmup)
    any(t -> t isa Number || t isa AbstractVector && any(x -> x isa Number, t), terms) && throw(
        ArgumentError(
            "a number is no term, write constant() for the constant of an equation"
        )
    )
    lists = all(t -> t isa Term, terms) ? [Term[terms...]] : [Term[t...] for t in terms]
    all(allunique, lists) || throw(ArgumentError("duplicate term in support"))
    return NARX(lists, Vector{Int}[], Vector{Int}[], Int[], nothing, channels, warmup)
end
function _laglists(lags)
    # An order in most other tools, a single lag here. Guessing would fit another equation in silence.
    lags isa Integer && throw(
        ArgumentError(
            "a single number is no lag list, write " * (
                iszero(lags) ?
                    "Int[] for no lags" : "1:$lags for all lags up to $lags, or [$lags] for lag $lags alone"
            )
        )
    )
    items = _ordered_indices(lags)
    isempty(items) && return Vector{Int}[]
    sets = if all(x -> x isa Integer, items)
        [_index_vector(items)]
    else
        any(x -> x isa Number, items) && throw(ArgumentError("give one lag list or one list per channel"))
        [_index_vector(_ordered_indices(x)) for x in items]
    end
    all(allunique, sets) || throw(ArgumentError("duplicate channel lag"))
    return sets
end
function NARX(; ylags = 1:1, ulags = 1:1, elags = Int[], basis = PolynomialBasis(1), contemporaneous = Int[], warmup = 0)
    channels = _checkoptions(contemporaneous, warmup)
    noise = _laglists(elags)
    length(noise) <= 1 && all(l -> all(>(0), l), noise) ||
        throw(ArgumentError("elags takes one list of positive lags, as in elags=1:2"))
    return NARX(Vector{Term}[], _laglists(ylags), _laglists(ulags), isempty(noise) ? Int[] : only(noise), basis, channels, warmup)
end
function _signals(make, sets, n)
    isempty(sets) && return Term[]
    length(sets) in (1, n) || throw(DimensionMismatch("give one common lag set or one per channel"))
    return Term[make(lag, i) for i in 1:n for lag in sets[length(sets) == 1 ? 1 : i]]
end
function _resolve(s::NARX, d)
    ny, nu = length(d.ynames), length(d.unames)
    all(i -> 1 <= i <= nu, s.contemporaneous) || throw(ArgumentError("unexpected input in zero-lag permissions"))
    lists = s.terms
    keys = Dict{Symbol, Any}()
    guard = s.warmup
    function check(t)
        if t.kind == :u
            t.channel <= nu || throw(ArgumentError("input index outside record"))
            t.lag > 0 || t.channel in s.contemporaneous ||
                throw(
                ArgumentError(
                    "U(0,$(t.channel)) requires explicit permission for contemporaneous input, " *
                        "pass contemporaneous=$(sort(union(s.contemporaneous, t.channel))) to NARX if the " *
                        "input at sample k is known before the output"
                )
            )
        elseif t.kind == :y
            t.channel <= ny || throw(ArgumentError("output index outside record"))
        elseif t.kind == :e
            t.channel == ny == 1 || throw(ArgumentError("noise terms such as E(1) need records with one output"))
        elseif t.kind == :basis
            get!(keys, t.key, t.f) === t.f || throw(ArgumentError("inconsistent functions for $(t.key)"))
        end
        guard = max(guard, t.lag)
        return foreach(check, t.args)
    end
    if !isnothing(s.poly)
        x = vcat(_signals(Y, s.ylags, ny), _signals(U, s.ulags, nu))
        foreach(check, x) # Declared lags govern eligibility even after filtering.
        lists = [[_expand(s.poly, x, d isa Experiment ? _orientation_hint((d,)) : ""); E.(s.elags)]]
    end
    length(lists) in (1, ny) || throw(DimensionMismatch("expected one dictionary per equation"))
    length(lists) == 1 && (lists = fill(only(lists), ny))
    for ts in lists
        foreach(check, ts)
    end
    return lists, guard
end

# Continue from the operands of an underflowing *intermediate* product.
# Keep the exponent out of the running significand. Consume each remaining
# factor exactly once, including callbacks after a zero or nonfinite value.
@noinline function _scaled_term_tail(args, i, v, x, y, u, e, k)
    a, sa = frexp(v)
    b, sb = frexp(x)
    mant = a * b
    shift = sa + sb
    for j in (i + 1):length(args)
        f = _evalterm(args[j], y, u, e, k)
        if iszero(f) || !isfinite(f) || iszero(mant) || !isfinite(mant)
            mant *= f
            continue
        end
        b, sb = frexp(f)
        shift += sb
        if j == length(args)
            # Round directly to the result type, even at the subnormal
            # boundary. Scaling a rounded product back can round twice.
            half = fld(shift, 2)
            return ldexp(mant, half) * ldexp(b, shift - half)
        end
        mant, carry = frexp(mant * b)
        shift += carry
    end
    return mant
end

# Scalar recursion deliberately excludes the full record from callback arguments.
@inline function _evalterm(t::Term, y::AbstractMatrix{T}, u, e, k)::T where {T}
    t.kind == :y && return y[t.channel, k - t.lag]
    t.kind == :u && return u[t.channel, k - t.lag]
    t.kind == :e && return e[t.channel, k - t.lag]
    t.kind == :one && return one(T)
    return _evalcompound(t, y, u, e, k)
end

# Keep the primitive reads inline, including reads inside long products.
@noinline function _evalcompound(t::Term, y::AbstractMatrix{T}, u, e, k)::T where {T}
    if t.kind == :mul
        args = t.args
        n = length(args)
        n == 0 && return one(T)
        val = _evalterm(args[1], y, u, e, k)
        n == 1 && return val
        for i in 2:(n - 1)
            x = _evalterm(args[i], y, u, e, k)
            z = val * x
            if T <: Union{Float32, Float64} && abs(z) < floatmin(T) &&
                    !iszero(val) && !iszero(x)
                return _scaled_term_tail(args, i, val, x, y, u, e, k)
            end
            val = z
        end
        return val * _evalterm(args[n], y, u, e, k)
    end
    a = t.args
    length(a) == 1 && return _call(t.f, T, _argument(a[1], y, u, e, k))
    length(a) == 2 && return _call(t.f, T, _argument(a[1], y, u, e, k), _argument(a[2], y, u, e, k))
    return _call(t.f, T, (_argument(x, y, u, e, k) for x in a)...)
end
# A function gets Float64 numbers on every route, also from Float32 records, and so does a function of a function
# or of a product. In Float32 `1-cos(x)` would lose most digits of a small angle, and no rank decision could know.
# A function that takes Float32 only gets that.
@inline _call(f, T, x...) = f(x...)
@inline function _call(f, ::Type{Float32}, x...)
    return try
        f(x...)
    catch err
        err isa MethodError || rethrow()
        f(map(Float32, x)...)
    end
end
_argument(t, y, u, e, k) = _evalterm(t, y, u, e, k)
function _argument(t, y::AbstractMatrix{Float32}, u, e, k)::Float64
    t.kind === :mul && return prod(a -> _argument(a, y, u, e, k), t.args; init = 1.0)
    t.kind === :basis || return _evalterm(t, y, u, e, k)
    a = t.args
    return length(a) == 1 ? _call(t.f, Float32, _argument(a[1], y, u, e, k)) : _call(t.f, Float32, (_argument(x, y, u, e, k) for x in a)...)
end
