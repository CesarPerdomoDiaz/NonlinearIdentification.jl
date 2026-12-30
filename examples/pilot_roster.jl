# Integer binomial numerators. p is measured in thousandths. Sum the
# shorter tail so near-total losses are also tractable in a pilot.
function _outage_mass(n,k,p)
    total = big(1000)^n
    k < 0 && return big(0),total
    (k >= n || p == 0) && return total,total
    p == 1000 && return big(0),total
    complement = k > (n-1) ÷ 2
    if complement
        k,p = n-k-1,1000-p
    end
    term = big(1000-p)^n
    mass = term
    for i in 1:k
        term = div(term*(n-i+1)*p,big(i)*(1000-p))
        mass += term
    end
    (complement ? total-mass : mass),total
end

function _pilot_upper(losses,batches)
    losses == batches && return 1000
    lo,hi = 0,1000
    while hi-lo > 1
        mid = (lo+hi) ÷ 2
        mass,total = _outage_mass(batches,losses,mid)
        if 100*mass <= total
            hi = mid
        else
            lo = mid
        end
    end
    hi
end

"""
    plan_roster(losses, batches; batch=1)

Use an independent, fixed-length pilot of all-or-none batch outages.
Count independent batches, including lost ones, in the denominator.
Round a one-sided 99% binomial upper limit up to 0.001. Return the first
roster on 10:5:2000 with modeled issuance at least 96% at that limit.
The calibration level is 181//200. The issuance calculation assumes
a stable rate, independent batch losses and otherwise finite scores
and widths. An infeasible pilot is distinct from later abstention.
"""
function plan_roster(losses,batches;batch=1)
    all(x -> x isa Integer && !(x isa Bool),(losses,batches,batch)) &&
        0 <= losses <= batches < typemax(Int) && batches > 0 && batch in (1,5) ||
        throw(ArgumentError("use integer losses from 0 to a positive batch count and batch=1 or 5"))
    upper = _pilot_upper(Int(losses),Int(batches))
    level = 181//200
    pilot = (;losses,batches,batch,upper=upper//1000,level)
    previous = -1
    for units in 10:5:2000
        rank = ceil(Int,level*(units+1))
        allowed = (units-rank) ÷ Int(batch)
        # With unchanged tolerance, adding batches cannot improve issuance.
        allowed == previous && continue
        previous = allowed
        mass,total = _outage_mass(units ÷ Int(batch),allowed,upper)
        if 25*mass >= 24*total
            issuance = Float64(mass//total)
            return (;pilot...,feasible=true,units,rank,allowed,issuance)
        end
    end
    (;pilot...,feasible=false,units=nothing,rank=nothing,allowed=nothing,issuance=nothing)
end
