# Synthetic fixed-vector checks. The assignment scheme is part of the design.
module FeedbackAssignment
using NonlinearIdentification, LinearAlgebra

const TRUTH = [.65,.7,.08]
const SPEC = NARX([Y(1),U(1),U(1)^2];warmup=3)
const IV = [U(1,2),U(2,2),U(3,2),U(1,2)^2,constant()]
const CRITICAL = 11.0704976935

function uniform!(state)
    state[] += 0x9e3779b97f4a7c15
    x = state[]
    x = (x ⊻ (x >> 30))*0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27))*0x94d049bb133111eb
    Float64((x ⊻ (x >> 31)) >> 11)/2.0^53
end

function trial(state; scale=1., limit=1., contamination=0., schedule=:constant, n=1500,
               pilot_delay=0, suffix_delay=pilot_delay, pole=0.)
    0 <= pole < 1 || throw(ArgumentError("invalid actuator pole"))
    schedule in (:constant,:reference,:both) || throw(ArgumentError("unknown schedule"))
    all(k -> k isa Integer && k >= 0,(pilot_delay,suffix_delay)) ||
        throw(ArgumentError("invalid reference latency"))
    n >= 4 || throw(ArgumentError("need at least four samples"))
    r,e,u,y = zeros(n),zeros(n),zeros(n),zeros(n)
    command = zeros(n)
    x = noise = 0.
    for t in 1:n
        radius = sqrt(-2*log1p(-uniform!(state)))
        angle = 2*pi*uniform!(state)
        innovation = .4*radius*sin(angle)
        noise = t == 1 ? innovation : .8*noise + .6*innovation
        factor = mod1(t,1500) <= 300 ? 1. : .1
        e[t] = schedule === :both ? factor*noise : noise
        r[t] = scale*radius*cos(angle)*(schedule === :constant ? 1. : factor)
        y[t] = x+e[t]
        if t < n
            lag = t <= 60 ? pilot_delay : suffix_delay
            assigned = t > lag ? r[t-lag] : 0.
            command[t] = clamp(assigned-.55*y[t],-limit,limit)
            u[t] = pole*(t == 1 ? 0. : u[t-1]) + (1-pole)*command[t]
            x = .65*x + .7*u[t] + .08*u[t]^2
        end
    end
    logged = r .+ contamination .* e
    d = Experiment(y,permutedims(hcat(u,logged)),1.;unames=["command","reference"])
    (;d,e,logged,command)
end

# Rebuild the three lag columns after shifting the full assignment.
function instruments(r)
    z = r[3:end-1]
    hcat(z,r[2:end-2],r[1:end-3],z.^2,ones(length(z)))
end

function aligned(data)
    d = data.d
    x = designmatrix(SPEC,d)
    z = designmatrix(NARX(IV),d)
    @assert x.rows == z.rows && x.warmup == z.warmup == 3
    @assert z.X == instruments(data.logged)
    residual = x.y-x.X*TRUTH
    @assert maximum(abs,residual-(data.e[4:end]-.65*data.e[3:end-1])) < 1e-13
    (;X=x.X,y=x.y,Z=z.X,E=hcat(residual,residual-.1*x.X[:,2]))
end

# At the true vector residuals are e[t+1] - a*e[t]. The first
# differencing row has its stationary variance, not a zero start.
function whiten(V; a=.65,rho=.8,sd=.4)
    abs(rho)<1 && sd>0 || throw(ArgumentError("invalid noise parameters"))
    W = similar(V,Float64)
    d = sqrt(1+a*a-2*a*rho)
    v = 1-rho*rho
    @views W[1,:] .= V[1,:] ./ d
    for i in 2:size(V,1)
        sub = -a*v/d
        d = sqrt((1+a*a)*v-sub*sub)
        for j in axes(V,2)
            W[i,j] = (V[i,j]-rho*V[i-1,j]-sub*W[i-1,j])/d
        end
    end
    W ./= sd
end

function projected(Z,E)
    all(isfinite,Z) && all(isfinite,E) || throw(ArgumentError("nonfinite data"))
    F = svd(Z;full=false)
    count(>(maximum(size(Z))*eps(Float64)*first(F.S)),F.S) == 5 ||
        throw(ArgumentError("rank deficient instrument assignment"))
    vec(sum(abs2,F.U' * E;dims=1))
end

function sensor_checks(data)
    m = aligned(data)
    v = fitiv(SPEC,data.d;instruments=IV)
    @assert v.nrows == length(m.y) && v.instrument_rank == 5
    ls = norm((m.X \ m.y)-TRUTH)
    iv = norm(only(v.model.equations).coefficients-TRUTH)
    oracle = projected(whiten(m.Z),whiten(m.E))
    white = projected(m.Z,m.E)/(.4^2*(1+.65^2-2*.65*.8))
    (;ls,iv,reject=vcat(oracle,white) .> CRITICAL)
end

function rotate(r,j,block)
    block > 0 && length(r)%block == 0 && block%20 == 0 ||
        throw(ArgumentError("need complete blocks divisible by 20"))
    vec(circshift(reshape(r,block,:), (j*div(block,20),0)))
end

function ranks(values)
    size(values,1) == 20 && all(isfinite,values) ||
        throw(ArgumentError("need 20 finite assignments"))
    vec(sum(values .>= values[1:1,:];dims=1))
end

function orbit(r,E,block)
    length(r) == size(E,1)+3 || throw(ArgumentError("include the full assignment"))
    values = Matrix{Float64}(undef,20,size(E,2))
    for j in 0:19
        values[j+1,:] = projected(instruments(rotate(r,j,block)),E)
    end
    values
end

function study(seed; panels=32, kwargs...)
    state = Ref(UInt64(seed))
    result = Matrix{Int}(undef,panels,4)
    for i in 1:panels
        data = trial(state;kwargs...)
        m = aligned(data)
        for (cols,block) in ((1:2,1500),(3:4,300))
            result[i,cols] = ranks(orbit(data.logged,m.E,block))
        end
    end
    result
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackAssignment.BLAS.set_num_threads(1)
    for schedule in (:constant,:reference,:both)
        result = FeedbackAssignment.study(20270108;panels=512,schedule)
        println(schedule," ",vec(sum(result .== 1;dims=1)))
    end
end
