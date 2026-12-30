using NonlinearIdentification
include("readers.jl")

const RULES = Dict(
    "silverbox" => (n=50, unit="mV", factor=1000.0),
    "wiener_hammerstein" => (n=50, unit="mV", factor=1000.0),
    "tanks" => (n=50, unit="V", factor=1.0),
    "emps" => (n=20, unit="mm", factor=1000.0),
    "mirror" => (n=100, unit="micrometre", factor=1.0e6))
amplitudes(s) = s=="mirror" ? AMPS : ("single",)
rawhash(x) = bytes2hex(sha256(reinterpret(UInt8,vec(x))))

function trial(s,id,u,y,Ts; raw_Ts=Ts,jitter=0.0)
    # The complete native arrays are hashed before any unit conversion.
    rule = RULES[s]
    d = Experiment(y .* rule.factor,u,Ts; id=id,yunits=fill(rule.unit,size(y,1)))
    (; d, raw_Ts, jitter, u_sha=rawhash(u), y_sha=rawhash(y))
end

function rowvariable(m,key,n; isrow=false)
    size(m[key]) == (isrow ? (1,n) : (n,1)) || error("Unexpected $key shape")
    reshape(m[key],1,n)
end

function loadsplit(root,s,split,amp="single")
    split in ("train","test") || error("Invalid split")
    amp in amplitudes(s) || error("Invalid amplitude")
    train = split == "train"
    if s == "mirror"
        nr = train ? 6 : 3
        u,y = (npyarray(mirrorbytes(root,"$(v)_$(amp)_$split.npy"), nr) for v in ("u","y"))
        return [trial(s,"$(split)_r$(r)_p$p",u[:,:,r,p],y[:,:,r,p],1/6400)
                for r in 1:nr for p in 1:2]
    end
    m = getmat(root,MATFILES[s][s=="emps" && !train ? 2 : 1])
    if s == "silverbox"
        u,y = (rowvariable(m,k,131072; isrow=true) for k in ("V1","V2"))
        ranges = train ? [("train",40651:105712)] :
            [("multisine",105713:127400), ("arrow_full",101:40575),
             ("arrow_no_extrapolation",101:32100)]
        return [trial(s,id,u[:,I],y[:,I],1/610.35) for (id,I) in ranges]
    elseif s == "tanks"
        tag = train ? "Est" : "Val"
        u,y = (rowvariable(m,k*tag,1024) for k in ("u","y"))
        only(m["Ts"]) == 4 || error("Unexpected Tanks sampling period")
        return [trial(s,split,u,y,4.0)]
    elseif s == "wiener_hammerstein"
        u,y = (rowvariable(m,k,188000) for k in ("uBenchMark","yBenchMark"))
        I = train ? (5201:105200) : (105201:184000)
        only(m["fs"]) == 51200 || error("Unexpected WH sampling frequency")
        return [trial(s,split,u[:,I],y[:,I],1/only(m["fs"]))]
    elseif s == "emps"
        u,y,t = (rowvariable(m,k,24841) for k in ("vir","qm","t"))
        dt = diff(vec(t))
        jitter = maximum(abs.(dt .- 0.001))
        jitter < 5e-8 || error("Unexpected EMPS timestamp gap")
        # Record the upstream first difference, retain the native sample indices.
        # The two first differences differ by 16 ns. Declare the common 1 kHz grid.
        return [trial(s,split,u,y,0.001; raw_Ts=first(dt),jitter)]
    end
    error("Unknown system $s")
end

function cuttrial(d,indices,id)
    Experiment(d.y[:,indices],d.u[:,indices],d.Ts; id,yunits=d.yunits)
end

function folds(train)
    # Both periods of a realization must always be kept in the same fold.
    length(train)==12 && return (train[1:6],train[7:12])
    d = only(train)
    k = fld(4*length(d),5)
    ([cuttrial(d,1:k,"fit")],[cuttrial(d,k+1:length(d),"validation")])
end

