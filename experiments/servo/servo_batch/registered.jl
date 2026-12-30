# Coordinator only. This file is not included by a locked driver.
# Nothing in the fabricated workflow evaluates this file.
B.authorization()

function prepare_private(regfile,vault,keyfile)
    reg=B.registration(regfile)
    b=B.Batch(regfile)
    B.check(isabspath(keyfile) && isfile(keyfile) && !islink(keyfile),"private key file required")
    B.prepare(b,vault) do
        raw=read(keyfile)
        B.check(length(raw)==32 && bytes2hex(B.sha256(raw))==reg.keycommit,
                "private input does not match registered key")
        hex=bytes2hex(raw)
        fill!(raw,0)
        # No RNG, sequence counter, retries, filtering, device subsets or overrides.
        function source(device,unit)
            function U(field)
                digest=B.sha256(codeunits("SFR1|$hex|$device|$field"))
                top=zero(UInt64)
                for k in 1:7
                    top=(top<<8) | UInt64(digest[k])
                end
                Float64(top>>3)/2.0^53
            end
            p=(.18+.24*U("b"),.04+.08*U("d"),.19+.14*U("c"),.25+.40*U("s"),
               .14+.16*U("w"),.030+.025*U("z"),1.6+.9*U("n"))
            settings=(.18*(U("q0")-.5),.60*(U("v0")-.5),.13+.07*U("amp"),
                      3.0+1.6*U("freq"),2pi*U("phase"),2pi*U("sensor"))
            function record(id,n,q0,v0,a,w,phi,psi,ctrl)
                q=zeros(n); v=zeros(n); y=zeros(n)
                u=zeros(n-1); r=zeros(n-1)
                ends=Vector{Vector{Float64}}(undef,n-1)
                q[1]=q0; v[1]=v0
                for k in 1:n
                    t=.020*(k-1)
                    y[k]=q[k]+.00016*(sin(41t+psi)+.42*cos(83t-.7*psi))
                    k==n && break
                    r[k]=a*(sin(w*t+phi)+.42*sin(1.71*w*t-.4*phi)+.23*sin(.46*w*t+.7*phi))
                    u[k]=B.S.command(ctrl,r[k],y[k],y[max(k-1,1)])
                    q[k+1],v[k+1],ends[k]=B.interval(p,q[k],v[k],u[k])
                end
                (;id,q,v,y,u,r,ends,ctrl)
            end
            original=B.S.Controller(22.,1.6)
            changed=B.S.Controller(31.,2.2)
            cases=((211,.035,.16,.115,2.4,.28),(253,-.08,-.24,.185,4.0,1.30),
                   (237,.11,-.10,.235,5.1,2.35),(281,-.05,.32,.255,3.3,3.10))
            cal=[record(unit*"r"*string(i),args...,last(args),original) for (i,args) in enumerate(cases)]
            q0,v0,a,w,phi,psi=settings
            arms=[record(B.planid(unit,j),247,q0,v0,j<=2 ? a : 1.8*a,w,phi,psi,
                         j in (1,3) ? original : changed) for j in 1:4]
            (;p,settings,cal,arms)
        end
        B.assemble(source,b)
    end
end
