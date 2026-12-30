// node examples/feedback_budget.js
// Protocol docs/dwell_control.md. All offsets are zero-based.
"use strict";
function budget() {
    const n = 6000, panels = 512, count = 4*1416, mask = (1n<<64n)-1n;
    let state = 20270126n;
    function uniform() {
        state = (state + 0x9e3779b97f4a7c15n) & mask;
        let x = state;
        x = ((x^(x>>30n))*0xbf58476d1ce4e5b9n) & mask;
        x = ((x^(x>>27n))*0x94d049bb133111ebn) & mask;
        return Number((x^(x>>31n))>>11n)/2**53;
    }
    const check = (v, s) => {if (!v) throw Error(s)};
    const vector = () => new Float64Array(n);
    const clip = x => Math.max(-1,Math.min(x,1));
    const shifts = Array.from({length:20},(_,j) => {
        const map = new Uint16Array(n);
        for (let i=0;i<n;i++) {
            const t=i%1500, width=t<300 ? 240 : 300;
            const start=t<300 ? i-t+60 : i-i%300;
            map[i]=t<60 ? i : start+(i-start+width-j*width/20)%width;
        }
        return map;
    });
    for (let i=0;i<n;i++) for (let j=0;j<20;j++) {
        const k=shifts[j][i], t=i%1500, h=t<300 ? 12 : 15;
        check(t<60 ? k===i : Math.floor(i/300)===Math.floor(k/300) && (i-k)%h===0, "group");
        for (let l=0;l<20;l++) check(shifts[l][k]===shifts[(l+j)%20][i],"composition");
    }

    function pilot(r,v) {
        let best=-1,lag=-1;
        for (let l=0;l<=21;l+=3) {
            let x=0,x2=0,y=0,y2=0,c=0;
            for (let i=21;i<60;i++) {
                const b=r[i-l],z=v[i];
                x+=b; x2+=b*b; y+=z; y2+=z*z; c+=b*z;
            }
            const s=Math.abs(c-x*y/39)/Math.sqrt((x2-x*x/39)*(y2-y*y/39));
            if (s>best) {best=s; lag=l}
        }
        check(lag>=0,"unexcited pilot");
        return lag;
    }

    function record(r,innovation,shared,reset,audit) {
        const e=vector(),y=vector(),u=vector(),v=vector(),err=vector(),alt=vector();
        let noise=0,x=0,a=0,ms=0,sat=0;
        for (let b=0;b<n;b+=1500) {
            if (reset) {x=0; a=0}
            for (let t=0;t<1500;t++) {
                const i=b+t;
                noise=(!i || (reset && !t)) ? innovation[i] : .8*noise+.6*innovation[i];
                e[i]=noise*(shared && t>=300 ? .1 : 1);
                y[i]=x+e[i];
                v[i]=clip(r[i]-.55*y[i]);
                u[i]=a=.75*a+.25*v[i];
                x=.65*x+.7*a+.08*a*a;
            }
            for (let i=b+83;i<b+1499;i++) {
                const d=.2*u[i]*u[i];
                ms+=d*d;
                sat+=Math.abs(v[i])===1;
                err[i]=y[i+1]-.65*y[i]-.7*u[i]-.08*u[i]*u[i];
                alt[i]=err[i]-d;
                check(Math.abs(err[i]-(e[i+1]-.65*e[i]))<1e-12,"identity");
            }
        }
        // Direct full-length recurrence, or each 1500-sample slice in isolation.
        if (audit) {
            const size=reset?1500:n;
            for (let start=0;start<n;start+=size) {
                let p=0,m=0,h=innovation[start];
                for (let i=start;i<start+size;i++) {
                    if (i>start) h=.8*h+.6*innovation[i];
                    const obs=p+h*(shared && i%1500>=300?.1:1);
                    m=(3*m+clip(r[i]-.55*obs))/4;
                    check(Math.abs(obs-y[i])+Math.abs(m-u[i])<1e-12,"direct replay");
                    p=.65*p+.7*m+.08*m*m;
                }
            }
        }
        function weights(resid) {
            const w=vector();
            for (let b=0;b<n;b+=1500) {
                let global=0;
                for (let i=b+83;i<b+1499;i++) global+=resid[i]**2;
                for (let j=0;j<5;j++) {
                    const lo=b+(j?300*j-1:83),hi=b+300*(j+1)-1;
                    let local=0;
                    for (let i=lo;i<hi;i++) local+=resid[i]**2;
                    w.fill(global===0?1:1/Math.max(global*1e-4/1416,local/(hi-lo)),lo,hi);
                }
            }
            return w;
        }
        return {err,alt,w:weights(err),z:weights(alt),ms,sat,lag:pilot(r,v)};
    }

    function compare(r,innovation,reset,audit) {
        const records=[true,false].map(s=>record(r,innovation,s,reset,audit));
        const lag=records[0].lag;
        check(records[1].lag===lag,"common prefix");
        const filtered=vector(), clipped=r.map(clip);
        for (let j=0;j<20;j++) {
            const map=shifts[j];
            let f=0;
            for (let i=0;i<n;i++) {
                if (reset && !(i%1500)) f=0;
                f=.75*f+.25*clipped[map[i]];
                filtered[i]=f*f;
            }
            if (audit) {
                const size=reset?1500:n;
                for (let start=0;start<n;start+=size) {
                    let p=0;
                    for (let i=start;i<start+size;i++) {
                        p=(3*p+clip(r[map[i]]))/4;
                        check(Math.abs(p*p-filtered[i])<1e-12,"assignment replay");
                    }
                }
            }
            for (const row of records) {
                const {err,alt,w,z}=row;
                let a=0,b=0,c=0,d=0;
                for (let i=0;i<n;i++) {
                    const x=i<lag?0:filtered[i-lag], p=x*w[i],q=x*z[i];
                    a+=p*err[i]; b+=p*x; c+=q*alt[i]; d+=q*x;
                }
                check(b>0 && d>0 && Number.isFinite(a+b+c+d),"rank");
                if (!j) {
                    row.ref=a*a/b; row.shift=c*c/d; row.null=1; row.power=1;
                } else {
                    if (a*a/b>=row.ref) row.null=0;
                    if (c*c/d>=row.shift) row.power=0;
                }
            }
        }
        return records;
    }
    const rows=[];
    for (const hold of [false,true]) for (const shared of [true,false]) {
        const init=()=>({null:0,power:0,ms:0,sat:0});
        rows.push({hold,shared,reset:init(),continuous:init(),delta:0,discordant:0});
    }
    for (let panel=0;panel<panels;panel++) {
        const ref=vector(),held=vector(),innovation=vector();
        for (let i=0;i<n;i++) {
            const g=Math.sqrt(-2*Math.log1p(-uniform())),a=2*Math.PI*uniform(),t=i%1500;
            innovation[i]=.4*g*Math.sin(a);
            ref[i]=g*Math.cos(a)*(t<300?1:.1);
            held[i]=t<60?ref[i]:ref[i-i%(t<300?12:15)];
        }
        for (const [mode,r] of [ref,held].entries()) {
            const reset=compare(r,innovation,true,!panel);
            const continuous=compare(r,innovation,false,!panel);
            for (let k=0;k<2;k++) {
                const row=rows[2*mode+k],d=reset[k].power-continuous[k].power;
                row.delta+=d; row.discordant+=d*d;
                for (const key of ["null","power","ms","sat"]) {
                    row.reset[key]+=reset[k][key];
                    row.continuous[key]+=continuous[k][key];
                }
            }
        }
    }
    for (const row of rows) {
        row.delta/=panels;
        row.se=Math.sqrt((row.discordant/panels-row.delta**2)/(panels-1));
        for (const arm of [row.reset,row.continuous]) {
            arm.rms=Math.sqrt(arm.ms/(panels*count));
            delete arm.ms;
            arm.sat/=panels*count;
            arm.pass=arm.null/panels>=.02 && arm.null/panels<=.08 && arm.power/panels>=.8;
        }
    }
    return rows;
}
console.log(JSON.stringify(budget(),null,2));
