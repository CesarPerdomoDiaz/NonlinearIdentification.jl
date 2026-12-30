// Independent scalar Node implementation of docs/assignment_dependence.md.
// Direct execution is restricted to the invented fixture.
"use strict";
const assert = require("node:assert/strict");
const N = 256, arms = ["clean","negative","positive"];
const methods = ["S","Q","D","D2","L2","H2"];
const vector = () => new Float64Array(6000);
const clip = x => Math.min(1,Math.max(-1,x));

// One uninterrupted stream of SplitMix64 pairs per phase, including all
// unassigned raw draws. The innovation already contains the sensor SD.
function sampler(seed) {
    let state = BigInt(seed);
    const word = x => BigInt.asUintN(64,x);
    function uniform() {
        state = word(state+0x9e3779b97f4a7c15n);
        let x = word((state ^ (state >> 30n))*0xbf58476d1ce4e5b9n);
        x = word((x ^ (x >> 27n))*0x94d049bb133111ebn);
        return Number((x ^ (x >> 31n)) >> 11n)*2**-53;
    }
    return () => {
        const base = vector(), noise = vector();
        for (let i=0;i<6000;i++) {
            const r = Math.sqrt(-2*Math.log1p(-uniform())), a = 2*Math.PI*uniform();
            base[i] = r*Math.cos(a)*(i%1500 < 300 ? 1 : .1);
            noise[i] = .4*r*Math.sin(a);
        }
        return {base,noise};
    };
}

const blocks = [];
for (let b=0;b<6000;b+=1500) for (let j=0;j<5;j++) {
    blocks.push({start:b+(j ? 300*j : 60),width:j ? 15 : 12,sd:j ? .1 : 1});
}

// Push complete dwells forward. Each prefix stays exactly as acquired.
function assigned(base,rotation) {
    assert.ok(Number.isInteger(rotation) && rotation>=0 && rotation<20);
    const r = vector();
    for (let b=0;b<6000;b+=1500) r.set(base.subarray(b,b+60),b);
    for (const {start,width} of blocks) for (let k=0;k<20;k++) {
        const dest = start+((k+rotation)%20)*width;
        r.fill(base[start+k*width],dest,dest+width);
    }
    return r;
}

function innovations(base,noise,arm) {
    assert.ok(arms.includes(arm));
    const out = noise.slice();
    if (arm==="clean") return out;
    for (const {start,width} of blocks) for (let k=0;k<20;k++) {
        const h = start+k*width;
        const sign = Math.sign(Math.abs(base[h])-Math.abs(base[h+1]));
        if (sign) out[h+6] = (arm==="positive" ? sign : -sign)*Math.abs(noise[h+6]);
    }
    return out;
}

function simulate(r,shock,clean) {
    const input=vector(), residual=vector(), shifted=clean ? vector() : null;
    for (let b=0;b<6000;b+=1500) {
        let v=shock[b], plant=0, act=0;
        for (let t=b;t<b+1500;t++) {
            const y = plant+v;
            act = .75*act+.25*clip(r[t]-.55*y);
            input[t] = act;
            plant = .65*plant+.7*act+.08*act*act;
            if (t===b+1499) break;
            const next = .8*v+.6*shock[t+1];
            if (t>=b+83) {
                const rhs = (plant+next)-.65*y-.7*act;
                residual[t] = rhs-.08*act*act;
                assert.ok(Math.abs(residual[t]-(next-.65*v))<1e-12,"true residual");
                if (clean) {
                    shifted[t] = rhs-.28*act*act;
                    assert.ok(Math.abs(shifted[t]-residual[t]+.2*act*act)<1e-12,"shift");
                }
            }
            v = next;
        }
    }
    return {input,residual,shifted};
}

function features(r,visit) {
    for (let b=0;b<6000;b+=1500) {
        let f=0, nominal=0, x=0;
        for (let t=b;t<b+1499;t++) {
            f = .75*f+.25*clip(r[t]);
            nominal = .75*nominal+.25*clip(r[t]-.55*x);
            x = .65*x+.7*nominal+.08*nominal*nominal;
            if (t>=b+83) visit(t,f*f,nominal*nominal);
        }
    }
}

// K is constant in cell 7. Fit only that pilot, updating centered
// cross-products online and orthogonalizing the two slope columns.
function pilot() {
    const draw = sampler(20270130);
    let n=0, x=0, y=0, d=0, xx=0, yy=0, xy=0, xd=0, yd=0;
    for (let p=0;p<128;p++) {
        const {base,noise} = draw(), r = assigned(base,0);
        const {input} = simulate(r,noise,false);
        features(r,(t,a,b)=>{
            const target = .2*input[t]**2, dx=a-x, dy=b-y;
            n++;
            x+=dx/n; y+=dy/n; d+=(target-d)/n;
            xx+=dx*(a-x); yy+=dy*(b-y); xy+=dx*(b-y);
            xd+=dx*(target-d); yd+=dy*(target-d);
        });
    }
    const rem = yy-xy/xx*xy;
    assert.ok(n===128*5664 && xx>0 && rem>0 && Number.isFinite(rem),"pilot rank");
    const c=(yd-xy/xx*xd)/rem, b=(xd-c*xy)/xx;
    const beta = [d-b*x-c*y,b,c];
    assert.ok(beta.every(Number.isFinite));
    return beta;
}

// S uses the entire transition mask. Local moments use lag 5 within
// the assigned dwell, retaining the first two starts in the orbit only.
function score(r,z,scale,{residual,shifted}) {
    let m=0, alt=0, d=0, l=0, h=0, n=0;
    for (let b=0;b<6000;b+=1500) for (let i=b+83;i<b+1499;i++) {
        m-=z[i]*residual[i];
        if (shifted) alt-=z[i]*shifted[i];
    }
    for (const {start,width,sd} of blocks) for (let k=0;k<20;k++) {
        const i = start+k*width;
        if (i%1500+5<83) continue;
        const x = r[i]/sd, u = residual[i+5]/.4;
        d-=(x*x-1)*u;
        l-=x*u;
        h-=(x*x-1)*(u*u-.3825);
        n++;
    }
    assert.equal(n,392);
    const s=m/scale;
    d/=n; l/=n; h/=n;
    const values=[s,s*s,d,d*d,l*l,h*h];
    if (shifted) values.push(alt/scale,(alt/scale)**2);
    return {values,moments:[s,d,l,h]};
}

// Separate first-panel check. Infer shocks on the sample clock, use
// latent residuals, and pull the raw source at each rotation directly.
function reference(base,noise,arm,beta,shock) {
    const e=vector(), u=vector(), a=vector();
    for (let b=0;b<6000;b+=1500) {
        let v=0, plant=0, act=0;
        for (let t=0;t<1500;t++) {
            const i=b+t, width=t<300 ? 12 : 15;
            let eta=noise[i];
            if (arm!=="clean" && t>=60 && t%width===6) {
                const x=Math.abs(base[i-6]), y=Math.abs(base[i-5]);
                if (x!==y) eta=((x>y)===(arm==="negative") ? -1 : 1)*Math.abs(eta);
            }
            assert.ok(eta===shock[i],"intervention time or sign");
            v = t ? .8*v+.6*eta : eta;
            if (t>=84) e[i-1]=v-.65*a[i-1];
            a[i]=v;
            const r=base[t<60 ? i : i-t%width];
            act+=.25*(clip(r-.55*(plant+v))-act);
            u[i]=act;
            plant=.65*plant+act*(.7+.08*act);
        }
    }
    const w=1/(.4**2*(1+.65**2-2*.65*.8));
    return Array.from({length:20},(_,j)=>{
        let q=0,m=0,c=0,L=0,D=0,H=0,count=0;
        for (let b=0;b<6000;b+=1500) {
            let f=0, act=0, x=0;
            for (let t=0;t<1500;t++) {
                const width=t<300 ? 12 : 15, offset=t<300 ? t-60 : t%300;
                const src=t<60 ? t : t-offset+width*((Math.floor(offset/width)+20-j)%20);
                const r=base[b+src];
                f+=.25*(clip(r)-f);
                act+=.25*(clip(r-.55*x)-act);
                x=.65*x+act*(.7+.08*act);
                if (t<83 || t>=1499) continue;
                const i=b+t, z=beta[0]+beta[1]*f*f+beta[2]*act*act;
                q+=w*z*z;
                m-=w*z*e[i];
                if (arm==="clean") c-=w*z*(e[i]-.2*u[i]**2);
                if (t%width===5) {
                    const value=t<300 ? r : 10*r, U=2.5*e[i];
                    L-=value*U;
                    D-=(value**2-1)*U;
                    H-=(value**2-1)*(U**2-(.6**2+.15**2));
                    count++;
                }
            }
        }
        assert.ok(count===392 && q>0 && Number.isFinite(q));
        const values=[m/Math.sqrt(q),m*m/q,D/count,(D/count)**2,(L/count)**2,(H/count)**2];
        if (arm==="clean") values.push(c/Math.sqrt(q),c*c/q);
        return values;
    });
}

function decisions(values) {
    assert.equal(values.length,20);
    const n=values[0].length;
    assert.ok((n===6 || n===8) && values.every(v=>v.length===n && v.every(Number.isFinite)));
    return values[0].map((x,k)=>values.slice(1).every(row=>row[k]<x));
}

function audit(values,ref) {
    const hits=decisions(values);
    assert.ok(ref.length===20 && ref.every(row=>row.length===hits.length && row.every(Number.isFinite)));
    let max=0;
    for (let k=0;k<hits.length;k++) {
        const rank=ref.filter(row=>row[k]>=ref[0][k]).length;
        assert.equal(hits[k],rank===1,"identity decision");
        for (let j=0;j<20;j++) {
            const error=Math.abs(values[j][k]-ref[j][k]);
            assert.ok(error<=1e-8*(1+Math.abs(ref[j][k])),"first-panel score");
            max=Math.max(max,error);
        }
    }
    return max;
}

function panel({base,noise},beta,verify=false) {
    assert.ok(base.length===6000 && noise.length===6000 && base.every(Number.isFinite)
              && noise.every(Number.isFinite) && beta.length===3 && beta.every(Number.isFinite));
    const actual=assigned(base,0);
    const shocks=arms.map(arm=>innovations(base,noise,arm));
    const records=shocks.map((v,k)=>simulate(actual,v,k===0));
    const rows=arms.map(arm=>({arm,values:[]}));
    const z=vector();
    for (let j=0;j<20;j++) {
        const r=j ? assigned(base,j) : actual;
        let energy=0;
        features(r,(i,x,y)=>{
            z[i]=beta[0]+beta[1]*x+beta[2]*y;
            energy+=z[i]**2;
        });
        const scale=Math.sqrt(.0612*energy);
        assert.ok(Number.isFinite(scale) && scale>0,"projection norm");
        for (let k=0;k<3;k++) {
            const result=score(r,z,scale,records[k]);
            rows[k].values.push(result.values);
            if (!j) rows[k].moments=result.moments;
        }
    }
    let checks=0, max_error=0;
    for (const [k,row] of rows.entries()) {
        row.bits=decisions(row.values);
        if (verify) {
            const ref=reference(base,noise,row.arm,beta,shocks[k]);
            max_error=Math.max(max_error,audit(row.values,ref));
            checks+=row.bits.length;
        }
    }
    if (verify) assert.equal(checks,20);
    return {rows,audit:{scores:20*checks,decisions:checks,max_error}};
}

function rate(bits,method,gate) {
    const count=bits.filter(Boolean).length, p=count/N, z=1.959963984540054;
    const den=1+z*z/N, center=(p+z*z/(2*N))/den;
    const radius=z/den*Math.sqrt((p*(1-p)+z*z/(4*N))/N);
    const pass=gate==="null" ? p>=.02 && p<=.08 : gate==="power" ? p>=.8 : null;
    return {method,count,rate:p,interval:[center-radius,center+radius],pass};
}
function paired(a,b) {
    const delta=a.map((x,i)=>Number(x)-Number(b[i]));
    const discordant=delta.filter(Boolean).length, change=delta.reduce((x,y)=>x+y,0)/N;
    return {discordant,change,se:Math.sqrt((discordant/N-change*change)/(N-1))};
}
function moment(data,method,arm) {
    let n=0, mean=0, ss=0;
    for (const x of data) {
        const d=x-mean;
        mean+=d/++n;
        ss+=d*(x-mean);
    }
    const se=Math.sqrt(ss/(N*(N-1)));
    assert.ok(Number.isFinite(mean) && Number.isFinite(se));
    const direction=arm==="negative" ? 1 : arm==="positive" ? -1 : 0;
    const target=method==="S" ? null : method==="D" ? direction*.6*(2/Math.PI)**1.5 : 0;
    return {method,mean,se,target,flag:target===null ? null : Math.abs(mean-target)>4*se};
}

function summarize(panels) {
    assert.equal(panels.length,N);
    for (const p of panels) {
        assert.ok(p.length===3 && p.every((r,i)=>r.arm===arms[i] && r.bits.length===(i ? 6 : 8)
            && r.bits.every(x=>typeof x==="boolean") && r.moments.length===4 && r.moments.every(Number.isFinite)));
    }
    const bits=(a,k)=>panels.map(p=>p[a].bits[k]);
    const changes=[];
    const truth=arms.map((arm,i)=>{
        const rates=methods.map((method,k)=>rate(bits(i,k),method,i ? null : "null"));
        const means=["S","D","L","H"].map((method,k)=>moment(panels.map(p=>p[i].moments[k]),method,arm));
        const contrasts=[[1,0],[3,2],[3,4],[3,5]].map(([a,b])=>({
            pair:[methods[a],methods[b]],...paired(bits(i,a),bits(i,b))
        }));
        if (i) methods.forEach((method,k)=>changes.push({arm,method,...paired(bits(i,k),bits(0,k))}));
        return {arm,rates,means,contrasts};
    });
    const power=[0,1].map(k=>rate(bits(0,6+k),methods[k],"power"));
    return {truth,changes,power,shifted_Q_minus_S:paired(bits(0,7),bits(0,6))};
}

function fixture() {
    const base=Float64Array.from({length:6000},(_,i)=>Math.sin(.19*(i+1))*(i%1500<300 ? 1 : .1));
    const noise=Float64Array.from({length:6000},(_,i)=>.4*Math.cos(.23*(i+1)));
    return panel({base,noise},[.002,.004,.19],true);
}

// Explicit replay of the spent draw only. No inputs from
// Julia or from an assessment report enter the calculations.
function replay(seed,record=()=>{}) {
    assert.equal(seed,20270211,"expected the registered spent seed");
    const beta=pilot(), draw=sampler(seed), panels=[];
    let first_audit;
    for (let i=0;i<N;i++) {
        const {rows,audit}=panel(draw(),beta,i===0);
        if (!i) first_audit=audit;
        record(i+1,rows);
        panels.push(rows.map(({arm,bits,moments})=>({arm,bits,moments})));
    }
    return {panels:N,beta,first_audit,...summarize(panels)};
}

module.exports={assigned,innovations,panel,pilot,sampler,audit,decisions,summarize,fixture,replay};
if (require.main===module) {
    assert.equal(process.argv.length,2,"no arguments accepted");
    console.log(fixture().audit);
}
