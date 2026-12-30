// Standalone synthetic checks for the independent Node replay. No assessment draws.
"use strict";
const assert=require("node:assert/strict");
const A=require("./assignment_dependence.js");

function close(x,y,tol=1e-10) {
    assert.ok(Number.isFinite(x) && Number.isFinite(y) && Math.abs(x-y)<=tol*(1+Math.abs(y)),
              "unequal numbers "+x+" vs "+y);
}

// Check all 20 rates, 25 paired comparisons, 12 identity moments, Wilson
// endpoints, errors, flags and pilot coefficients. Each implementation
// reports its own within-language audit discrepancy.
function compareReports(a,b) {
    for (const r of [a,b]) {
        assert.equal(r.panels,256);
        assert.equal(r.beta.length,3);
        assert.equal(r.first_audit.scores,400);
        assert.equal(r.first_audit.decisions,20);
        assert.ok(Number.isFinite(r.first_audit.max_error) && r.first_audit.max_error>=0);
        assert.equal(r.truth.length,3);
        assert.equal(r.changes.length,12);
        assert.equal(r.power.length,2);
        for (const arm of r.truth) {
            assert.equal(arm.rates.length,6);
            assert.equal(arm.means.length,4);
            assert.equal(arm.contrasts.length,4);
        }
    }
    let counts=0, discordances=0, means=0, maxError=0;
    function compare(x,y,key) {
        if (Array.isArray(x)) {
            assert.ok(Array.isArray(y) && x.length===y.length);
            x.forEach((v,i)=>compare(v,y[i],key));
        } else if (x!==null && typeof x==="object") {
            assert.deepEqual(Object.keys(x).sort(),Object.keys(y).sort());
            for (const k of Object.keys(x)) if (k!=="max_error") compare(x[k],y[k],k);
        } else if (typeof x==="number") {
            if (key==="count" || key==="discordant") {
                assert.equal(x,y);
                if (key==="count") counts++;
                else discordances++;
            } else {
                if (key==="mean") means++;
                close(x,y,key==="beta" ? 1e-12 : 1e-10);
                maxError=Math.max(maxError,Math.abs(x-y));
            }
        } else assert.equal(x,y);
    }
    compare(a,b);
    assert.deepEqual([counts,discordances,means],[20,25,12]);
    return {counts,discordances,means,maxError};
}

// Deterministic flags and dyadic moments, independent of plant simulation.
function invented() {
    const rows=[];
    for (let i=1;i<=256;i++) {
        rows.push(["clean","negative","positive"].map((arm,a)=>{
            const j=a+1, bits=[], moments=[];
            for (let k=1;k<=6;k++) bits.push((3*i+7*k+11*j)%29<k+j);
            if (!a) for (let k=1;k<=2;k++) bits.push((i+2*k)%5<k+2);
            for (let k=1;k<=4;k++) moments.push((((i+5*k-2*j)%21+21)%21-10)/16);
            return {arm,bits,moments};
        }));
    }
    return {panels:256,beta:[.002,.004,.19],first_audit:A.fixture().audit,...A.summarize(rows)};
}

function test() {
    const n=6000, range=Float64Array.from({length:n},(_,i)=>i);
    const held=A.assigned(range,0);
    for (let j=0;j<20;j++) {
        const r=A.assigned(range,j);
        for (let i=0;i<n;i++) {
            const t=i%1500, w=t<300 ? 12 : 15, offset=t<300 ? t-60 : t%300;
            const source=t<60 ? i : i-offset+w*((Math.floor(offset/w)+20-j)%20);
            assert.equal(r[i],source);
        }
        assert.deepEqual(A.assigned(r,7),A.assigned(range,(j+7)%20));
    }
    const noise=range.map(i=>i%2 ? -.4 : .4);
    const base=range.map(i=>i%17-8);
    base[60]=9; base[61]=-9;
    const neg=A.innovations(base,noise,"negative"), pos=A.innovations(base,noise,"positive");
    let touched=0;
    for (let i=0;i<n;i++) {
        const t=i%1500, event=t>=60 && t%(t<300 ? 12 : 15)===6;
        if (event) touched++;
        if (event && Math.abs(base[i-6])!==Math.abs(base[i-5])) {
            assert.equal(neg[i],Math.abs(base[i-6])>Math.abs(base[i-5]) ? -.4 : .4);
            assert.equal(pos[i],-neg[i]);
        } else assert.ok(neg[i]===noise[i] && pos[i]===noise[i]);
    }
    assert.equal(touched,400);
    assert.deepEqual(A.innovations(held,noise,"negative"),noise);
    assert.deepEqual(A.innovations(base,noise,"clean"),noise);
    assert.throws(()=>A.innovations(base,noise,"bad"));
    assert.throws(()=>A.assigned(base,20));
    assert.throws(()=>A.panel({base,noise},[0,0,0]));
    assert.throws(()=>A.panel({base,noise:noise.slice(1)},[1,2,3]));
    assert.throws(()=>A.replay(0));

    const values=Array.from({length:20},()=>Array(6).fill(-2));
    assert.ok(A.decisions(values).every(v=>!v));
    const ref=values.map(row=>row.slice());
    values[0][2]+=Number.EPSILON;
    assert.throws(()=>A.audit(values,ref),/decision/);
    values[0][2]=-2;
    values[19][2]-=2.9e-8;
    A.audit(values,ref);
    values[19][2]-=2e-9;
    assert.throws(()=>A.audit(values,ref),/score/);
    values[19][2]=NaN;
    assert.throws(()=>A.decisions(values));
    const fixture=A.fixture();
    assert.equal(fixture.audit.scores,400);
    assert.equal(fixture.audit.decisions,20);
    const a=range.map(i=>Math.sin(.19*(i+1))*(i%1500<300 ? 1 : .1));
    const b=range.map(i=>-.4*Math.cos(.23*(i+1)));
    const flipped=A.panel({base:a,noise:b},[.002,.004,.19],true);
    for (let j=0;j<20;j++) for (let k=0;k<6;k++) {
        close(fixture.rows[1].values[j][k],(k===0 || k===2 ? -1 : 1)*flipped.rows[2].values[j][k]);
    }
    const beta=A.pilot();
    [.002167717516033558,.004302071371243642,.18830827236439035].forEach((x,i)=>close(beta[i],x,1e-12));
    const report=invented();
    compareReports(report,report);
    for (const corrupt of [
        r=>r.truth[2].rates[5].count++, r=>r.changes[0].discordant++,
        r=>r.shifted_Q_minus_S.se+=.1, r=>r.power[1].pass=!r.power[1].pass,
        r=>r.truth[1].means[1].mean+=.01, r=>r.truth.reverse(), r=>r.truth[0].contrasts.pop()
    ]) {
        const bad=JSON.parse(JSON.stringify(report));
        corrupt(bad);
        assert.throws(()=>compareReports(report,bad));
    }
    console.log("Assignment dependence fixtures passed",fixture.audit);
}

module.exports={invented,compareReports};
if (require.main===module) test();
