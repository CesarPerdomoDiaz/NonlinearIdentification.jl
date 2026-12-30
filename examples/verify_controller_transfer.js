// Recompute an exactly identified linear special case independently via
// two-by-two cross moments. Use the same seeded noise and reference sequence.
// This explicit determinant calculation is only for the small test fixture.
"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
const records = fs.readFileSync(process.argv[2],"utf8").trim().split(/\r?\n/);
assert.equal(records.shift(),"rho,method,mean_a,mean_b,unstable_training,unstable_changed");
assert.equal(records.length,9);
let seed = 20261214;
function uniform() {
  seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
  return ((seed >>> 0) + 0.5) / 4294967296;
}
function normal() {
  return Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}
const a = 0.65, b = 0.7, g = 0.55, G = 2.2, s = 0.4;
function population(rho) {
  const f = a-b*g, c = -rho*b*g*s*s/(1-rho*f);
  const vx = (b*b+(b*g*s)**2-2*f*b*g*c)/(1-f*f);
  return a+(rho-a)*(c+s*s)/(vx+2*c+s*s);
}
// Sufficient cross moments for two instruments and two regressors.
function accumulate(m,z,w,y,u,target) {
  m[0]+=z*y; m[1]+=z*u; m[2]+=w*y; m[3]+=w*u;
  m[4]+=z*target; m[5]+=w*target;
}
function solve([p,q,r,t,v,w]) {
  const det=p*t-q*r;
  if (Math.abs(det)<1e-8*(p*p+q*q+r*r+t*t)) throw Error("near singular");
  return [(v*t-q*w)/det,(p*w-v*r)/det];
}
function run(rho) {
  let x=0, e=s*normal(), prev=0, older=0;
  const ls=Array(6).fill(0), iv=Array(6).fill(0), late=Array(6).fill(0);
  for (let i=-200;i<1500;i++) {
    const ref=normal(), y=x+e, u=ref-g*y;
    x=a*x+b*u;
    e=rho*e+s*Math.sqrt(1-rho*rho)*normal();
    if (i>=0) {
      accumulate(ls,y,u,y,u,x+e);
      accumulate(iv,ref,prev,y,u,x+e);
      accumulate(late,prev,older,y,u,x+e);
    }
    older=prev; prev=ref;
  }
  return [solve(ls),solve(iv),solve(late)];
}
for (const rho of [0,0.65,0.8]) {
  const runs=Array.from({length:1000},()=>run(rho));
  const avg=v=>v.reduce((s,x)=>s+x,0)/v.length;
  for (const j of [0,1,2]) {
    const fits=runs.map(r=>r[j]), unstable=k=>fits.filter(([A,B])=>Math.abs(A-k*B)>=1).length;
    const [p,method,A,B,train,changed] = records.shift().split(",");
    assert.equal(Number(p),rho);
    assert.equal(method,["ols","iv","late"][j]);
    assert.equal(Number(train),unstable(g));
    assert.equal(Number(changed),unstable(G));
    if (j===2) {
      assert.equal(A+B,"");
    } else {
      assert.ok(Math.abs(Number(A)-avg(fits.map(v=>v[0])))<1e-10);
      assert.ok(Math.abs(Number(B)-avg(fits.map(v=>v[1])))<1e-10);
      assert.ok(Math.abs(Number(A)-(j?a:population(rho)))<0.005);
    }
    console.log("Verified",rho,method,"unstable under new gain",changed);
  }
}
