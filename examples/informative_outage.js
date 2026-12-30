"use strict";
// Paired synthetic panels only. Hidden scores never repair missing records.
const {balancedDesign} = require("./run_calibration_reference.js");
const seed = 418124, panels = 2048, q = .95;
function check(ok,msg) { if (!ok) throw Error(msg); }
function summary(xs) {
  const n = xs.length, mean = xs.reduce((a,b)=>a+b,0)/n;
  const se = Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/(n*(n-1)));
  check(Number.isFinite(se),"empty or nonfinite summary");
  return {mean,se};
}
function verify(count,p) {
  check(Math.abs(count-panels*p)<=4*Math.sqrt(panels*p*(1-p)),"analytic gate");
}
function score(peaks,mask,strict) {
  const cal = peaks.slice(0,19).map((v,i)=>mask[i]?Infinity:v);
  const incomplete = mask[19];
  const radius = cal.slice().sort((a,b)=>a-b)[17];
  const issued = Number.isFinite(radius) && !(strict && cal.includes(Infinity));
  if (!issued) return {issued,incomplete,hit:false,latent:false};
  const covered = peaks[19]<=radius;
  check(covered===(cal.filter(x=>x<peaks[19]).length<18),"rank mismatch");
  return {issued,incomplete,radius,hit:covered&&!incomplete,latent:covered&&incomplete};
}
function report(rows) {
  const issued = rows.filter(r=>r.issued);
  const hits = rows.filter(r=>r.hit).length;
  return {issued:issued.length,incomplete:rows.filter(r=>r.incomplete).length,
    issuedIncomplete:issued.filter(r=>r.incomplete).length,hits,
    latentHits:issued.filter(r=>r.latent).length,
    issuance:summary(rows.map(r=>+r.issued)),operational:summary(rows.map(r=>+r.hit)),
    conditional:summary(issued.map(r=>+r.hit)),width:summary(issued.map(r=>r.radius))};
}
function study() {
  const {uniform,run,fit,errors} = balancedDesign(seed);
  const arms = {clean:[],independent:[],informative:[],shift:[]};
  let linear=0;
  for (let k=0;k<panels;k++) {
    const units = Array.from({length:26},()=>{
      const gain=.6+.4*(uniform()-.5);
      return [run(gain),run(gain)];
    });
    const dev=units.slice(0,6), roster=units.slice(6);
    const independent=roster.map(()=>uniform()<.05);
    const informative=roster.map(pair=>Math.abs(pair[0].gain-.6)>.19);
    const masks={clean:Array(20).fill(false),independent,informative,
      shift:[...informative.slice(0,19),false]};
    const cv=[false,true].map(qd=>dev.reduce((s,pair,i)=>{
      const m=fit(dev.filter((_,j)=>i!==j).flat(),qd);
      return s+(errors(m,pair[0]).rmse+errors(m,pair[1]).rmse)/12;
    },0));
    const quadratic=cv[0]>cv[1]+.001;
    linear+=+!quadratic;
    const model=fit(dev.flat(),quadratic);
    check(model.every(v=>Math.abs(v)<=3),"forecast limit");
    const peaks=roster.map(pair=>Math.max(...pair.map(d=>errors(model,d).peak)));
    for (const [arm,mask] of Object.entries(masks)) {
      const a=score(peaks,mask,true), b=score(peaks,mask,false);
      check(!a.issued||(b.issued&&a.radius===b.radius&&a.hit===b.hit),"nesting");
      arms[arm].push({a,b});
    }
  }
  const results={};
  for (const [arm,rows] of Object.entries(arms)) {
    const strict=report(rows.map(r=>r.a)), conservative=report(rows.map(r=>r.b));
    const clean=arm==="clean";
    verify(strict.issued,clean?1:q**19);
    verify(conservative.issued,clean?1:2*q**19);
    if (arm!=="shift") {
      verify(strict.hits,clean ? .9 : .9*q**20);
      verify(conservative.hits,clean ? .9 : (.9+18/19)*q**20);
    }
    results[arm]={strict,conservative,
      extraHits:summary(rows.map(({a,b})=>b.hit-a.hit)),
      extraIssued:summary(rows.map(({a,b})=>b.issued-a.issued))};
  }
  return {seed,panels,linear,quadratic:panels-linear,results};
}
module.exports={study};
if (require.main===module) console.log(JSON.stringify(study(),null,2));
