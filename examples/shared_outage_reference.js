"use strict";
// Independent complete-case cell means, with closed-form eligibility masks.
const {uniform,run,fit,errors} = require("./run_calibration_reference.js").balancedDesign(418123);
const rows = ["independent","common","batches","shift"].map(arm =>
  ({arm,issued:0,incomplete:0,issuedIncomplete:0,hits:0,width:0}));
let linear=0;
for (let panel=0; panel<1024; ++panel) {
  const units = Array.from({length:26}, () => {
    const gain = .6+.4*(uniform()-.5);
    return [run(gain),run(gain)];
  });
  const available = Array.from({length:20}, () => uniform()>=.05);
  const dev = units.slice(0,6);
  const loss = [false,true].map(q => dev.reduce((sum,pair,i) => {
    const predictor = fit(dev.filter((_,k)=>i!==k).flat(),q);
    return sum+pair.reduce((acc,d)=>acc+errors(predictor,d).rmse,0)/12;
  },0));
  const quadratic = loss[0]>loss[1]+.001;
  linear += +!quadratic;
  const model = fit(dev.flat(),quadratic);
  const peak = pair => Math.max(...pair.map(d=>errors(model,d).peak));
  const radius = units.slice(6,25).map(peak).sort((a,b)=>a-b)[17];
  const issue = [available.slice(0,19).every(Boolean),available[0],available[0],true];
  const complete = [available[19],available[0],available[19],available[19]];
  rows.forEach((r,i)=>{
    r.incomplete += +!complete[i];
    if (!issue[i]) return;
    r.issued++;
    r.width += radius;
    r.issuedIncomplete += +!complete[i];
    if (complete[i] && peak(units[25])<=radius) r.hits++;
  });
}
for (const r of rows) r.width /= r.issued;
console.log(JSON.stringify({linear,quadratic:1024-linear,rows},null,2));
