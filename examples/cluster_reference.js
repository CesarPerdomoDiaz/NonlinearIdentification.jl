"use strict";
// Closed-form two-visit reference for docs/cluster_check.md. No Julia inputs.
const {uniform,run,fit,errors} = require("./run_calibration_reference.js").balancedDesign(418122);
const panels = 1024;
function summary(x) {
  const n = x.length;
  const mean = x.reduce((s,v) => s+v,0)/n;
  const ss = x.reduce((s,v) => s+(v-mean)**2,0);
  return {n,mean,se:Math.sqrt(ss/(n*(n-1)))};
}
const hits = [[],[],[]], widths = [[],[],[]], issued = [], conditional = [];
let linear=0, failed=0, failedIssued=0, first;
function rank(scores,k) {
  return [...scores].sort((a,b) => a-b)[k-1];
}
for (let panel=0; panel<panels; ++panel) {
  const units = Array.from({length:26}, () => {
    const gain = 0.6 + 0.4*(uniform()-0.5);
    return [run(gain),run(gain)];
  });
  const flags = Array.from({length:20}, () => uniform()<0.05);
  const dev = units.slice(0,6);
  const cv = [false,true].map(q => dev.reduce((s,pair,i) => {
    const fold = fit(dev.filter((_,k) => i!==k).flat(),q);
    return s + (errors(fold,pair[0]).rmse+errors(fold,pair[1]).rmse)/2;
  },0)/6);
  const quadratic = cv[0] > cv[1]+0.001;
  if (!quadratic) ++linear;
  const f = fit(dev.flat(),quadratic);
  const visits = units.slice(6).map(pair => pair.map(d => errors(f,d).peak));
  const peaks = visits.map(pair => Math.max(...pair));
  // Interpolate at x=1000 using the three fitted cell means.
  const prediction = f[1] + 500*(f[2]-f[0]) + (quadratic ? 500000*(f[0]+f[2]-2*f[1]) : 0);
  if (flags.some(Boolean) && !(Math.abs(prediction)>3)) throw Error("fault did not trip limit");
  const faulty = peaks.map((v,i) => flags[i] ? Infinity : v);
  const radius = [rank(peaks.slice(0,19),18),rank(visits.slice(0,19).flat(),36),
                  rank(faulty.slice(0,19),18)];
  const ok = Number.isFinite(radius[2]);
  failed += +flags[19];
  failedIssued += +(ok && flags[19]);
  issued.push(+ok);
  for (let j=0; j<3; ++j) {
    const finite = Number.isFinite(radius[j]);
    const covered = finite && (j===2 ? faulty : peaks)[19] <= radius[j];
    hits[j].push(+covered);
    if (finite) widths[j].push(radius[j]);
    if (finite && j===2) conditional.push(+covered);
  }
  if (panel===0) first = {cv,radius,peak:peaks[19]};
}
console.log(JSON.stringify({first,linear,failed,failedIssued,issued:summary(issued),
  hits:hits.map(x => x.reduce((s,v) => s+v,0)),coverage:hits.map(summary),
  conditional:summary(conditional),widths:widths.map(summary)}));
if (Math.abs(summary(hits[0]).mean-.9)>4*Math.sqrt(.09/panels)) throw Error("coverage");
