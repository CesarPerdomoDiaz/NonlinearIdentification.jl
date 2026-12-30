"use strict";
// Independent balanced-design oracle. Protocol in docs/run_calibration_check.md.
// Run with Node.js. The first panel is included to support Julia parity tests.
function balancedDesign(seed) {
  let state = seed;
  function uniform() {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  }

  function run(gain = 0.6 + 0.4 * (uniform() - 0.5)) {
    const x = Array.from({length:36}, (_,i) => i % 3 - 1);
    for (let i = x.length-1; i > 0; --i) {
      const j = Math.floor((i+1) * uniform());
      [x[i], x[j]] = [x[j], x[i]];
    }
    let noise = 0;
    const y = x.map(u => {
      noise = 0.8 * noise + 0.12 * (uniform() - 0.5);
      return gain*u + 0.035*u*u + noise;
    });
    return {gain, x, y};
  }

  function fit(records, quadratic) {
    const means = [0,0,0];
    for (const {x,y} of records)
      for (let i=0; i<x.length; ++i) means[x[i]+1] += y[i];
    for (let j=0; j<3; ++j) means[j] /= 12 * records.length;
    if (quadratic) return means;
    const intercept = (means[0] + means[1] + means[2])/3;
    const slope = (means[2] - means[0])/2;
    return [intercept-slope, intercept, intercept+slope];
  }

  function errors(f, {x,y}, shift=0) {
    let peak = 0, ss = 0;
    for (let i=0; i<x.length; ++i) {
      const e = y[i] + shift*x[i] - f[x[i]+1];
      peak = Math.max(peak, Math.abs(e));
      ss += e*e;
    }
    if (!Number.isFinite(ss)) throw Error("nonfinite path");
    return {peak, rmse:Math.sqrt(ss/x.length)};
  }

  return {uniform,run,fit,errors};
}

function study() {
  const seed = 418121, panels = 2048;
  const {run,fit,errors} = balancedDesign(seed);
  function summary(values) {
    const mean = values.reduce((a,b) => a+b, 0) / panels;
    const ss = values.reduce((a,b) => a+(b-mean)**2, 0);
    return {mean, se:Math.sqrt(ss/(panels*(panels-1)))};
  }
  const scenarios = ["matched", "gainShift", "sharedUnit"];
  const outcomes = scenarios.map(() => []);
  const widths = scenarios.map(() => []);
  let linear = 0, first;
  for (let panel=0; panel<panels; ++panel) {
    const dev = Array.from({length:6}, () => run());
    const cv = [false,true].map(q => dev.reduce((s,d,i) => {
      const train = dev.filter((_,k) => i !== k);
      return s + errors(fit(train,q),d).rmse;
    },0)/dev.length);
    const quadratic = cv[0] > cv[1] + 0.001;
    if (!quadratic) ++linear;
    const f = fit(dev,quadratic);
    const cal = Array.from({length:19}, () => run());
    const fresh = run();
    const shared = [cal[0], ...Array.from({length:18}, () => run(cal[0].gain))];
    const radius = rows => rows.map(d => errors(f,d).peak).sort((a,b)=>a-b)[17];
    const clean = radius(cal), repeated = radius(shared);
    const normal = errors(f,fresh).peak, shifted = errors(f,fresh,0.45).peak;
    const radii = [clean,clean,repeated], peaks = [normal,shifted,normal];
    if (panel === 0) first = {cv,quadratic,f,radii,peaks};
    scenarios.forEach((_,i) => {
      outcomes[i].push(Number(peaks[i] <= radii[i]));
      widths[i].push(radii[i]);
    });
  }
  const result = {};
  scenarios.forEach((name,i) => {
    const hits = outcomes[i];
    const difference = hits.map((v,k) => v - outcomes[0][k]);
    result[name] = {hits:hits.reduce((a,b)=>a+b,0), coverage:summary(hits),
                    halfWidth:summary(widths[i]), pairedChange:summary(difference)};
  });
  const tolerance = 4*Math.sqrt(0.9*0.1/panels);
  const passed = Math.abs(result.matched.coverage.mean-0.9) <= tolerance;
  return {seed,panels,linear,quadratic:panels-linear,first,result,tolerance,passed};
}

module.exports = {balancedDesign};
if (require.main === module) {
  const report = study();
  console.log(JSON.stringify(report,null,2));
  if (!report.passed) throw Error("matched coverage outside prespecified tolerance");
}
