// Run from any directory with Julia and Node.js on PATH, or set JULIA.
// Replays the locked synthetic panels only. No packages beyond Julia stdlibs.
"use strict";
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const path = require("node:path");
const root = path.dirname(__dirname);
const opts = {cwd: root, encoding: "utf8", env: {...process.env,
    JULIA_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1", JULIA_PKG_OFFLINE: "true"}};

function compare(julia, weights, outage) {
    const lines = julia.trim().split(/\r?\n/);
    const rows = weights.trim().split(/\r?\n/);
    assert.equal(rows.length, 24);
    assert.equal(lines.length, 29);
    let maxCosine = 0, maxWidth = 0;
    for (let i=0; i<24; ++i) {
        const a = lines[i].split(" "), b = rows[i].split(" ");
        const key = [String(1+Math.floor(i/3)), "FSM"[i%3]];
        assert.equal(a.length, 6);
        assert.equal(b.length, 6);
        assert.deepEqual(a.slice(0,2), key);
        assert.deepEqual(a.slice(0,5), b.slice(0,5), "rejection counts " + key);
        maxCosine = Math.max(maxCosine, Math.abs(Number(a[5])-Number(b[5])));
    }
    assert.ok(maxCosine < 1e-8, "projection cosine mismatch");
    assert.equal(lines[24], [outage.linear,outage.quadratic].join(" "));
    assert.equal(outage.rows.length,4);
    for (const [i,row] of outage.rows.entries()) {
        const a = lines[25+i].split(" ");
        assert.equal(a.length, 6);
        assert.equal(row.arm, ["independent","common","batches","shift"][i]);
        assert.deepEqual(a.slice(0,5), [row.arm,row.issued,row.incomplete,
            row.issuedIncomplete,row.hits].map(String), "outage counts " + row.arm);
        maxWidth = Math.max(maxWidth, Math.abs(Number(a[5])-row.width));
    }
    assert.ok(maxWidth < 1e-10, "mean half-width mismatch");
    return {maxCosine, maxWidth};
}

if (require.main === module) {
    const program = `
        include("examples/weighted_pilot.jl")
        include("examples/shared_outage.jl")
        p = WeightedPilot.study()
        WeightedPilot.validate(p)
        for c in 1:8, a in 1:3
            println(join((c,("F","S","M")[a],p.counts[:,a,c]...,p.cosine[a,c])," "))
        end
        s = SharedOutage.replay()
        println(s.linear," ",s.quadratic)
        for a in s.results
            println(join((a.arm,a.issued,a.incomplete,a.issued_incomplete,a.hits,a.halfwidth.mean)," "))
        end
    `;
    const julia = execFileSync(process.env.JULIA || "julia",
        ["--startup-file=no","--project=.","-O1","-e",program],opts);
    const run = name => execFileSync(process.execPath, ["examples/"+name+"_reference.js"],opts);
    console.log(compare(julia,run("weighted_pilot"),JSON.parse(run("shared_outage"))));
}
module.exports = {compare};
