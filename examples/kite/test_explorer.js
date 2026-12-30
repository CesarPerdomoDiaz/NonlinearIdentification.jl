// Test the offline viewer from the package root with Node and no dependencies.
// Run only on a trusted local build of explore.template.html.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2], "utf8");
const code = html.match(/<script>([\s\S]+)<\/script>/)[1];
const ids = ["a","b","h","av","bv","wins","chart","reading","delta","rows"];
const nodes = Object.fromEntries(ids.map(id => [id, {
    value: id === "h" ? "0" : "",
    add() {},
    addEventListener(event, handler) { this.fire = handler; }
}]));
const ctx = {document: {getElementById: id => nodes[id]}, Option: function() {}};
vm.runInNewContext(code, ctx);
assert.equal(nodes.wins.textContent, "22 / 22");
assert.ok(nodes.reading.textContent.includes("5.62%"));

const rows = fs.readFileSync(__dirname + "/final-cycle-scores.csv", "utf8")
    .trim().split(/\r?\n/).slice(1).map(l => l.split(","));
const series = (model, h) => rows.filter(r => r[0] === model && r[2] === h)
    .sort((a,b) => Number(a[1])-Number(b[1])).map(r => Number(r[5]));
const families = new Set(rows.map(r => r[0]));
const horizons = new Set(rows.map(r => r[2]));
const average = values => (values.reduce((x,y) => x+y) / 22).toFixed(5);
let count = 0;
for (const a of families) for (const b of families) for (const h of horizons) {
    const A = series(a,h), B = series(b,h);
    nodes.a.value = a;
    nodes.b.value = b;
    nodes.h.value = h;
    nodes.h.fire();
    assert.equal(nodes.av.textContent, average(A));
    assert.equal(nodes.bv.textContent, average(B));
    assert.equal(nodes.wins.textContent, A.filter((v,i) => v < B[i]).length + " / 22");
    assert.equal(nodes.chart.innerHTML.split("<circle ").length-1, 44);
    assert.equal(nodes.rows.innerHTML.split("<tr>").length-1, 22);
    count++;
}
assert.equal(count, 605);
console.log(count, "model and horizon combinations passed");
