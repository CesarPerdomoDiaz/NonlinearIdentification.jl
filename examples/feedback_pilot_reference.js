// Independent reconstruction of the fixed study in docs/feedback_pilot.md.
// Uses only the earlier scalar simulator and rotation test, no Julia arrays.
"use strict";
const {reseed,sample,simulate,test,check}=require("./feedback_slow.js");

function energy(u) {
    let total=0;
    for (let k=0;k<6000;k+=1500)
        for (let i=k+83;i<k+1499;i++) total+=u[i]**4;
    return total;
}

function visit(seed,panels,action) {
    reseed(seed);
    for (let i=0;i<panels;i++) {
        const {independent,held,noise}=sample();
        let c=0;
        for (const r of [independent,held]) for (const shared of [true,false])
            for (const reset of [true,false]) {
                const record=(pole,shifts)=>simulate(r,noise,shared,reset,i===0,pole,shifts);
                const decide=(data,pole)=>test(r,[data],reset,pole,i===0);
                action(c++,record,decide);
            }
    }
}

const cases=Array.from({length:8},()=>({
    fast:0,slow:0,hits:Array(8).fill(0),discordant:Array(5).fill(0)
}));
visit(20270128,128,(c,record)=>{
    cases[c].fast+=energy(record(.75,[]).u);
    cases[c].slow+=energy(record(.98,[]).u);
});
const scale=cases.map(x=>Math.sqrt(x.fast/x.slow));
for (const x of cases) x.fast=x.slow=0;
visit(20270129,512,(c,record,decide)=>{
    const fast=record(.75,[0,.2]),slow=record(.98,[0,.2,.2*scale[c]]);
    const [fn,f]=decide(fast,.75),[sn,s,ss]=decide(slow,.98),[mn,m,ms]=decide(slow,.75);
    const x=cases[c];
    x.fast+=energy(fast.u);
    x.slow+=energy(slow.u);
    [fn,sn,mn,f,s,m,ss,ms].forEach((value,k)=>x.hits[k]+=value);
    [s-f,ss-s,s-m,ss-ms,ss-f].forEach((d,k)=>x.discordant[k]+=Math.abs(d));
});
for (const [i,x] of cases.entries()) {
    x.multiplier=scale[i];
    x.ratio=x.multiplier*Math.sqrt(x.slow/x.fast);
    check(Math.abs(x.ratio-1)<=.05,"unbalanced pilot");
}
console.log(JSON.stringify(cases,null,2));

// Locked Julia tables, transposed into one row per experimental cell.
// The reference above never reads these values during simulation.
const expected=[
    [30,30,30,52,29,30,101,37,  71,86,57,116,123],
    [30,30,30,52,29,30,101,37,  71,86,57,116,123],
    [13,29,13,124,28,13,64,26,  140,54,39,76,148],
    [13,28,13,124,27,13,63,26,  139,52,38,75,149],
    [24,25,24,205,54,28,359,123,  203,309,76,326,278],
    [24,25,24,205,55,28,359,123,  204,308,77,326,278],
    [26,21,26,375,35,30,335,114,  354,300,59,315,212],
    [26,22,26,375,38,30,337,114,  351,299,62,317,214]
];
for (const [i,x] of cases.entries()) {
    const row=[...x.hits,...x.discordant];
    check(row.every((v,k)=>v===expected[i][k]),"rejection or discordance mismatch in cell "+(i+1));
}
