// node examples/feedback_slow.js
// Protocol docs/feedback_budget.md. Synthetic Monte Carlo, zero-based indices.
"use strict";
const panels=512, windowSize=1500, n=4*windowSize, plantPole=.98;
const check=(x,msg)=>{ if (!x) throw Error(msg); };
const clip=x=>Math.min(1,Math.max(-1,x));
const zeros=()=>new Float64Array(n);
let state=20270127n;
function uniform() {
    // SplitMix64, same draw order as the earlier fixed-budget experiment.
    state=BigInt.asUintN(64,state+0x9e3779b97f4a7c15n);
    let z=BigInt.asUintN(64,(state^(state>>30n))*0xbf58476d1ce4e5b9n);
    z=BigInt.asUintN(64,(z^(z>>27n))*0x94d049bb133111ebn);
    return Number((z^(z>>31n))>>11n)/2**53;
}

function reseed(seed) {
    state=BigInt(seed);
}

function sample() {
    const independent=zeros(),held=zeros(),noise=zeros();
    for (let i=0;i<n;i++) {
        const t=i%windowSize,g=Math.sqrt(-2*Math.log1p(-uniform())),a=2*Math.PI*uniform();
        noise[i]=.4*g*Math.sin(a);
        independent[i]=g*Math.cos(a)*(t<300 ? 1 : .1);
        held[i]=independent[t<60 ? i : i-t%(t<300 ? 12 : 15)];
    }
    return {independent,held,noise};
}

// Permutations for one window, applied diagonally across all four.
const rotations=Array.from({length:20},(_,j)=>{
    const map=Uint16Array.from({length:windowSize},(_,i)=>i);
    for (let end=300;end<=windowSize;end+=300) {
        const size=end===300 ? 240 : 300;
        for (let k=0;k<size;k++) map[end-size+k]=end-size+(k+size-j*size/20)%size;
    }
    return map;
});
for (const [j,p] of rotations.entries()) for (let i=0;i<windowSize;i++) {
    check(i<60 ? p[i]===i : p[i]>=60 && Math.floor(i/300)===Math.floor(p[i]/300)
        && (p[i]-i)%(i<300 ? 12 : 15)===0,"pilot or hold changed");
    for (let k=0;k<20;k++) check(rotations[k][p[i]]===rotations[(j+k)%20][i],"group action");
}

function pilot(r,cmd) {
    let best=-1,lag=-1;
    for (let j=0;j<=21;j+=3) {
        let u=0,v=0;
        for (let t=21;t<60;t++) { u+=cmd[t]; v+=r[t-j]; }
        let a=0,b=0,c=0;
        for (let t=21;t<60;t++) {
            const x=cmd[t]-u/39,y=r[t-j]-v/39;
            a+=x*x; b+=x*y; c+=y*y;
        }
        check(a>0 && c>0,"pilot rank");
        const score=Math.abs(b)/Math.sqrt(a*c);
        if (score>best) { best=score; lag=j; }
    }
    return lag;
}

function simulate(r,noise,shared,reset,audit,pole=plantPole,shifts=[0,.2]) {
    const u=zeros(),y=zeros(),e=zeros(),cmd=zeros();
    let x=0,act=0,ar=0;
    for (let i=0;i<n;i++) {
        const t=i%windowSize;
        if (!i || (reset && !t)) { x=act=0; ar=noise[i]; }
        else ar=.8*ar+.6*noise[i];
        e[i]=ar*(shared && t>=300 ? .1 : 1);
        y[i]=x+e[i];
        cmd[i]=clip(r[i]-.55*y[i]);
        act=pole*act+(1-pole)*cmd[i];
        u[i]=act;
        x=.65*x+.7*act+.08*act**2;
    }
    if (audit) {
        const length=reset ? windowSize : n;
        for (let start=0;start<n;start+=length) {
            let input=0,level=0,sensor=noise[start];
            for (let i=start;i<start+length;i++) {
                if (i!==start) sensor=.8*sensor+.6*noise[i];
                const obs=level+sensor*(shared && i%windowSize>=300 ? .1 : 1);
                input+=(clip(r[i]-.55*obs)-input)*(1-pole);
                check(Math.abs(input-u[i])+Math.abs(obs-y[i])<1e-12,"state replay");
                level=.65*level+input*(.7+.08*input);
            }
        }
    }
    const lag=pilot(r,cmd);
    const candidates=shifts.map(shift=>{
        const weighted=zeros(),weight=zeros();
        for (let start=0;start<n;start+=windowSize) {
            let sum=0;
            for (let i=start+83;i<start+1499;i++) {
                const err=y[i+1]-.65*y[i]-.7*u[i]-.08*u[i]**2;
                check(Math.abs(err-e[i+1]+.65*e[i])<1e-12,"structural identity");
                weighted[i]=err-shift*u[i]**2;
                sum+=weighted[i]**2;
            }
            for (let k=0;k<5;k++) {
                const first=start+(k ? 300*k-1 : 83),end=start+300*(k+1)-1;
                let local=0;
                for (let i=first;i<end;i++) local+=weighted[i]**2;
                const w=sum===0 ? 1 : 1/Math.max(local/(end-first),.0001*sum/1416);
                for (let i=first;i<end;i++) { weight[i]=w; weighted[i]*=w; }
            }
        }
        return {weighted,weight};
    });
    return {u,lag,candidates};
}

// Hold plant outputs, pilot lag and candidate weights fixed across rotations.
function test(r,records,reset,pole,audit) {
    const lag=records[0].lag;
    check(records.every(record=>record.lag===lag),"common prefix");
    const candidates=records.flatMap(record=>record.candidates);
    const scores=candidates.map(()=>new Float64Array(20));
    const signal=zeros();
    for (const [j,map] of rotations.entries()) {
        let f=0;
        for (let start=0;start<n;start+=windowSize) {
            if (reset) f=0;
            for (let t=0;t<windowSize;t++) {
                f=pole*f+(1-pole)*clip(r[start+map[t]]);
                signal[start+t]=f*f;
            }
        }
        if (audit) {
            const length=reset ? windowSize : n;
            for (let start=0;start<n;start+=length) {
                let v=0;
                for (let i=start;i<start+length;i++) {
                    const t=i%windowSize;
                    v+=(clip(r[i-t+map[t]])-v)*(1-pole);
                    check(Math.abs(v*v-signal[i])<1e-12,"filter replay");
                }
            }
        }
        for (let k=0;k<candidates.length;k++) {
            const {weighted,weight}=candidates[k];
            let m=0,q=0;
            for (let b=0;b<n;b+=windowSize) for (let i=b+83;i<b+1499;i++) {
                const z=signal[i-lag];
                m+=z*weighted[i]; q+=z*z*weight[i];
            }
            scores[k][j]=m*m/q;
            check(q>0 && Number.isFinite(q) && Number.isFinite(scores[k][j]),"rank");
        }
    }
    return scores.map(s=>Number(s[0]>Math.max(...s.subarray(1))));
}

function wilson(hits) {
    const z=1.959963984540054,p=hits/panels;
    const c=hits+z*z/2,h=z*Math.sqrt(hits*(1-p)+z*z/4);
    return {hits,lo:(c-h)/(panels+z*z),hi:(c+h)/(panels+z*z)};
}
function pair() { return {reset:0,continuous:0,resetOnly:0,continuousOnly:0}; }
function add(pair,a,b) {
    pair.reset+=a; pair.continuous+=b;
    pair.resetOnly+=a*(1-b); pair.continuousOnly+=b*(1-a);
}
function report(x) {
    const d=(x.reset-x.continuous)/panels,discordant=x.resetOnly+x.continuousOnly;
    check(x.resetOnly-x.continuousOnly===x.reset-x.continuous,"pairing");
    return {...x,reset:wilson(x.reset),continuous:wilson(x.continuous),
        discordant,delta:d,se:Math.sqrt((discordant/panels-d*d)/(panels-1))};
}

module.exports={reseed,sample,simulate,test,check};
if (require.main===module) runSlow();

function runSlow() {
const cells=[];
for (const dwell of ["independent","held"]) for (const sensor of ["shared","stationary"]) {
    cells.push({dwell,sensor,boundary:[0,0],filters:[plantPole,.75].map(pole=>
        ({pole,null:pair(),detection:pair()}))});
}
for (let panel=0;panel<panels;panel++) {
    const data=sample();
    for (const [mode,r] of [data.independent,data.held].entries()) {
        const run=reset=>[true,false].map(shared=>simulate(r,data.noise,shared,reset,!panel));
        const a=run(true),b=run(false);
        for (let k=0;k<2;k++) {
            const cell=cells[2*mode+k];
            check(a[k].lag===b[k].lag,"arm lag");
            for (let i=windowSize;i<n;i+=windowSize) {
                cell.boundary[0]+=(a[k].u[i]-b[k].u[i])**2;
                cell.boundary[1]+=(a[k].u[i+83]-b[k].u[i+83])**2;
            }
        }
        for (let j=0;j<2;j++) {
            const pole=cells[0].filters[j].pole;
            const x=test(r,a,true,pole,!panel),y=test(r,b,false,pole,!panel);
            for (let k=0;k<2;k++) {
                const row=cells[2*mode+k].filters[j];
                add(row.null,x[2*k],y[2*k]);
                add(row.detection,x[2*k+1],y[2*k+1]);
            }
        }
    }
}
for (const cell of cells) {
    cell.boundary=cell.boundary.map(ss=>Math.sqrt(ss/(panels*3)));
    for (const row of cell.filters) {
        if (row.pole===plantPole) for (const arm of ["reset","continuous"]) {
            const p=row.null[arm]/panels;
            row[arm]={nullPass:p>=.02 && p<=.08,detectionPass:row.detection[arm]/panels>=.8};
        }
        row.null=report(row.null);
        row.detection=report(row.detection);
    }
}
console.log(JSON.stringify({seed:20270127,panels,plantPole,cells},null,2));
}
