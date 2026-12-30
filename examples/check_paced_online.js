// Independent raw-trace replay. See docs/paced_online.md.
"use strict";
const P=1e6;
const header="kind,k,start_ns,finish_ns,gc_ns,nrows_after";
function check(ok,msg) { if(!ok) throw Error(msg); }
function describe(values,limit) {
  let misses=0,longest=0,streak=0;
  for(const x of values) {
    if(x>limit) { misses++; longest=Math.max(longest,++streak); }
    else streak=0;
  }
  const a=values.slice().sort((x,y)=>x-y), n=a.length;
  const [p50,p95,p99,worst]=[50,95,99,100].map(q=>a[Math.ceil(n*q/100)-1]);
  return {n,p50,p95,p99,worst,limit,misses,longest};
}
function analyze(rows,n,B) {
  check([2048,32768,262144].includes(n) && [1,32].includes(B),"case");
  check(rows.length===n-128+(n-128)/32,"length");
  let j=0,last=0,deliveryGC=0,publicationGC=0;
  const queue=[],response=[],age=[],block=[],publication=[],snapshotQueue=[];
  function event(kind,k,due,prefix,sameStart) {
    const row=rows[j++];
    check(row.length===6 && row.every(x=>Number.isSafeInteger(x)&&x>=0),"integers");
    const [tag,index,start,end,gc,count]=row;
    check(tag===kind && index===k && count===prefix,"event "+j);
    check(start>=due && end>=start && end>=last,"clock "+j);
    check(sameStart===undefined ? start>=last : start===sameStart,"FIFO "+j);
    last=end;
    return {start,end,gc};
  }
  for(let t=129;t<=n;t++) {
    const due=(t-128)*P;
    if(t%B===0) {
      let start,gc=0;
      for(let k=t-B+1;k<=t;k++) {
        const r=event(0,k,due,k-5,start);
        start=r.start;
        check(r.gc>=gc,"GC order");
        gc=r.gc;
        response.push(r.end-due);
        age.push(r.end-(k-128)*P);
      }
      deliveryGC+=gc;
      queue.push(start-due);
      block.push(last-due);
    }
    if(t%32===16) {
      const r=event(1,t,due,t-t%B-5);
      snapshotQueue.push(r.start-due);
      publication.push(r.end-due);
      publicationGC+=r.gc;
    }
  }
  check(j===rows.length && Number.isSafeInteger(deliveryGC+publicationGC),"totals");
  return {n,B,deliveryGC,publicationGC,queue:describe(queue,P),
    age:describe(age,B*P),bufferControl:describe(age,P),response:describe(response,P),
    block:describe(block,P),snapshotQueue:describe(snapshotQueue,P),
    publication:describe(publication,P),pastTarget:describe(publication,3*P)};
}
function read(csv,n,B) {
  const lines=csv.trimEnd().split(/\r?\n/);
  check(lines.shift()===header,"schema");
  return analyze(lines.map(line=>line.split(",").map(x=>/^\d+$/.test(x)?+x:NaN)),n,B);
}
// Check raw bytes and schedule order before releasing any summaries.
// Keep only one trace in memory at a time.
function replay(load,digest,parse=read) {
  const manifest=load("verified").toString("utf8").trimEnd().split(/\r?\n/), out=[];
  check(manifest.length===30,"incomplete manifest");
  for(let i=1;i<=5;i++) for(const n of [2048,32768,262144]) for(const b of (i%2?[1,32]:[32,1])) {
    const name=[i,n,b].join("-")+".csv", raw=load(name);
    check(manifest[out.length]===digest(raw)+"  "+name,"checksum "+name);
    out.push({repeat:i,...parse(raw.toString("utf8"),n,b)});
  }
  return out;
}
module.exports={analyze,read,replay};
if(require.main===module) {
  const fs=require("node:fs"),dir=process.argv[2];
  const hash=s=>require("node:crypto").createHash("sha256").update(s).digest("hex");
  const results=replay(name=>fs.readFileSync(dir+"/"+name),hash);
  for(const row of results) console.log(JSON.stringify(row));
}
