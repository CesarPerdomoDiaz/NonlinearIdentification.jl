"use strict";
// Fabricated timestamps for arithmetic and ordering checks only.
const {analyze,read,replay}=require("./check_paced_online.js");
const P=1e6, n=2048;
function check(ok) { if(!ok) throw Error("trace regression"); }
function fixture(B,stall=false) {
  let now=0;
  const rows=[],duration={144:3*P,176:3*P+1,208:P,240:P+1};
  for(let t=129;t<=n;t++) {
    const due=(t-128)*P;
    now=Math.max(now,due);
    if(t%B===0) {
      const start=now;
      for(let k=t-B+1;k<=t;k++) {
        if(B===32) now+=stall ? (k===129 ? 18*P : 0) : 1;
        rows.push([0,k,start,now,stall ? 0 : now-start,k-5]);
      }
    }
    if(t%32===16) {
      const start=now;
      if(B===1) now+=duration[t]||0;
      rows.push([1,t,start,now,0,t-t%B-5]);
    }
  }
  return rows;
}
function expect(r,values) {
  check([r.p50,r.p95,r.p99,r.worst,r.misses,r.longest].every((v,i)=>v===values[i]));
}
const b=analyze(fixture(32),n,32),s=analyze(fixture(1),n,1);
check(b.deliveryGC===1920 && b.block.n===60 && b.age.n===1920);
expect(b.response,[16,31,32,32,0,0]);
expect(b.block,[32,32,32,32,0,0]);
expect(b.age,[15000017,30000002,31000001,31000001,0,0]);
check(b.bufferControl.misses===1860 && b.bufferControl.longest===31);
for(const k of ["queue","response","age","block"]) expect(s[k],[0,0,0,2000001,3,2]);
expect(s.publication,[0,P,3*P+1,3*P+1,3,2]);
check(s.pastTarget.misses===1 && s.pastTarget.longest===1);
function reject(B,edit) {
  const rows=fixture(B);
  edit(rows);
  try { analyze(rows,n,B); } catch { return; }
  throw Error("accepted corrupt trace");
}
for(const edit of [a=>a.pop(),a=>a.push(a[1]),a=>a[2]=a[1],a=>a[1][0]=2,
  a=>a[0][5]=139,a=>a[0][2]--,a=>a[2][2]++,a=>a[2][3]-=2,a=>a[2][4]=0,
  a=>a[1][5]++,a=>a[2][4]=1.5,a=>a[2][4]=2**53,a=>a[2][4]=-1]) reject(32,edit);
reject(1,a=>[a[15],a[16]]=[a[16],a[15]]);
reject(1,a=>a[17][2]=17*P);
reject(1,a=>a[0][3]--);

const burst=analyze(fixture(32,true),n,32);
expect(burst.block,[0,0,18*P,18*P,1,1]);
expect(burst.response,[0,0,18*P,18*P,32,32]);
expect(burst.age,[16*P,30*P,31*P,49*P,17,17]);
expect(burst.bufferControl,[16*P,30*P,31*P,49*P,1802,62]);
expect(burst.publication,[0,0,2*P,2*P,1,1]);

// Exercise the manifest with short stand-in files. Keep the two real
// 2048-sample parser inputs separate from the inventory/order test.
const header="kind,k,start_ns,finish_ns,gc_ns,nrows_after\n";
const csv=rows=>header+rows.map(row=>row.join(",")).join("\n")+"\n";
const original=fixture(32), changed=fixture(32);
changed[0][3]=20*P;
check(read(csv(original),n,32).pastTarget.misses===0);
check(read(csv(changed),n,32).pastTarget.misses===1);
const files=new Map(), manifest=[];
const hash=x=>require("node:crypto").createHash("sha256").update(x).digest("hex");
for(let i=1;i<=5;i++) for(const length of [2048,32768,262144]) {
  const modes=i%2===1?[1,32]:[32,1];
  for(const B of modes) {
    const name=[i,length,B].join("-")+".csv";
    const raw=length===2048 ? csv(fixture(B)) : name;
    files.set(name,raw);
    manifest.push(hash(raw)+"  "+name);
  }
}
function replayFixtures(lines,source=files) {
  const load=key=>{
    if(key==="verified") return lines.join("\n")+"\n";
    if(!source.has(key)) throw Error("missing "+key);
    return source.get(key);
  };
  return replay(load,hash,(raw,length,B)=>length===2048?read(raw,length,B):{n:length,B});
}
check(replayFixtures(manifest).length===30);
function mustFail(fn) {
  try { fn(); } catch { return; }
  throw Error("accepted corrupt inventory");
}
mustFail(()=>replayFixtures([]));
mustFail(()=>replayFixtures(manifest.slice(1)));
mustFail(()=>replayFixtures([manifest[1],manifest[0],...manifest.slice(2)]));
const stale=new Map(files);
stale.set("1-2048-32.csv",csv(changed));
mustFail(()=>replayFixtures(manifest,stale));
const partial=new Map(files);
partial.delete("5-262144-32.csv");
mustFail(()=>replayFixtures(manifest,partial));
