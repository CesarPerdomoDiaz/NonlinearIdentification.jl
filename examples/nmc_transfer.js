// Public PyBatteryID files at the revision in docs/independent_transfer.md.
// No general object decoder. Never unpickle the data.
"use strict";
function check(ok,msg) { if(!ok) throw Error(msg); }
function readNmc(bytes,n) {
  check(bytes instanceof Uint8Array && [33900,14900].includes(n) &&
        bytes.length===547+24*n, 'NMC length');
  const v = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const match = (p,s) => check(Array.from(s).every((x,i) =>
    bytes[p+i]===x.charCodeAt(0)), 'NMC field '+p);
  match(0,'\x93NUMPY\x01\x00\x76\x00');
  match(128,'\x80\x03');
  match(319,'f8');
  match(339,'<');
  const block = (name,k,p) => {
    match(k,name);
    const m = p-(name==='time' ? 61 : 14);
    check(bytes[m]===77 && v.getUint16(m+1,true)===n, 'NMC shape');
    if (name!=='time') match(p-8,'\x68\x15');
    match(p-6,'\x89B');
    check(v.getUint32(p-4,true)===8*n,'NMC payload');
    const a = new Float64Array(n);
    for (let i=0;i<n;++i) {
      a[i] = v.getFloat64(p+8*i,true);
      check(Number.isFinite(a[i]),'NMC nonfinite '+name);
    }
    return a;
  };
  const time = block('time',280,367);
  const current = block('current',378+8*n,421+8*n);
  const voltage = block('voltage',432+16*n,475+16*n);
  for (let i=1;i<n;++i) check(time[i]-time[i-1]===1,'NMC clock');
  return {time,current,voltage};
}
function design({current:u,voltage:y}) {
  const rows=[];
  for(let i=3;i<y.length-4;i++) {
    const x=[1,y[i],y[i-1],y[i-2],u[i-1],u[i-2],u[i-3],u[i-1]*Math.abs(u[i-1])];
    rows.push({x,target:y[i+4],phase:(i-3)%4});
  }
  return rows;
}
// Incremental Givens QR on the augmented development design.
function fit(rows,p) {
  const R=Array.from({length:p},()=>new Float64Array(p+1));
  for(const {x,target} of rows) {
    const v=x.slice(0,p);
    v.push(target);
    for(let i=0;i<p;i++) {
      if(v[i]===0) continue;
      const r=R[i],h=Math.hypot(r[i],v[i]),c=r[i]/h,s=v[i]/h;
      for(let j=i;j<=p;j++) {
        const a=r[j],b=v[j];
        r[j]=c*a+s*b;
        v[j]=c*b-s*a;
      }
    }
  }
  const b=R.map(r=>r[p]);
  for(let j=p-1;j>=0;j--) {
    check(R[j][j]>1e-10,"rank");
    b[j]/=R[j][j];
    for(let i=0;i<j;i++) b[i]-=R[i][j]*b[j];
  }
  check(b.every(Number.isFinite),"coefficients");
  return b;
}
// Frozen independent one-sided Jacobi SVD of the development matrix.
const svd=[
  [.002908650790006224,.8473877538415174,.3013142787611676,-.15014853406465814,
   -.038928518824508845,.021785097378272236,-.006880306122385625],
  [.0031805855439486557,.8448297398186594,.30128461254019306,-.14763879908020025,
   -.032235691466213766,.021039325915396853,-.007013608913884161,-.012294543536779626]
];
const dot=(b,x)=>b.reduce((s,v,j)=>s+v*x[j],0);
function compare(rows,beta) {
  return beta.map((b,j)=>{
    let worst=0;
    for(const {x} of rows) worst=Math.max(worst,Math.abs(dot(b,x)-dot(svd[j],x)));
    check(worst<=1e-7,"SVD discrepancy");
    return worst;
  });
}
function prepare(dev) {
  const rows=design(readNmc(dev,33900));
  check(rows.length===33893,"development targets");
  const beta=[fit(rows,7),fit(rows,8)];
  return {beta,discrepancy:compare(rows,beta)};
}
function evaluate({beta},test) {
  const rows=design(readNmc(test,14900));
  check(rows.length===14893,"assessment targets");
  const discrepancy=compare(rows,beta);
  const results=["all",0,1,2,3].map(phase=>{
    const subset=rows.filter(r=>phase==="all" || r.phase===phase);
    const n=subset.length;
    const scores=["persistence","extrapolation","affine","signed"].map((method,j)=>{
      const a=subset.map(({x,target})=>{
        const y=j===0?x[1]:j===1?x[1]+4*(x[1]-x[2]):dot(beta[j-2],x);
        return Math.abs(y-target)*1000;
      }).sort((u,v)=>u-v);
      const rmse=Math.sqrt(dot(a,a)/n),mae=a.reduce((s,v)=>s+v,0)/n;
      check(Number.isFinite(rmse+mae),"forecast");
      return {method,rmse,mae,p99:a[Math.ceil(.99*n)-1]};
    });
    return {phase,n,scores};
  });
  return {discrepancy,results};
}
module.exports={prepare,evaluate};
if(require.main===module) {
  function load(file,sha) {
    const b=require("node:fs").readFileSync(require("node:path").join(process.argv[2],file));
    const hash=require("node:crypto").createHash("sha1").update("blob "+b.length+"\0").update(b);
    check(hash.digest("hex")===sha,"wrong Git blob "+file);
    return b;
  }
  const development=prepare(load("identification_data.npy","60f9178d00cc09fb4d75a12853d98bef7496cf75"));
  console.log(JSON.stringify(development));
  if(process.argv[3]==="--replay") {
    const validation=load("validation_data.npy","5ab441e79501df14c15e3493751972e0eafc5a74");
    console.log(JSON.stringify(evaluate(development,validation),null,2));
  }
}
