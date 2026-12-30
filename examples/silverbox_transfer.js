// node examples/silverbox_transfer.js /path/to/data/Silverbox
// See docs/independent_transfer.md. The pinned files are never modified.
"use strict";
function check(ok,msg) { if (!ok) throw Error(msg); }
function parse([head,lines],transfer) {
  check(head[0]===(transfer?'"Ovld2","Ovld1","V1","V2",':'"V1","V2",'),"schema");
  // These are scalar zero flags in the original MAT file, not sample masks.
  if(transfer) check(head[1].startsWith("0,0,"),"overload");
  check(lines.length===(transfer?1024:8192),"window");
  return lines.map(line=>{
    const row=line.split(",");
    check(row.pop()==="","trailing field");
    if(transfer) check(row.shift()==="" && row.shift()==="","flag layout");
    check(row.length===2 && row.every(v=>v.trim() && Number.isFinite(+v)),"channels");
    return row.map(Number);
  });
}
function design(record) {
  const rows=[];
  for(let i=3;i<record.length-4;i++) {
    const y=record[i][1], prev=record[i-1][1];
    const x=[1,y,prev,record[i-2][1],record[i-1][0],record[i-2][0],record[i-3][0],y**3];
    rows.push({x,target:record[i+4][1],phase:(i-3)%4});
  }
  return rows;
}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
function fit(rows,p) {
  // Twice-orthogonalized modified Gram-Schmidt. R is stored by columns.
  const Q=[],R=[],rhs=rows.map(r=>r.target);
  for(let j=0;j<p;j++) {
    const v=rows.map(r=>r.x[j]), norm=Math.sqrt(dot(v,v)), col=Array(j).fill(0);
    for(let pass=0;pass<2;pass++) Q.forEach((q,i)=>{
      const s=dot(q,v);
      col[i]+=s;
      for(let k=0;k<v.length;k++) v[k]-=s*q[k];
    });
    const length=Math.sqrt(dot(v,v));
    check(Number.isFinite(length) && length>1e-12*norm,"rank");
    col.push(length);
    R.push(col);
    Q.push(v.map(x=>x/length));
  }
  const b=Q.map(q=>dot(q,rhs));
  for(let j=p-1;j>=0;j--) {
    b[j]/=R[j][j];
    for(let i=0;i<j;i++) b[i]-=R[j][i]*b[j];
  }
  check(b.every(Number.isFinite),"coefficients");
  return b;
}
// Locked independent streaming Givens QR coefficients, checked against SVD.
const reference=[
  [.017504514760984292,6.3513882413847025,-10.435795208695106,6.461209578652591,
   -2.791975729348656,-.09483539639443132,-.12243279704245605],
  [.017971310747904187,6.535488590500377,-10.725264919080981,6.647010423239926,
   -2.875155467279956,-.09489582650650157,-.1274105954760888,1.5145146393674414]
];
function study(dev,test) {
  const train=design(parse(dev,false)), transfer=design(parse(test,true));
  check(train.length===8185 && transfer.length===1017,"alignment");
  const beta=[fit(train,7),fit(train,8)];
  let discrepancy=0;
  const errors=transfer.map(({x,target,phase})=>{
    const fitted=beta.map((b,j)=>{
      const y=dot(b,x);
      discrepancy=Math.max(discrepancy,Math.abs(y-dot(reference[j],x)));
      return y;
    });
    const values=[x[1],x[1]+4*(x[1]-x[2]),...fitted].map(y=>1000*Math.abs(y-target));
    check(values.every(Number.isFinite),"forecast");
    return {phase,values};
  });
  check(discrepancy<=1e-8,"independent prediction mismatch");
  const rows=["all",0,1,2,3].map(phase=>{
    const subset=errors.filter(r=>phase==="all" || r.phase===phase);
    const n=subset.length;
    const scores=["persistence","extrapolation","affine","cubic"].map((method,j)=>{
      const a=subset.map(r=>r.values[j]).sort((a,b)=>a-b);
      return {method,rmse:Math.sqrt(dot(a,a)/n),p99:a[Math.ceil(.99*n)-1]};
    });
    return {phase,n,scores};
  });
  return {discrepancy,rows};
}
module.exports={study};
if(require.main===module) {
  function window(file,sha,start,n) {
    const b=require("node:fs").readFileSync(require("node:path").join(process.argv[2],file));
    const hash=require("node:crypto").createHash("sha1").update("blob "+b.length+"\0").update(b);
    check(hash.digest("hex")===sha,"wrong Git blob "+file);
    const lines=b.toString("utf8").split(/\r?\n/);
    return [lines.slice(0,2),lines.slice(start,start+n)];
  }
  const train=window("SNLS80mV.csv","e2da84aacb3ec60959274bbe1fd8e47be66ff0b2",40987,8192);
  const test=window("Schroeder80mV.csv","f20f65d95a4d9dc49cd75f76ad74f30173dc3f5c",10585,1024);
  console.log(JSON.stringify(study(train,test),null,2));
}
