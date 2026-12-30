// node examples/two_heater_reference.js training/data.txt assessment/data.txt
const {readFileSync} = require("node:fs");
const {createHash} = require("node:crypto");

function readRecord(file, sha) {
    const bytes = readFileSync(file);
    const id = createHash("sha1").update("blob "+bytes.length+"\0").update(bytes).digest("hex");
    if (id!==sha) throw Error("wrong acquisition or line endings");
    const rows = bytes.toString().trim().split("\n").slice(1).map(l=>l.split(",").map(Number));
    if (rows.length!==201 || !rows.every((r,i)=>{
        const dt = i===0 ? 3 : r[0]-rows[i-1][0];
        return r.length===5 && r.every(Number.isFinite) && dt>=2.75 && dt<=3.25;
    })) throw Error("incomplete acquisition");
    return rows;
}

function reference(train, test) {
    // Training-only centering. Use Givens rotations on augmented rows.
    const std = [3,1,2].map(j=>{
        const mean = train.reduce((s,r)=>s+r[j],0)/train.length;
        const sd = Math.sqrt(train.reduce((s,r)=>s+(r[j]-mean)**2,0)/train.length);
        return r=>(r[j]-mean)/sd;
    });
    function summary(error) {
        const a = error.map(Math.abs).sort((x,y)=>x-y);
        const t = .99*(a.length-1), i = Math.floor(t);
        return [Math.sqrt(a.reduce((s,v)=>s+v*v,0)/a.length),
                a[i]+(t-i)*(a[Math.ceil(t)]-a[i])];
    }
    const rows = [];
    for (const p of [4,5]) {
        const features = r=>[1,...std.map(f=>f(r)),std[0](r)**2].slice(0,p);
        const R = Array.from({length:p},()=>Array(p+1).fill(0));
        train.slice(0,-4).forEach((r,i)=>{
            const a = [...features(r),train[i+4][3]];
            for (let j=0;j<p;j++) {
                const d = Math.hypot(R[j][j],a[j]);
                if (!d) continue;
                const c = R[j][j]/d, s = a[j]/d;
                for(let k=j;k<=p;k++) {
                    const x = R[j][k], y = a[k];
                    R[j][k] = c*x+s*y;
                    a[k] = c*y-s*x;
                }
            }
        });
        const b = Array(p);
        for(let j=p-1;j>=0;j--) {
            let v=R[j][p];
            for(let k=j+1;k<p;k++) v-=R[j][k]*b[k];
            if(!(Math.abs(R[j][j])>1e-10)) throw Error('rank');
            b[j]=v/R[j][j];
        }
        const pairs = test.slice(0,-4).map((r,i)=>{
            const y = test[i+4][3];
            return [features(r).reduce((s,v,j)=>s+v*b[j],0)-y,r[3]-y];
        });
        for (const offset of [-1,0,1,2,3]) {
            const subset=pairs.filter((_,i)=>offset<0 || i%4===offset);
            rows.push([p,offset,subset.length,...summary(subset.map(a=>a[0])),
                ...summary(subset.map(a=>a[1]))]);
        }
    }
    return rows;
}

const rows = reference(readRecord(process.argv[2],"b34ac66c551257f0c173adbe30c95f28b5e023a9"),
    readRecord(process.argv[3],"98a8e0097fc2c64cb5cd516c18735702434ef412"));
console.log("terms,offset,n,rmse,p99,persistence_rmse,persistence_p99");
for(const row of rows) console.log(row.join(","));
