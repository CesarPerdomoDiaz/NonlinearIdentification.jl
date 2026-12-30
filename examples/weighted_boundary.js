// Run without flags for fixtures only. Assessment requires prior Julia parity.
"use strict";
const {sample,reseed,simulate,check}=require("./feedback_slow.js");
const {pilot,design,known}=require("./weighted_ablation.js");
const N=256, names=["K","R","B","C","BC"];
const vec=()=>new Float64Array(6000);
function ms(e,l,r){
    let s=0;
    for(let i=l;i<r;i++) s+=e[i]**2;
    return s/(r-l);
}
function weights(e,R,K){
    const B=R.slice(),C=R.slice(),BC=R.slice();
    for(let b=0;b<6000;b+=1500){
        const t=b+299, floor=.0001*ms(e,b+83,b+1499);
        B[t]=BC[t]=R[t-1];
        const w=floor ? 1/Math.max(ms(e,t+1,t+300),floor) : 1;
        C.fill(w,t+1,t+300);
        BC.fill(w,t+1,t+300);
    }
    return [K,R,B,C,BC];
}
function fixture(){
    const e=vec(),r=vec().fill(1),k=vec().fill(7);
    for(let b=0;b<6000;b+=1500){
        const t=b+299;
        e.fill(2,b+83,t); e[t]=10; e.fill(1,t+1,b+1499);
        r.fill(.25,b+83,t); r.fill(300/399,t,t+300);
    }
    const [K,R,B,C,BC]=weights(e,r,k);
    for(let i=0;i<6000;i++){
        const j=i%1500;
        const initial=j>=83 && j<299 ? .25 : j>=299 && j<599 ? 300/399 : 1;
        check(K[i]===7 && R[i]===initial,"baseline");
        check(B[i]===(j===299 ? .25 : initial),"B");
        check(C[i]===(j>=300 && j<599 ? 1 : initial),"C");
        check(BC[i]===(j===299 ? .25 : C[i]),"BC");
    }
    e.fill(0); e[299]=2;
    const c=weights(e,r,k)[3];
    check(Math.abs(c[300]-3540000)<1e-8 && c[1800]===1,"floor and zero");
    return true;
}

// Reconstruct the residual independently from the latent sensor sequence.
// Rebuild each weight from its block bounds, without simulate's scales.
function audit(noise,shared,u,shift){
    const e=vec(),v=vec();
    let ar=0;
    for(let i=0;i<6000;i++){
        ar=i%1500 ? .8*ar+.6*noise[i] : noise[i];
        v[i]=ar*(shared && i%1500>=300 ? .1 : 1);
    }
    const W=names.map(vec);
    for(let b=0;b<6000;b+=1500){
        for(let i=b+83;i<b+1499;i++) e[i]=v[i+1]-.65*v[i]-shift*u[i]**2;
        const floor=.0001*ms(e,b+83,b+1499);
        for(let j=83;j<1499;j++){
            const t=b+j,s=shared && j>=300 ? .04 : .4,f=shared && j>=299 ? .04 : .4;
            W[0][t]=1/((.6*f)**2+(.8*f-.65*s)**2);
            for(let a=1;a<5;a++){
                const m=(a===2 || a===4) && j===299 ? 0 : Math.floor((j+1)/300);
                const skip=m===1 && j>299 && a>=3;
                const lo=m ? 300*m-1+Number(skip) : 83;
                W[a][t]=floor ? 1/Math.max(ms(e,b+lo,b+300*m+299),floor) : 1;
            }
        }
    }
    return [e,W];
}
function score(z,e,w){
    let q=0,m=0;
    for(let t=0;t<6000;t++){
        const v=w[t]*z[t];
        m-=v*e[t]; q+=v*z[t];
    }
    check(q>0 && Number.isFinite(q) && Number.isFinite(m),"invalid moment");
    return m/Math.sqrt(q);
}
function study(){
    const beta=pilot(),out=[];
    for(const shared of [true,false]){
        const cell=shared ? 5 : 7,[A,B,C]=beta[2*(cell-1)],K=known(shared);
        const bits=names.map(()=>[[],[]]);
        let error=0;
        reseed(20270202);
        for(let i=0;i<N;i++){
            const {held,noise}=sample(),{u,candidates}=simulate(held,noise,shared,true,!i,.75);
            const Z=Array.from({length:20},(_,j)=>{
                const z=vec();
                design(held,true,.75,j,(t,x,y)=>{z[t]=A+B*x+C*y;});
                return z;
            });
            candidates.forEach(({weight,weighted},k)=>{
                const e=weighted.map((x,t)=>weight[t] ? x/weight[t] : 0);
                const ref=!i && audit(noise,shared,u,.2*k);
                weights(e,weight,K).forEach((w,a)=>{
                    const scores=Z.map(z=>score(z,e,w));
                    const hit=v=>Number(v[0]>Math.max(...v.slice(1)));
                    if(ref){
                        const other=Z.map(z=>score(z,ref[0],ref[1][a]));
                        scores.forEach((v,j)=>{
                            const d=Math.abs(v-other[j]);
                            check(d<=1e-8*(1+Math.abs(other[j])),"score audit");
                            error=Math.max(error,d);
                        });
                        check(hit(scores)===hit(other),"decision audit");
                    }
                    bits[a][k].push(hit(scores));
                });
            });
        }
        const rows=bits.map(([a,b],i)=>{
            const size=wilson(a),power=wilson(b);
            return {arm:names[i],size,power,nullPass:size.count>=.02*N && size.count<=.08*N,
                    powerPass:power.count>=.8*N};
        });
        const contrasts=[[2,1],[3,1],[4,1],[4,0]].map(([a,b])=>{
            const change=(rows[a].power.count-rows[b].power.count)/N;
            const discordant=bits[a][1].filter((x,i)=>x!==bits[b][1][i]).length;
            return {pair:names[a]+"-"+names[b],change,discordant,
                    se:Math.sqrt((discordant/N-change**2)/(N-1))};
        });
        out.push({cell,error,rows,contrasts});
    }
    return out;
}
function wilson(bits){
    const count=bits.filter(Boolean).length,z=1.959963984540054;
    const c=count+z*z/2,h=z*Math.sqrt(count*(1-count/N)+z*z/4);
    return {count,lo:(c-h)/(N+z*z),hi:(c+h)/(N+z*z)};
}
// Stop before the new seed if the previous 512-panel replay fails.
// WeightedAblation.replay asserts all counts and paired discordances.
function parity(){
    const root=require("node:path").dirname(__dirname);
    const program='include("examples/weighted_ablation.jl"); '+
        'WeightedAblation.BLAS.set_num_threads(1); '+
        'WeightedAblation.replay(); println("paired parity passed")';
    const result=require("node:child_process").execFileSync(process.env.JULIA||"julia",
        ["--startup-file=no","--project=.","-O1","-e",program],
        {cwd:root,encoding:"utf8",env:{...process.env,JULIA_NUM_THREADS:"1",
            OPENBLAS_NUM_THREADS:"1",JULIA_PKG_OFFLINE:"true"}});
    check(result.trim()==="paired parity passed","Julia verification incomplete");
}
module.exports={fixture,weights};
if(require.main===module){
    check(fixture(),"boundary fixture");
    if(process.argv.length===2) console.log("Boundary fixture passed");
    else {
        check(process.argv.length===3 && process.argv[2]==="--assess","expected --assess");
        parity();
        console.log(JSON.stringify(study(),null,2));
    }
}
