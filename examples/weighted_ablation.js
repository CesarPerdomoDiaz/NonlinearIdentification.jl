// Run node examples/weighted_ablation.js. Synthetic matched plants only.
// Index in the 16 rows is 2*(cell-1)+pole, with F=0 and S=1.
"use strict";
const {reseed,sample,simulate,check}=require("./feedback_slow.js");
const methods=["SK","QK","SR","QR"], n=512;
const vector=()=>new Float64Array(6000);
function panels(seed,count,shifts,visit){
    reseed(seed);
    for(let i=0;i<count;i++){
        const {independent,held,noise}=sample();
        let k=0;
        for(const r of [independent,held]) for(const shared of [true,false])
            for(const reset of [true,false]) for(const p of [.75,.98]){
                const data=simulate(r,noise,shared,reset,!i,p,shifts);
                visit(k++,r,p,reset,shared,data,noise,i);
            }
    }
}

function known(shared){
    const sd=t=>shared && t%1500>=300 ? .04 : .4;
    return Float64Array.from({length:6000},(_,t)=>{
        const x=sd(t+1),y=.65*sd(t);
        return 1/(x*x+y*y-1.6*x*y);
    });
}
const weights=[known(false),known(true)];

// Rotate blocks of assigned references only. Reconstruct both predictors.
function design(r,reset,pole,j,consume){
    let f=0,u=0,x=0;
    for(let t=0;t<6000;t++){
        const k=t%1500;
        if(!k && reset) f=u=x=0;
        const len=k<300 ? 240 : 300;
        const phase=k<300 ? k-60 : k%300;
        const a=r[k<60 ? t : t-phase+(phase+len-j*len/20)%len];
        f+=(1-pole)*(Math.min(1,Math.max(-1,a))-f);
        u+=(1-pole)*(Math.min(1,Math.max(-1,a-.55*x))-u);
        x=.65*x+u*(.7+.08*u);
        if(k>=83 && k<1499) consume(t,f*f,u*u);
    }
}

function pilot(){
    const sums=Array.from({length:16},()=>new Float64Array(9));
    panels(20270130,128,[],(k,r,p,reset,shared,{u})=>{
        const w=weights[+shared],v=sums[k];
        design(r,reset,p,0,(t,x,y)=>{
            const q=w[t],d=.2*u[t]**2;
            v[0]+=q; v[1]+=q*x; v[2]+=q*y; v[3]+=q*d;
            v[4]+=q*x*x; v[5]+=q*y*y; v[6]+=q*x*y;
            v[7]+=q*x*d; v[8]+=q*y*d;
        });
    });
    return sums.map(([w,x,y,d,xx,yy,xy,xd,yd])=>{
        xx-=x*x/w; yy-=y*y/w; xy-=x*y/w; xd-=x*d/w; yd-=y*d/w;
        const det=xx*yy-xy*xy;
        check(det>0,"singular projection");
        const a=(xd*yy-yd*xy)/det,b=(yd*xx-xd*xy)/det;
        return [(d-x*a-y*b)/w,a,b];
    });
}

// Independent first-panel residual and variance calculations from latent noise.
function audit(noise,shared,reset,u){
    const e=vector(),sd=vector();
    let ar=0;
    for(let i=0;i<6000;i++){
        ar=(!i || (reset && !(i%1500))) ? noise[i] : .8*ar+.6*noise[i];
        const scale=shared && i%1500>=300 ? .1 : 1;
        e[i]=ar*scale; sd[i]=.4*scale;
    }
    const cells=[];
    for(const delta of [0,.2]){
        const E=vector(),K=vector(),R=vector();
        for(let b=0;b<6000;b+=1500){
            let ss=0;
            const local=new Float64Array(5);
            for(let t=b+83;t<b+1499;t++){
                E[t]=e[t+1]-.65*e[t]-delta*u[t]**2;
                K[t]=1/((.6*sd[t+1])**2+(.8*sd[t+1]-.65*sd[t])**2);
                ss+=E[t]**2;
                local[Math.floor((t+1-b)/300)]+=E[t]**2;
            }
            for(let t=b+83;t<b+1499;t++){
                const m=Math.floor((t+1-b)/300);
                R[t]=ss ? 1/Math.max(local[m]/(m?300:216),.0001*ss/1416) : 1;
            }
        }
        cells.push([E,K],[E,R]);
    }
    return z=>cells.flatMap(([E,W])=>{
        let sum=0,q=0;
        for(let t=5999;t>=0;t--){
            sum-=E[t]*z[t]*W[t];
            q+=z[t]**2*W[t];
        }
        return [sum/Math.sqrt(q),sum**2/q];
    });
}

function assess(beta){
    const hits=Array.from({length:16},()=>Array.from({length:8},()=>[]));
    let audited=0,maxError=0;
    panels(20270201,n,[0,.2],(k,r,p,reset,shared,{u,candidates},noise,i)=>{
        const [A,B,C]=beta[k],W=weights[+shared],[f,g]=candidates;
        const z=vector(),scores=[],ref=[],scalar=i===0 && audit(noise,shared,reset,u);
        for(let j=0;j<20;j++){
            let a=0,b=0,c=0,d=0,q=0,s=0,h=0;
            design(r,reset,p,j,(t,x,y)=>{
                const v=A+B*x+C*y;
                z[t]=v;
                const m=v*W[t];
                a-=m*(f.weighted[t]/f.weight[t]);
                b-=m*(g.weighted[t]/g.weight[t]);
                c-=v*f.weighted[t]; d-=v*g.weighted[t];
                q+=v*m; s+=v*v*f.weight[t]; h+=v*v*g.weight[t];
            });
            check(q>0 && s>0 && h>0 && Number.isFinite(q+s+h),"rank");
            const row=[a/Math.sqrt(q),c/Math.sqrt(s),b/Math.sqrt(q),d/Math.sqrt(h)]
                .flatMap(v=>[v,v*v]);
            check(row.every(Number.isFinite),"score");
            scores.push(row);
            if(scalar){
                const other=scalar(z);
                ref.push(other);
                row.forEach((v,jj)=>{
                    const err=Math.abs(v-other[jj]);
                    check(err<=1e-8*(1+Math.abs(other[jj])),"reference score");
                    maxError=Math.max(maxError,err); audited++;
                });
            }
        }
        hits[k].forEach((bits,jj)=>{
            const reject=rows=>rows.slice(1).every(row=>row[jj]<rows[0][jj]);
            bits.push(+reject(scores));
            if(scalar) check(reject(scores)===reject(ref),"reference decision");
        });
    });
    return {hits,audited,maxError};
}

const sum=a=>a.reduce((x,y)=>x+y,0);
function wilson(bits){
    const count=sum(bits),z=1.959963984540054;
    const c=count+z*z/2,h=z*Math.sqrt(count*(1-count/n)+z*z/4);
    return {count,lo:(c-h)/(n+z*z),hi:(c+h)/(n+z*z)};
}
function paired(a,b){
    const change=(sum(a)-sum(b))/n;
    const discordant=sum(a.map((x,i)=>Math.abs(x-b[i])));
    return {discordant,change,se:Math.sqrt((discordant/n-change*change)/(n-1))};
}
function summarize({hits,audited,maxError}){
    const rows=hits.map((v,k)=>{
        const results=methods.map((method,j)=>{
            const size=wilson(v[j]),power=wilson(v[j+4]);
            return {method,size,power,nullPass:size.count>=.02*n && size.count<=.08*n,
                    powerPass:power.count>=.8*n};
        });
        const differences=[[0,1],[2,3],[2,0],[3,1]].map(([a,b])=>({
            contrast:methods[a]+"-"+methods[b],...paired(v[4+a],v[4+b])
        }));
        const reset=k%4<2 ? methods.map((m,j)=>paired(v[4+j],hits[k+2][4+j])) : null;
        return {cell:1+(k>>1),pole:k%2 ? .98 : .75,results,differences,reset};
    });
    return {audited,maxError,rows};
}
module.exports={pilot,design,known};
if(require.main===module) console.log(JSON.stringify(summarize(assess(pilot())),null,2));
