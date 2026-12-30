// Independent scalar reconstruction. Only the seeded generator and
// closed-loop simulation are shared with the previous Node experiment.
"use strict";
const {reseed,sample,simulate,check}=require("./feedback_slow.js");

function visit(seed, count, fn) {
    reseed(seed);
    for(let i=0;i<count;i++){
        const {independent,held,noise}=sample();
        let c=0;
        for(const r of [independent,held]) for(const shared of [true,false])
            for(const reset of [true,false]) {
                const plant=pole=>simulate(r,noise,shared,reset,i===0,pole,[]).u;
                const sd=t=>shared && t%1500>=300 ? .04 : .4;
                const w=new Float64Array(6000),e=new Float64Array(6000);
                let ar=0;
                for(let t=0;t<6000;t++) {
                    ar=(!t || (reset && t%1500===0)) ? noise[t] : .8*ar+.6*noise[t];
                    // sample() already gives innovations with SD 0.4.
                    e[t]=(shared && t%1500>=300) ? ar*.1 : ar;
                    w[t]=1/((sd(t+1)*.6)**2+(.8*sd(t+1)-.65*sd(t))**2);
                }
                fn(c++,plant(.75),plant(.98),r,reset,w,e);
            }
    }
}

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

const sums=Array.from({length:16},()=>new Float64Array(9));
visit(20270130,128,(c,F,S,r,reset,w)=>{
    for(const a of [0,1]){
        const v=sums[2*c+a],input=a?S:F;
        design(r,reset,a ? .98 : .75,0,(t,x,y)=>{
            const q=w[t],d=.2*input[t]**2;
            v[0]+=q; v[1]+=q*x; v[2]+=q*y; v[3]+=q*d;
            v[4]+=q*x*x; v[5]+=q*y*y; v[6]+=q*x*y;
            v[7]+=q*x*d; v[8]+=q*y*d;
        });
    }
});
const beta=sums.map(([w,x,y,d,xx,yy,xy,xd,yd])=>{
    xx-=x*x/w; yy-=y*y/w; xy-=x*y/w; xd-=x*d/w; yd-=y*d/w;
    const det=xx*yy-xy*xy;
    check(det>0,"singular projection");
    const a=(xd*yy-yd*xy)/det,b=(yd*xx-xd*xy)/det;
    return [(d-x*a-y*b)/w,a,b];
});

const rows=Array.from({length:24},()=>({hits:[0,0,0],zz:0,dd:0,zd:0}));
visit(20270131,512,(c,F,S,r,reset,w,e)=>{
    for(const a of [0,1,2]){
        const row=rows[3*c+a],input=a===0?F:S;
        const [b0,b1,b2]=beta[2*c+Number(a===1)];
        const z0=new Float64Array(6000), identity=[], reject=[true,true,true];
        for(let j=0;j<20;j++){
            let zz=0,ze=0,zd=0,zi=0;
            design(r,reset,a===1 ? .98 : .75,j,(t,x,y)=>{
                const z=b0+b1*x+b2*y,v=w[t]*z,d=.2*input[t]**2;
                if(!j) {
                    z0[t]=z; row.zz+=v*z; row.dd+=w[t]*d*d; row.zd+=v*d;
                }
                zz+=v*z; ze-=v*(e[t+1]-.65*e[t]); zd+=v*d; zi+=v*.2*z0[t];
            });
            check(zz>0,"invalid norm");
            [ze,ze+zd,ze+zi].forEach((m,k)=>{
                const val=m/Math.sqrt(zz);
                check(Number.isFinite(val),"invalid moment");
                if(!j) identity.push(val);
                else if(val>=identity[k]) reject[k]=false;
            });
        }
        reject.forEach((v,k)=>row.hits[k]+=Number(v));
    }
});
for(const [i,row] of rows.entries()){
    console.log(1+Math.floor(i/3),"FSM"[i%3],...row.hits,row.zd/Math.sqrt(row.zz*row.dd));
}
