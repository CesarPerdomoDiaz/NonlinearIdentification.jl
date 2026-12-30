// node examples/check_online_profile.js [profile.csv]
// Validate aggregate rows only. A 1 ms crossing is per call (one delivery
// can contain 32 samples). No individual response deadlines are observable.
function audit(csv) {
  const lines=csv.trimEnd().split(/\r?\n/)
  const header='i,n,block,kernel,events,p99,worst,gc_ns,gc_events,clipped,over_with_gc,over_no_gc,residual_over,residual_p99,residual_worst,bytes_per_call,forecast_error,coefficient_error'
  let line=1
  function check(ok){ if(!ok) throw Error('Invalid profile at line '+line) }
  check(lines.length===121 && lines[0]===header)
  const groups=new Map()
  for(let i=1;i<=5;i++) for(const n of [2048,32768,262144]) for(const b of (i%2?[1,32]:[32,1])) {
    const run={}
    for(const k of ['delivery','fit','forecast','snapshot']){
      const cols=lines[line++].split(',')
      check(cols.length===18 && cols.slice(0,4).join(',')===[i,n,b,k].join(','))
      const v=cols.slice(4).map((s,j)=>{
        const x=Number(s)
        check(/^\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(s) && Number.isFinite(x) && (j>=11 || Number.isSafeInteger(x)))
        return x
      })
      const [m,q,w,g,c,h,a,z,r,p,t,y,f,e]=v, over=a+z
      check(m===(n-128)/(k==='delivery'?b:32) && f<=1e-9 && e<=1e-9)
      check(h<=c && c<=m && c<=g && (c===0)===(g===0) && a<=c && z<=m-c)
      check(z<=r && r<=over && p<=q && t<=w && w-t<=g)
      for(const [u,x,d] of [[q,w,over],[p,t,r]]){
        check(u<=x && (x>1e6)===(d>0) && (u>1e6)===(d>Math.floor(m/100)))
        if(m<100) check(u===x)
      }
      if(!c) check(q===p && w===t)
      const row=run[k]={m,q,w,g,c,a,z,r,p,t,y,f,e,over}
      const key=[n,b,k].join(',')
      if(!groups.has(key)) groups.set(key,[])
      groups.get(key).push(row)
    }
    const {fit:l,forecast:o,snapshot:s}=run
    for(const x of Object.values(run)) check(x.f===s.f && x.e===s.e)
    check(s.g===l.g+o.g && Math.abs(s.y-l.y-o.y)<1e-6 && s.w<=l.w+o.w)
    for(const x of [l,o]) check(x.q<=s.q && x.w<=s.w && x.over<=s.over && x.c<=s.c)
    check(s.c<=l.c+o.c)
  }
  return Array.from(groups,([key,rows])=>{
    const col=k=>rows.map(x=>x[k]), sum=k=>col(k).reduce((a,b)=>a+b), median=k=>col(k).sort((a,b)=>a-b)[2]
    return {key,calls:sum('m'),median_p99_ns:median('q'),max_ns:Math.max(...col('w')),
      with_gc:sum('a'),without_gc:sum('z'),residual_over:sum('r'),residual_p99_ns:median('p'),
      residual_max_ns:Math.max(...col('t')),gc_ns:sum('g'),mean_bytes:sum('y')/5}
  })
}
module.exports={audit}
if(require.main===module) console.table(audit(require('node:fs').readFileSync(process.argv[2] || __dirname+'/../docs/online_profile_15dec_replay.csv','utf8')))
