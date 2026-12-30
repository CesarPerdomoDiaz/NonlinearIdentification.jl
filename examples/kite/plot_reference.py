"""Plot a verify.py reference archive with only the Python standard library and NumPy."""
import csv
from pathlib import Path
import sys
import numpy as np


def svg(directory, title, labels, x, ys, xtitle, filename):
    colors = ("#4e708c","#c34024")
    low, high = min(map(min,ys)), max(map(max,ys))
    lo, hi = low-.1*(high-low), high+.1*(high-low)
    def X(t):
        return 116+886*(t-x[0])/(x[-1]-x[0])
    def Y(y):
        return 378-245*(y-lo)/(hi-lo)
    root = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 488">
    <title>{title}</title><rect width="1060" height="488" fill="white"/>
    <g fill="#18374e" font-family="system-ui,sans-serif" font-size="16">
    <text x="44" y="46" font-size="25" font-weight="600">{title}</text>'''
    lines = [root]
    for j,label in enumerate(labels):
        x0=116+350*j
        lines.append(f'<path d="M{x0} 87 h32" stroke="{colors[j]}" stroke-width="4"/>')
        lines.append(f'<text x="{x0+43}" y="92">{label}</text>')
    for v in np.linspace(lo,hi,5):
        lines.append(f'<path d="M116 {Y(v):.2f} h886" stroke="#d8e2eb"/>')
        lines.append(f'<text x="102" y="{Y(v)+5:.2f}" text-anchor="end">{v:.3f}</text>')
    for j in np.round(np.linspace(0,len(x)-1,8)).astype(int):
        lines.append(f'<text x="{X(x[j]):.2f}" y="408" text-anchor="middle">{x[j]:g}</text>')
    for j,y in enumerate(ys):
        points = " ".join(f"{X(a):.2f},{Y(b):.2f}" for a,b in zip(x,y))
        lines.append(f'<polyline fill="none" stroke="{colors[j]}" stroke-width="2.1" points="{points}"/>')
    lines.append(f'<text x="559" y="442" text-anchor="middle">{xtitle}</text>')
    lines.append('''<text x="44" y="474" font-size="13">Schelbergen et al. · TU Delft / Kitepower · 8 Oct 2019 · doi:10.4121/19376174 · CC BY 4.0 · NumPy reference replay</text>
    </g></svg>''')
    with (directory/filename).open("x", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(directory):
    with np.load(directory/"numpy_predictions.npz",allow_pickle=False) as data:
        selected = data["selected_nfir"]
        first = int(selected[0,0])
        a = selected[selected[:,0]==first]
        svg(directory, f"Conditional heading rate in cycle {first}",
            ["Observed in rad/s","NFIR replay in rad/s"],np.arange(len(a))/10,
            [a[:,3],a[:,-1]],"Seconds from first scored sample","trace.svg")
    with (directory/"numpy_cycles.csv").open() as f:
        rows = list(csv.DictReader(f))
    def scores(family):
        return np.array([float(r["simulation"]) for r in rows if r["family"]==family])
    chosen, baseline = scores("selected_nfir"),scores("speed_fir10")
    delta = chosen - baseline
    svg(directory,"Conditional simulation RMSE",
        ["Speed-scaled FIR in rad/s","Selected NFIR in rad/s"],np.arange(len(delta))+first,
        [baseline,chosen],"Cycle number","cycles.svg")
    with (directory/"numpy_paired.csv").open("x",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block,draws,seed,estimate,lower,upper,wins".split(","))
        for b in (2,3,5):
            n, seed, draws = len(delta),39587,5000
            rng=np.random.default_rng(seed)
            starts=rng.integers(n-b+1,size=(draws,(n+b-1)//b,1))
            idx=(starts+np.arange(b)).reshape(draws,-1)[:,:n]
            lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
            writer.writerow([b,draws,seed,delta.mean(),lo,hi,int((delta<0).sum())])


if __name__=="__main__":
    main(Path(sys.argv[1]))
