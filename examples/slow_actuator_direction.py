# Another simulator for docs/slow_actuator_results.md, with draws of its own (PCG64, seeds 88100xxx).
# python examples/slow_actuator_direction.py ROW
import sys, time, numpy as np, slow_actuator_simulator as m
row = sys.argv[1]; t0 = time.time()
L = {  # name: (index, panels, changing pilot, acquire options, candidates)
 "stationary": (1, 512, False, {}, [m.TRUE, m.WRONG]), "stationary2": (2, 512, False, {}, [m.TRUE, m.WRONG]),
 "changing": (3, 512, True, dict(changing=True), [m.TRUE, m.WRONG]),
 "pole0.99": (4, 384, False, dict(pole=.99), [m.TRUE, m.WRONG]),
 "pole0.985": (5, 384, False, dict(pole=.985), [m.TRUE, m.WRONG]),
 "pole0.9875": (6, 384, False, dict(pole=.9875), [m.TRUE, m.WRONG]),
 # the plant itself carries +0.2 more than the candidate 0.08: the other reading of "a +0.2 departure"
 "plant_plus": (7, 256, False, dict(plant=(.65, .7, .28)), [(.65, .7, .28), (.65, .7, .08)]),
 "plant_plus_changing": (8, 128, True, dict(changing=True, plant=(.65, .7, .28)), [(.65, .7, .28), (.65, .7, .08)]),
 "noise125_ar0.9": (9, 384, False, dict(noise=1.25, ar=.9), [m.TRUE, m.WRONG]),
  "plant_plus15": (10, 128, False, dict(plant=(.65, .7, .23)), [(.65, .7, .23), (.65, .7, .08)]),
}[row]
i, panels, ch, opt, cands = L
a, g, P = m.pcg(np.random.default_rng(88100000 + ch), 512, 0); beta = m.pilot(a, g, changing=ch)
rng = np.random.default_rng(88100100 + i); K = []
for p in range(0, panels, 4):
    a, g, P = m.pcg(rng, 96, 199); y, u = m.acquire(a, g, **opt); K.append(m.ranks(a, P, y, u, cands, beta))
K = np.concatenate(K, axis=1)
print(f"{row}: own pilot beta {beta}, {time.time()-t0:.0f} s")
for c, k in zip(cands, K): m.show(f"  candidate quadratic coefficient {c[2]}, mean rank {k.mean():.1f}", k)
