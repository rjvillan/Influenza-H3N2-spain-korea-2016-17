"""At fixed T_g, does the latency/infectious split change the fit?

Weighted chi2 (noise.py). T_g in {3, 4} days; latency fraction of T_g in
{0.15, 0.3, 0.5, 0.7, 0.85}. If chi2 barely moves with the split, bounding only
the sum (as proposed) costs nothing and buys nothing; if it moves, the split is
informative.
"""
import time
from multiprocessing import Pool
import numpy as np
import noise as N
from joint_feasibility import Problem
from spain_korea import BOX, carrat_box

TG = (3.0, 4.0)
SHARE = (0.15, 0.30, 0.50, 0.70, 0.85)


def _job(args):
    region, tg, share, seed = args
    eps = 7.0 / (share * tg); gam = 7.0 / ((1 - share) * tg)
    box = tuple(('eps', eps, eps, 'lin') if b[0] == 'eps' else b for b in carrat_box(BOX[region]))
    p = Problem([region], False, gam, {region: N.SIG[region]},
                cfg={region: N.CFG[region]}, data={region: N.DATA[region]}, box={region: box})
    z = p.fit(p.sweep(seed)); rep = p.report(z)
    return region, tg, share, float(np.sum(p.residual(z) ** 2)), rep[f'r_{region}'], rep[f'Reff_{region}']


if __name__ == '__main__':
    t0 = time.perf_counter()
    jobs = [(r, tg, sh, s) for r in N.CFG for tg in TG for sh in SHARE for s in range(8000, 8003)]
    with Pool(60) as pool:
        out = pool.map(_job, jobs)
    print(f"{len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n")
    best = {}
    for r, tg, sh, c, rr, R in out:
        k = (r, tg, sh)
        if k not in best or c < best[k][0]: best[k] = (c, rr, R)
    for r in N.CFG:
        phi = {'ESP': 2.73, 'ROK': 2.51}[r]
        print(f"{r}   (umbral inflado 3,84*phi = {3.84*phi:.1f})")
        print(f"   {'T_g':>4} {'latencia d':>10} {'infecc. d':>9} {'chi2':>7} {'delta':>6} {'r':>7} {'Reff':>7}")
        for tg in TG:
            cs = [best[(r, tg, sh)][0] for sh in SHARE]; cmin = min(cs)
            for sh in SHARE:
                c, rr, R = best[(r, tg, sh)]
                print(f"   {tg:4.1f} {sh*tg:10.2f} {(1-sh)*tg:9.2f} {c:7.1f} {c-cmin:6.1f} {rr:7.3f} {R:7.3f}")
        print()
