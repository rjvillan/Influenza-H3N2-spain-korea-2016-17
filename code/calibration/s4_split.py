"""S4: the latency/contagious split at fixed T_g = 4 d, both countries, with the
definitive seed box (ell, iota >= 1e-12). Rule R3 of the main text: the split
stays at one half unless its profile shows a clear minimum. For each share of
the generation time given to the latency, eps = 7/(share*Tg) and
gam = 7/((1-share)*Tg) are fixed and the five remaining quantities refitted.
"""
import numpy as np
from multiprocessing import Pool
from redo_korea import WIDE, problem
import model as M
import noise as N

TG = 4.0
SHARES = (0.05, 0.10, 0.15, 0.30, 0.50, 0.70, 0.85, 0.90, 0.95)
PHI = {'ESP': 2.73, 'ROK': 1.98}


def _job(args):
    reg, share, seed = args
    eps, gam = 7.0 / (share * TG), 7.0 / ((1 - share) * TG)
    box = tuple(('eps', eps, eps, 'lin') if b[0] == 'eps' else b for b in WIDE[reg])
    p = problem(reg, box, gam)
    z = p.fit(p.sweep(seed))
    th = p.thetas(z)[reg][0]
    return reg, share, seed, float(np.sum(p.residual(z) ** 2)), th


if __name__ == '__main__':
    jobs = [(r, s, sd) for r in ('ESP', 'ROK') for s in SHARES for sd in (41, 42, 43)]
    with Pool(30) as pool:
        out = pool.map(_job, jobs)
    for reg in ('ESP', 'ROK'):
        print(f"\n{reg}  (T_g = {TG} d; threshold 3.84 phi = {3.84*PHI[reg]:.1f})")
        print(f"  {'share':>5} {'latency d':>9} {'infect. d':>9} {'chi2':>7} {'dchi2':>6} {'r':>7} {'Reff':>7}")
        best = {}
        for r, s, sd, c, th in out:
            if r == reg and (s not in best or c < best[s][0]):
                best[s] = (c, th)
        cmin = min(v[0] for v in best.values())
        for s in SHARES:
            c, th = best[s]
            rr = M.derived(th, N.CFG[reg])['r_per_week'][0]
            print(f"  {s:5.2f} {s*TG:9.2f} {(1-s)*TG:9.2f} {c:7.1f} {c-cmin:6.1f} {rr:7.4f} {th[0]:7.4f}")
