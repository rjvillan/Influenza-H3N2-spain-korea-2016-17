"""Do eps and gam end up on the Carrat bounds, window by window?

Companion to window_study.py, which reports T_g but not its two components.
A T_g of exactly 5.00 days is 4 + 1: the slowest latency and the fastest
infectious period the Carrat box allows. This prints the components so that
box corners cannot be mistaken for estimates.
"""
import numpy as np
from dataclasses import replace
from multiprocessing import Pool
from scipy.stats.qmc import Halton
import calibrate as C, model as M

def fit(args):
    lo, hi, z0 = args
    C.CFG = replace(M.PRODUCTION, score_weeks=(lo, hi)); C.DATA = M.observed(C.CFG)
    e, z = C.refine(z0)
    return e, C.to_theta(z)[0]

if __name__ == '__main__':
    starts = Halton(d=7, scramble=True, seed=31415).random(n=12)
    W = [(0,33,'completa'),(9,33,'sin cola inicial'),(9,21,'crecim.+pico')]
    jobs = [(lo, hi, z) for lo, hi, _ in W for z in starts]
    with Pool(64) as p: out = p.map(fit, jobs)
    print(f"  {'ventana':20} {'eps':>8} {'1/eps d':>8} {'gam':>8} {'1/gam d':>8}   cotas")
    for k,(lo,hi,lab) in enumerate(W):
        e, t = min(out[12*k:12*(k+1)], key=lambda r: r[0])
        fe = 'eps EN COTA INFERIOR' if abs(t[1]-M.EPS_BOUNDS[0])<1e-5 else 'eps interior       '
        fg = 'gam EN COTA SUPERIOR' if abs(t[2]-M.GAM_BOUNDS[1])<1e-5 else 'gam interior'
        print(f"  {lab:20} {t[1]:8.4f} {7/t[1]:8.2f} {t[2]:8.4f} {7/t[2]:8.2f}   {fe}, {fg}")
    print(f"\n  cotas de Carrat: eps en [{M.EPS_BOUNDS[0]:.2f}, {M.EPS_BOUNDS[1]:.2f}]  "
          f"gam en [{M.GAM_BOUNDS[0]:.2f}, {M.GAM_BOUNDS[1]:.2f}]")
