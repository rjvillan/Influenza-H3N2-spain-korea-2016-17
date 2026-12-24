"""Dispersion of the eight independent starts (reference calibration, T_g = 4 d, split 1/2)."""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from multiprocessing import Pool
from redo_korea import VB, _fit
import model as M
import noise as N

def job(args):
    reg, sd = args
    c, th = _fit((reg, VB[reg], 3.5, None, sd))
    r = M.derived(th, N.CFG[reg])['r_per_week'][0]
    return reg, sd, c, th[0], r, th[3], th[4], th[5], th[6]

if __name__ == '__main__':
    t0 = time.perf_counter()
    jobs = [(reg, sd) for reg in ('ESP', 'ROK') for sd in range(1, 9)]
    with Pool(16) as pool:
        out = pool.map(job, jobs)
    print(f"16 ajustes en {time.perf_counter()-t0:.0f} s\n")
    for reg in ('ESP', 'ROK'):
        rows = [o for o in out if o[0] == reg]
        print(f"{reg}: seed   chi2      Reff       r        ell       iota      a      Pi")
        for _, sd, c, R, r, l, i, a, P in rows:
            print(f"     {sd:>3}  {c:8.4f}  {R:8.5f}  {r:8.5f}  {l:9.2e} {i:9.2e} {a:6.3f} {P:8.2f}")
        R = np.array([o[3] for o in rows]); r = np.array([o[4] for o in rows]); c = np.array([o[2] for o in rows])
        print(f"   chi2: min {c.min():.4f} max {c.max():.4f} (dchi2 max {c.max()-c.min():.2e})")
        print(f"   Reff: rango relativo (max-min)/mediana = {(R.max()-R.min())/np.median(R):.2e}")
        print(f"   r   : rango relativo (max-min)/mediana = {(r.max()-r.min())/np.median(r):.2e}\n")
