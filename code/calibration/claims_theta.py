"""Refit the NHIS claims series (main window, 26 weeks, variant B) and store
the optimum, data and sigma for the figures (claims_korea.py prints but does
not save thetas)."""
import os
import numpy as np
from multiprocessing import Pool
from claims_korea import series, problem, TROUGH_WEEKS, SEEDS, load_claims
import model as M

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures', 'claims_theta.npz')

def _fit(sd):
    y, sig = series(TROUGH_WEEKS)
    p = problem(TROUGH_WEEKS, y, sig)
    z = p.fit(p.sweep(sd))
    return float(np.sum(p.residual(z) ** 2)), p.thetas(z)['ROK'][0]

if __name__ == '__main__':
    with Pool(8) as pool:
        out = pool.map(_fit, list(SEEDS))
    c, th = min(out, key=lambda o: o[0])
    y, sig = series(TROUGH_WEEKS)
    yr, wk, n, rate = load_claims()
    cfg = M.Config(region='ROK', n_weeks=TROUGH_WEEKS, weighting='none')
    r = M.derived(th, cfg)['r_per_week'][0]
    np.savez(OUT, theta=th, y=y, sig=sig, yr=yr, wk=wk, rate=rate, chi2=c)
    print(f"claims: chi2 {c:.1f}  Reff {th[0]:.4f}  r {r:.4f}  guardado en {os.path.normpath(OUT)}")
