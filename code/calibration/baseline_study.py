"""Does a baseline with shape free the generation interval?

The constant-baseline fit leaves eight consecutive positive residuals in the
spring tail and a mean residual of -4.70 in autumn: the non-influenza ILI
background is not constant. This compares a constant, a linear and a quadratic
baseline on three counts:

  1. does the fit improve,
  2. do eps and gam come off the Carrat bounds,
  3. does Reff(0) stop depending on where the gamma bound is put.

Test 3 is the one that matters. Adding parameters always lowers the RMSE; the
question is whether it buys identifiability.
"""
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from scipy.stats.qmc import Halton

import calibrate as C
import model as M

N_STARTS = 16
BASELINE_BOX = {'a0': (0.0, 20.0), 'a1': (-20.0, 20.0), 'a2': (-20.0, 20.0)}


def box_for(baseline, gmax):
    return (('Reff0', 0.5, 5.0, 'lin'),
            ('eps', *M.EPS_BOUNDS, 'lin'),
            ('gam', M.GAM_BOUNDS[0], gmax, 'lin'),
            ('ell', 1e-9, 1e-3, 'log'),
            ('iota', 1e-9, 1e-3, 'log'),
            *[(n, *BASELINE_BOX[n], 'lin') for n in M.BASELINE_NAMES[baseline]],
            ('Pi', 1e2, 1e5, 'log'))


def _fit(args):
    baseline, gmax, z0 = args
    C.CFG = replace(M.PRODUCTION, baseline=baseline)
    C.DATA = M.observed(C.CFG)
    C.BOX = box_for(baseline, gmax)
    C.NDIM = len(C.BOX)
    err, z = C.refine(z0[:C.NDIM])
    return err, C.to_theta(z)[0]


if __name__ == '__main__':
    print("\nbaseline_study.py -- linea de base constante, lineal y cuadratica\n"
          + "-" * 100)
    starts = Halton(d=9, scramble=True, seed=27182).random(n=N_STARTS)
    jobs = [(b, g, z) for b in ('constant', 'linear', 'quadratic')
            for g in (M.GAM_BOUNDS[1], 21.0) for z in starts]
    t0 = time.perf_counter()
    with Pool(64) as pool:
        out = pool.map(_fit, jobs)
    print(f"  {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n")

    print(f"  {'base':10} {'n par':>5} {'RMSE':>8} {'eps':>7} {'gam':>7} "
          f"{'T_g d':>7} {'R_eff(0)':>9} | {'con gam<=21: R_eff':>19} {'deriva':>8}")
    print("  " + "-" * 98)
    k = 0
    best_theta = {}
    for b in ('constant', 'linear', 'quadratic'):
        res = {}
        for g in (M.GAM_BOUNDS[1], 21.0):
            res[g] = min(out[k:k + N_STARTS], key=lambda r: r[0]); k += N_STARTS
        e, t = res[M.GAM_BOUNDS[1]]
        _, tf = res[21.0]
        drift = 100 * abs(tf[0] - t[0]) / t[0]
        eflag = '*' if abs(t[1] - M.EPS_BOUNDS[0]) < 1e-5 or abs(t[1] - M.EPS_BOUNDS[1]) < 1e-5 else ' '
        gflag = '*' if abs(t[2] - M.GAM_BOUNDS[1]) < 1e-5 else ' '
        print(f"  {b:10} {len(t):5d} {e:8.4f} {t[1]:6.3f}{eflag} {t[2]:6.3f}{gflag} "
              f"{7*(1/t[1]+1/t[2]):7.2f} {t[0]:9.4f} | {tf[0]:19.4f} {drift:7.1f} %")
        best_theta[b] = t
    print("\n  (* = pegado a una cota de Carrat)")

    print(f"\n  Linea de base ajustada, por semana ISO:")
    wk, yr, _ = M.load_cva('current')
    for b, t in best_theta.items():
        cfg = replace(M.PRODUCTION, baseline=b)
        nb = cfg.n_baseline
        base = t[-nb - 1:-1] @ M.baseline_basis(cfg.n_weeks)[:nb]
        print(f"     {b:10} {base[0]:6.2f} (40/16) -> {base[16]:6.2f} (04/17) "
              f"-> {base[-1]:6.2f} (20/17)   minimo {base.min():+6.2f}")
    d = M.observed(M.PRODUCTION)
    print(f"     {'datos':10} {d[0]:6.2f}          -> {d[16]:6.2f}          "
          f"-> {d[-1]:6.2f}")

    for b, t in best_theta.items():
        cfg = replace(M.PRODUCTION, baseline=b)
        dd = M.derived(t, cfg)
        print(f"\n  {b}: ataque sobre susceptibles {100*dd['attack_rate_susceptible'][0]:.2f} %, "
              f"T_g {dd['T_g_days'][0]:.2f} d, r {dd['r_per_week'][0]:.4f}/sem")
    np.save('optimum_cva_linear.npy', best_theta['linear'])
