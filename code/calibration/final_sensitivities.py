"""The remaining sensitivity checks, in one run.

A. Inoculum box: does Korea's Reff upper limit widen when ell, iota may go down
   to 1e-12? (The fine profile hit a wall at +0.6% suspected to be the 1e-9 bound.)
B. The assumed 3% relative error of the Korean ILI: repeat with 1% and 5%.
C. The Korean denominator: y' = y (1 + kappa f), f the normalised epidemic
   curve, kappa = consultations surge at the peak. Bounds the bias.
D. Observation map 'instant' instead of the weekly integral.
E. Vital dynamics on/off, full model, CVA (the D1 promise): do the identifiable
   quantities move?
F. Truncating Korea (raw, 27 weeks) instead of weighting.
"""
import numpy as np
from multiprocessing import Pool
from dataclasses import replace
from scipy.optimize import least_squares

import model as M
import noise as N
from joint_feasibility import Problem
from spain_korea import BOX, carrat_box

PHI = {'ESP': 2.73, 'ROK': 2.51}
GRID = np.linspace(0.97, 1.03, 21)


def vb_box(region, inoc_lo=1e-9):
    out = []
    for b in carrat_box(BOX[region]):
        if b[0] == 'eps':
            out.append(('eps', 3.5, 3.5, 'lin'))
        elif b[0] in ('ell', 'iota'):
            out.append((b[0], inoc_lo, 1e-3, 'log'))
        else:
            out.append(b)
    return tuple(out)


def sigma_rok(rel):
    ili, f, ft, n, _ = N.base_series('ROK')
    var_f = ft * (1 - ft) / np.where(n > 0, n, 1)
    y = ili * f
    return np.sqrt(ili**2 * var_f + f**2 * (rel * ili)**2 + (0.005 * y.max())**2)


def fit(region, sig, data, box, reff=None, seeds=(1, 2, 3, 4), gamma=3.5):
    bx = tuple(('Reff0', reff, reff, 'lin') if (reff is not None and b[0] == 'Reff0') else b for b in box)
    best = None
    for s in seeds:
        p = Problem([region], False, gamma, {region: sig},
                    cfg={region: N.CFG[region]}, data={region: data}, box={region: bx})
        z = p.fit(p.sweep(1000 * s + 17))
        c = float(np.sum(p.residual(z) ** 2))
        if best is None or c < best[0]:
            best = (c, p.thetas(z)[region][0], p)
    return best


def profile_ci(region, sig, data, box, phi):
    c0, th0, _ = fit(region, sig, data, box, seeds=(1, 2, 3, 4, 5, 6))
    jobs = [(region, sig, data, box, th0[0] * x) for x in GRID]
    with Pool(21) as pool:
        out = pool.starmap(_pfit, jobs)
    reffs = np.array([o[0] for o in out]); chi2 = np.array([o[1] for o in out])
    d = chi2 - min(chi2.min(), c0)
    ok = reffs[d <= 3.84 * phi]
    return th0, c0, (ok.min(), ok.max())


def _pfit(region, sig, data, box, reff):
    c, th, _ = fit(region, sig, data, box, reff=reff, seeds=(1, 2))
    return reff, c


def report(tag, th, extra=""):
    r = M.derived(th, N.CFG['ROK'] if len(th) else None)  # placeholder
    print(tag, extra)


if __name__ == '__main__':
    der = lambda th, reg: M.derived(th, N.CFG[reg])['r_per_week'][0]

    print("A. CAJA DEL INOCULO (ROK, variante B, cota inferior 1e-9 frente a 1e-12)", flush=True)
    for lo in (1e-9, 1e-12):
        th, c0, ci = profile_ci('ROK', N.SIG['ROK'], N.DATA['ROK'], vb_box('ROK', lo), PHI['ROK'])
        print(f"   cota {lo:g}: Reff = {th[0]:.4f}  IC95 x phi [{ci[0]:.4f}, {ci[1]:.4f}]  "
              f"ell = {th[3]:.2e}  iota = {th[4]:.2e}", flush=True)

    print("\nB. ERROR RELATIVO SUPUESTO DE LA ILI COREANA", flush=True)
    for rel in (0.01, 0.03, 0.05):
        sig = sigma_rok(rel)
        c0, th, _ = fit('ROK', sig, N.DATA['ROK'], vb_box('ROK'), seeds=(1, 2, 3, 4))
        phi = c0 / (53 - 5)
        _, _, ci = profile_ci('ROK', sig, N.DATA['ROK'], vb_box('ROK'), phi)
        print(f"   rel {100*rel:.0f} %: r = {der(th,'ROK'):.4f}  Reff = {th[0]:.4f}  phi = {phi:.2f}  "
              f"IC95 x phi [{ci[0]:.4f}, {ci[1]:.4f}]", flush=True)

    print("\n(C-F en final_sensitivities_CF.py)")
