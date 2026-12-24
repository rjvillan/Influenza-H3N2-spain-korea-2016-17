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

    print("\nC. DENOMINADOR COREANO: y' = y (1 + kappa f)", flush=True)
    y0 = N.DATA['ROK']; f = y0 / y0.max()
    for kappa in (0.0, 0.1, 0.25, 0.5):
        y = y0 * (1 + kappa * f); sig = N.SIG['ROK'] * (1 + kappa * f)
        c0, th, _ = fit('ROK', sig, y, vb_box('ROK'), seeds=(1, 2, 3, 4))
        print(f"   kappa {kappa:.2f}: r = {der(th,'ROK'):.4f}  Reff = {th[0]:.4f}", flush=True)

    print("\nD. MAPA DE OBSERVACION 'INSTANT' (variante B, series ponderadas)", flush=True)
    saved = dict(N.CFG)
    for reg in ('ESP', 'ROK'):
        N.CFG[reg] = replace(saved[reg], observation='instant')
        c0, th, _ = fit(reg, N.SIG[reg], N.DATA[reg], vb_box(reg), seeds=(1, 2, 3, 4))
        print(f"   {reg}: r = {der(th,reg):.4f}  Reff = {th[0]:.4f}   "
              f"(integral: {'0.700, 1.440' if reg=='ESP' else '1.124, 1.745'})", flush=True)
        N.CFG[reg] = saved[reg]

    print("\nE. DINAMICA VITAL, MODELO COMPLETO, CVA cruda (promesa D1)", flush=True)
    cfgs = {onoff: M.Config(parametrisation='full', vital_dynamics=onoff, units='people')
            for onoff in (False, True)}
    yC = M.observed(cfgs[False])
    bnds = ([2.33, 1.75, 7/3, 0.05, 1e-8, 1e-8, 0.0, 1e-3],
            [17.5, 14.0, 7.0, 0.99, 1e-4, 1e-4, 1500.0, 0.5])
    Ncva = M.N_CVA
    for onoff in (False, True):
        best = None
        for s in range(6):
            rng = np.random.default_rng(s)
            x0 = np.array([9.4, 3.1, 6.9, 0.66, 1e-6, 1e-6, 230., 0.05]) * (1 + 0.1 * rng.standard_normal(8))
            x0 = np.clip(x0, bnds[0], bnds[1])
            def resid(x):
                th = np.array([[x[0], x[1], x[2], x[3]*Ncva, x[4]*Ncva, x[5]*Ncva, x[6], x[7]]])
                return (M.simulate(th, cfgs[onoff])[0] - yC)
            r_ = least_squares(resid, x0, bounds=bnds, method='trf', max_nfev=300)
            if best is None or r_.cost < best.cost:
                best = r_
        x = best.x
        reff = x[0] * x[3] / x[2]
        print(f"   lambda {'on ' if onoff else 'off'}: RMSE = {np.sqrt(2*best.cost/33):.2f}  "
              f"Reff = {reff:.4f}  Tg = {7*(1/x[1]+1/x[2]):.2f} d  s0 = {x[3]:.3f}  (s0 NO comparable entre filas)", flush=True)

    print("\nF. TRUNCAR COREA (cruda, 27 semanas) EN VEZ DE PONDERAR", flush=True)
    cfg_t = M.Config(region='ROK', n_weeks=M.ROK_CUT_INDEX, weighting='none')
    y_t = M.observed(cfg_t); sig_t = np.ones_like(y_t)
    N.CFG['ROK'] = cfg_t
    c0, th, _ = fit('ROK', sig_t, y_t, vb_box('ROK'), seeds=(1, 2, 3, 4))
    print(f"   truncada: r = {M.derived(th, cfg_t)['r_per_week'][0]:.4f}  Reff = {th[0]:.4f}   "
          f"(ponderada: 1.124, 1.745)", flush=True)
