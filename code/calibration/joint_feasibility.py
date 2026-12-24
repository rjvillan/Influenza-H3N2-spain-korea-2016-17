"""Can a joint fit with shared (eps, gam) determine the generation interval
where the individual fits cannot?

Counting argument: each region's curve pins two rates (growth and decay) on
three shape parameters (Reff0, eps, gam), leaving one blind direction. With
eps and gam shared across regions, two curves give four rates for four unknowns
(Reff0_CVA, Reff0_ROK, eps, gam). In principle identifiable; in practice only
if the two (growth, decay) pairs differ enough to give independent constraints.

The test: profile the error over gamma -- fix gamma on a grid, refit everything
else -- for CVA alone, ROK alone, and the joint fit. A flat profile means the
data do not see gamma; a curved one means they do. The joint objective is the
sum of squared residuals with each region scaled by its own best individual
RMSE, so both regions weigh alike despite different units (per 100,000 in CVA,
per 1,000 consultations in ROK).

ROK is truncated at ISO 9/2017, before influenza B takes over (model.ROK_CUT_INDEX).
Every fit is an independent multi-start over the whole box. Nothing is seeded.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares
from scipy.stats.qmc import Halton

import model as M

CVA = M.Config()
ROK = M.Config(region='ROK', n_weeks=M.ROK_CUT_INDEX)
DATA = {'CVA': M.observed(CVA), 'ROK': M.observed(ROK)}
CFG = {'CVA': CVA, 'ROK': ROK}

GAMMA_GRID = (7 / 3, 3.0, 4.0, 5.0, 7.0, 10.0, 14.0, 21.0)
N_STARTS = 8

# Per-region boxes. Reff0, eps, gam, ell, iota are shared in meaning; a and Pi
# live in each region's reporting units.
BOX = {
    'CVA': (('Reff0', 0.5, 5.0, 'lin'), ('eps', *M.EPS_BOUNDS, 'lin'),
            ('gam', M.GAM_BOUNDS[0], 21.0, 'lin'),
            ('ell', 1e-9, 1e-3, 'log'), ('iota', 1e-9, 1e-3, 'log'),
            ('a', 0.0, 20.0, 'lin'), ('Pi', 1e2, 1e5, 'log')),
    'ROK': (('Reff0', 0.5, 5.0, 'lin'), ('eps', *M.EPS_BOUNDS, 'lin'),
            ('gam', M.GAM_BOUNDS[0], 21.0, 'lin'),
            ('ell', 1e-9, 1e-3, 'log'), ('iota', 1e-9, 1e-3, 'log'),
            ('a', 0.0, 10.0, 'lin'), ('Pi', 1e1, 1e5, 'log')),
}


def _map(z, box):
    z = np.atleast_2d(z)
    out = np.empty_like(z)
    for k, (_, lo, hi, kind) in enumerate(box):
        out[:, k] = lo * (hi / lo) ** z[:, k] if kind == 'log' else lo + (hi - lo) * z[:, k]
    return out


class Problem:
    """A least-squares problem over normalised coordinates in [0,1]^n.

    `regions` lists the regions fitted; `shared` says whether eps and gam are
    one pair for all regions or one pair each; `gamma` fixes gamma if given.
    Free coordinate layout: [eps, gam]* + per region [Reff0, ell, iota, a, Pi]
    (+ [eps, gam] per region when not shared). Scaling: residuals of region R
    are divided by `scale[R]`.
    """

    def __init__(self, regions, shared, gamma=None, scale=None,
                 cfg=None, data=None, box=None):
        self.regions, self.shared, self.gamma = regions, shared, gamma
        self.cfg = cfg or CFG
        self.data = data or DATA
        self.box = box or BOX
        self.scale = scale or {r: 1.0 for r in regions}
        per = ['Reff0', 'ell', 'iota', 'a', 'Pi']
        self.layout = []                       # (region or None, name)
        if shared:
            self.layout += [(None, 'eps')] + ([] if gamma else [(None, 'gam')])
        for r in regions:
            if not shared:
                self.layout += [(r, 'eps')] + ([] if gamma else [(r, 'gam')])
            self.layout += [(r, n) for n in per]
        self.ndim = len(self.layout)

    def thetas(self, z):
        """Normalised free coordinates (M, ndim) -> {region: theta (M, 7)}."""
        z = np.atleast_2d(z)
        out = {}
        for r in self.regions:
            box = self.box[r]
            cols = []
            for name, lo, hi, kind in box:
                if name == 'gam' and self.gamma is not None:
                    cols.append(np.full(z.shape[0], self.gamma))
                    continue
                key = (None if (self.shared and name in ('eps', 'gam')) else r, name)
                j = self.layout.index(key)
                v = lo * (hi / lo) ** z[:, j] if kind == 'log' else lo + (hi - lo) * z[:, j]
                cols.append(v)
            out[r] = np.stack(cols, axis=1)
        return out

    def residual_batch(self, z):
        th = self.thetas(z)
        parts = [(M.simulate(th[r], self.cfg[r]) - self.data[r][None, :]) / self.scale[r]
                 for r in self.regions]
        return np.concatenate(parts, axis=1)           # (M, sum n_weeks)

    def residual(self, z):
        return self.residual_batch(np.clip(z, 0, 1))[0]

    def jacobian(self, z, step=1e-7):
        z = np.clip(np.asarray(z, float), 0, 1)
        pts = np.repeat(z[None, :], 2 * self.ndim, axis=0)
        w = np.empty(self.ndim)
        for k in range(self.ndim):
            pts[2 * k, k] = min(z[k] + step, 1.0)
            pts[2 * k + 1, k] = max(z[k] - step, 0.0)
            w[k] = pts[2 * k, k] - pts[2 * k + 1, k]
        y = self.residual_batch(pts)
        return ((y[0::2] - y[1::2]) / w[:, None]).T

    def sweep(self, seed, n=6000):
        """Cheap batched sweep of the box; returns the best point as a start.
        A local optimiser started at random misses the outbreak timing easily;
        the sweep is what finds it."""
        z = Halton(d=self.ndim, scramble=True, seed=seed).random(n=n)
        chi2 = np.mean(self.residual_batch(z) ** 2, axis=1)
        return z[int(np.argmin(chi2))]

    def fit(self, z0):
        z = np.clip(np.asarray(z0, float)[:self.ndim], 0, 1)
        for _ in range(2):
            z = least_squares(self.residual, z, jac=self.jacobian, bounds=(0, 1),
                              method='trf', xtol=1e-14, ftol=1e-14, gtol=1e-14,
                              max_nfev=400).x
        return z

    def report(self, z):
        th = self.thetas(z)
        res = self.residual(z)
        out = {'chi2_per_point': float(np.mean(res ** 2))}
        for r in self.regions:
            y = M.simulate(th[r], self.cfg[r])[0]
            out[f'rmse_{r}'] = float(np.sqrt(np.mean((y - self.data[r]) ** 2)))
            out[f'peak_week_{r}'] = int(np.argmax(y))
            out[f'Reff_{r}'] = float(th[r][0, 0])
            out[f'r_{r}'] = float(M.derived(th[r], self.cfg[r])['r_per_week'][0])
            out[f'theta_{r}'] = th[r][0]
        t = th[self.regions[0]][0]
        out['eps'], out['gam'] = float(t[1]), float(t[2])
        out['Tg_days'] = 7 * (1 / t[1] + 1 / t[2])
        return out


def _job(args):
    tag, regions, shared, gamma, scale, seed = args
    p = Problem(regions, shared, gamma, scale)
    z = p.fit(p.sweep(seed))
    rep = p.report(z)
    return tag, gamma, rep


if __name__ == '__main__':
    print("\njoint_feasibility.py -- perfil sobre gamma: CVA sola, ROK sola, conjunto\n"
          + "-" * 100, flush=True)
    starts = range(1000, 1000 + N_STARTS)          # one sweep seed per start

    # Stage 1: individual best RMSE per region on the Carrat box (gamma <= 7),
    # used only to put the two regions on the same footing in the joint fit.
    t0 = time.perf_counter()
    jobs = [(r, [r], False, None, None, z) for r in ('CVA', 'ROK') for z in starts]
    with Pool(64) as pool:
        out = pool.map(_job, jobs)
    scale = {}
    for r in ('CVA', 'ROK'):
        best = min((o for o in out if o[0] == r), key=lambda o: o[2]['chi2_per_point'])
        scale[r] = best[2][f'rmse_{r}']
        print(f"  {r} sola, gamma libre en [2.33, 21]: RMSE {scale[r]:.4f}  "
              f"eps {best[2]['eps']:.3f}  gam {best[2]['gam']:.3f}  "
              f"T_g {best[2]['Tg_days']:.2f} d  R_eff {best[2][f'Reff_{r}']:.4f}  "
              f"r {best[2][f'r_{r}']:.4f}", flush=True)
    print(f"  ({time.perf_counter()-t0:.0f} s)\n", flush=True)

    # Stage 2: gamma profiles.
    jobs = []
    for g in GAMMA_GRID:
        for z in starts:
            jobs.append(('CVA', ['CVA'], False, g, {'CVA': scale['CVA']}, z))
            jobs.append(('ROK', ['ROK'], False, g, {'ROK': scale['ROK']}, z))
            jobs.append(('JOINT', ['CVA', 'ROK'], True, g, scale, z))
    t0 = time.perf_counter()
    with Pool(64) as pool:
        out = pool.map(_job, jobs)
    print(f"  {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n", flush=True)

    best = {}
    for tag, g, rep in out:
        k = (tag, g)
        if k not in best or rep['chi2_per_point'] < best[k]['chi2_per_point']:
            best[k] = rep

    print("  PERFIL SOBRE gamma.  chi2/punto = error cuadratico medio normalizado por el")
    print("  RMSE individual de cada region; 1.000 = tan bien como el mejor ajuste individual.\n")
    hdr = f"  {'gamma':>6} {'1/gam d':>8} | {'CVA sola':>10} {'eps':>6} {'T_g':>6} {'Reff':>7} | " \
          f"{'ROK sola':>10} {'eps':>6} {'T_g':>6} {'Reff':>7} | " \
          f"{'CONJUNTO':>10} {'eps':>6} {'T_g':>6} {'ReffCVA':>8} {'ReffROK':>8} {'rmseCVA':>8} {'rmseROK':>8}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for g in GAMMA_GRID:
        c, k, j = best[('CVA', g)], best[('ROK', g)], best[('JOINT', g)]
        print(f"  {g:6.2f} {7/g:8.2f} | {c['chi2_per_point']:10.4f} {c['eps']:6.2f} {c['Tg_days']:6.2f} {c['Reff_CVA']:7.4f} | "
              f"{k['chi2_per_point']:10.4f} {k['eps']:6.2f} {k['Tg_days']:6.2f} {k['Reff_ROK']:7.4f} | "
              f"{j['chi2_per_point']:10.4f} {j['eps']:6.2f} {j['Tg_days']:6.2f} {j['Reff_CVA']:8.4f} {j['Reff_ROK']:8.4f} "
              f"{j['rmse_CVA']:8.4f} {j['rmse_ROK']:8.4f}")
    print(f"\n  RMSE individuales de referencia: CVA {scale['CVA']:.4f}, ROK {scale['ROK']:.4f}")
    print("  Lectura: si la columna CONJUNTO tiene un minimo claro en gamma y las individuales")
    print("  son planas, el ajuste conjunto determina T_g y los individuales no.")
