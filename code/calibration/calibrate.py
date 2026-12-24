"""Calibration of the reduced SLIR model, by independent multi-start.

No starting point comes from anywhere but the search box itself: the initial
sample is a scrambled Halton sequence over the whole box, and the K best
distinct points are refined independently. Nothing is seeded from a previous
fit.

The objective is the plain RMSE of `model.rmse` -- no penalties, no
constraints beyond the box. The only bounds carrying information are those on
eps and gam, from Carrat et al. (2008).

This is a nonlinear least-squares problem, so local refinement uses
`least_squares` (trust region reflective) on the 33 weekly residuals rather
than a general-purpose minimiser on the scalar RMSE.

Cost matters here in a way worth stating: one evaluation on its own takes 74 ms
-- the Python loop over 1584 RK4 steps -- while in a batch of 2000 it takes
109 us. Point-by-point optimisers are therefore ruinous. `least_squares` is
usable because its whole 33x7 Jacobian is one batched call of 14 evaluations,
costing the same as a single one.

Convergence is not asserted, it is reported: the spread of the K independent
final errors is the evidence, and it is printed.
"""

from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares
from scipy.stats.qmc import Halton

import model as M

# ---------------------------------------------------------------------------
# SEARCH BOX
# ---------------------------------------------------------------------------
# 'log' coordinates are sampled and optimised in log space: they span orders of
# magnitude and a linear simplex handles them badly.

BOX = (
    ('Reff0', 0.5,   5.0,     'lin'),
    ('eps',   *M.EPS_BOUNDS,  'lin'),   # Carrat et al. 2008
    ('gam',   *M.GAM_BOUNDS,  'lin'),   # Carrat et al. 2008
    ('ell',   1e-9,  1e-3,    'log'),   # L(0)/S(0)
    ('iota',  1e-9,  1e-3,    'log'),   # I(0)/S(0)
    ('a',     0.0,   20.0,    'lin'),   # non-influenza ILI baseline, per 100k
    ('Pi',    1e2,   1e5,     'log'),   # reporting scale, per 100k
)
NAMES = [b[0] for b in BOX]
NDIM = len(BOX)

CFG = M.PRODUCTION
DATA = M.observed(CFG)


def to_theta(z):
    """Map normalised coordinates in [0,1]^7 to model parameters."""
    z = np.atleast_2d(z)
    out = np.empty_like(z)
    for k, (_, lo, hi, kind) in enumerate(BOX):
        if kind == 'log':
            out[:, k] = lo * (hi / lo) ** z[:, k]
        else:
            out[:, k] = lo + (hi - lo) * z[:, k]
    return out


def objective(z):
    """RMSE at one or many normalised points. Outside the box, extrapolate the
    box edge and add a smooth, strictly increasing distance term so that the
    optimiser always has a direction back in and no two points ever tie."""
    z = np.atleast_2d(np.asarray(z, dtype=float))
    clipped = np.clip(z, 0.0, 1.0)
    outside = np.abs(z - clipped).sum(axis=1)
    err = M.rmse(to_theta(clipped), CFG, DATA)
    return err * (1.0 + outside) + 1e3 * outside


def residual(z):
    """The weekly residuals at one normalised point, over the scored window."""
    lo, hi = CFG.score_weeks
    return M.simulate(to_theta(np.clip(z, 0.0, 1.0)), CFG)[0, lo:hi] - DATA[lo:hi]


def jacobian(z, step=1e-7):
    """The whole 33x7 Jacobian in one batched call of 2*7 evaluations."""
    z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
    pts = np.repeat(z[None, :], 2 * NDIM, axis=0)
    widths = np.empty(NDIM)
    for k in range(NDIM):
        # One-sided at the box edges, so the difference never leaves the box.
        pts[2 * k, k] = min(z[k] + step, 1.0)
        pts[2 * k + 1, k] = max(z[k] - step, 0.0)
        widths[k] = pts[2 * k, k] - pts[2 * k + 1, k]
    lo, hi = CFG.score_weeks
    y = M.simulate(to_theta(pts), CFG)[:, lo:hi]
    return ((y[0::2] - y[1::2]) / widths[:, None]).T


def refine(z0, rounds=2):
    """Trust-region least squares, restarted once from its own solution."""
    z = np.clip(np.asarray(z0, dtype=float), 0.0, 1.0)
    for _ in range(rounds):
        out = least_squares(residual, z, jac=jacobian, bounds=(0.0, 1.0),
                            method='trf', xtol=1e-14, ftol=1e-14, gtol=1e-14,
                            max_nfev=400)
        z = out.x
    return float(np.sqrt(np.mean(residual(z) ** 2))), z


def calibrate(n_sample=200_000, n_starts=64, workers=64, seed=20260827):
    t0 = time.perf_counter()

    # --- Stage 1: sweep the whole box -------------------------------------
    z = Halton(d=NDIM, scramble=True, seed=seed).random(n=n_sample)
    err = np.empty(n_sample)
    for i in range(0, n_sample, 20_000):
        err[i:i + 20_000] = objective(z[i:i + 20_000])
    t_sweep = time.perf_counter() - t0
    print(f"  barrido: {n_sample:,} evaluaciones en {t_sweep:.1f} s "
          f"({1e6*t_sweep/n_sample:.0f} us cada una)")
    print(f"           mejor del barrido {err.min():.4f}, "
          f"mediana {np.median(err):,.1f}")

    # --- Stage 2: refine the best distinct starts --------------------------
    order = np.argsort(err)
    starts, seen = [], []
    for idx in order:
        if len(starts) >= n_starts:
            break
        if all(np.abs(z[idx] - s).max() > 0.05 for s in seen):
            starts.append(z[idx]); seen.append(z[idx])
    print(f"  refinando {len(starts)} arranques independientes "
          f"(separados > 0,05 en coordenada normalizada)...")

    t1 = time.perf_counter()
    with Pool(workers) as pool:
        results = pool.map(refine, starts)
    print(f"  refinado en {time.perf_counter()-t1:.1f} s")

    results.sort(key=lambda r: r[0])
    return results, err


def report(results):
    errs = np.array([r[0] for r in results])
    best_err, best_z = results[0]
    theta = to_theta(best_z)[0]

    print(f"\n  CONVERGENCIA")
    print(f"     mejor error                     {errs[0]:.6f}")
    print(f"     arranques dentro del 0,01 %     "
          f"{int((errs <= errs[0]*1.0001).sum())} de {len(errs)}")
    print(f"     arranques dentro del 1 %        "
          f"{int((errs <= errs[0]*1.01).sum())} de {len(errs)}")
    print(f"     peor arranque                   {errs[-1]:.6f}")

    print(f"\n  OPTIMO  (RMSE = {best_err:.6f} casos por 100.000)")
    spread = []
    good = [to_theta(zz)[0] for e, zz in results if e <= errs[0] * 1.0001]
    good = np.array(good)
    for k, name in enumerate(NAMES):
        lo, hi = good[:, k].min(), good[:, k].max()
        spread.append((lo, hi))
        edge = ''
        blo, bhi = BOX[k][1], BOX[k][2]
        if theta[k] <= blo * 1.001 + 1e-12: edge = '  <- en la cota inferior'
        if theta[k] >= bhi * 0.999: edge = '  <- EN LA COTA SUPERIOR'
        print(f"     {name:>6} = {theta[k]:12.6g}   "
              f"[{lo:.6g}, {hi:.6g}] entre los arranques equivalentes{edge}")

    d = M.derived(theta, CFG)
    print(f"\n  CANTIDADES IDENTIFICABLES")
    print(f"     R_eff(0)                        {theta[0]:.4f}")
    print(f"     tasa de ataque sobre susceptibles {100*d['attack_rate_susceptible'][0]:.2f} %")
    print(f"     T_g                             {d['T_g_days'][0]:.3f} dias")
    print(f"     r                               {d['r_per_week'][0]:.4f} semana^-1 "
          f"(T2 = {d['doubling_time_days'][0]:.2f} dias)")

    print(f"\n  CONTRASTE DE LAS DOS PREDICCIONES HECHAS ANTES DE CALIBRAR")
    ok1 = 1.10 <= theta[0] <= 1.49
    c = 100 * d['attack_rate_susceptible'][0]
    ok2 = 20.0 <= c <= 35.0
    print(f"     R_eff(0) en [1,10; 1,49]           {theta[0]:.4f}   "
          f"{'SE CUMPLE' if ok1 else 'NO SE CUMPLE'}")
    print(f"     ataque sobre susceptibles 20-35 %  {c:.2f} %   "
          f"{'SE CUMPLE' if ok2 else 'NO SE CUMPLE'}")

    print(f"\n  SOLO CON UNA MAGNITUD POBLACIONAL SUPUESTA (Nicholson 10-20 %)")
    for tag in ('low', 'high'):
        print(f"     magnitud {'10' if tag=='low' else '20'} %  ->  "
              f"s0 = {d['s0_'+tag][0]:.4f}   "
              f"inmunes al inicio = {100*d['immune_at_start_'+tag][0]:.1f} %   "
              f"R0 = {d['R0_'+tag][0]:.3f}")
    return theta


if __name__ == '__main__':
    print("\ncalibrate.py -- CVA, parametrizacion reducida, sin restricciones\n"
          + "-" * 70)
    res, _ = calibrate()
    theta = report(res)
    np.save('optimum_cva.npy', theta)
    print(f"\n  optimo guardado en optimum_cva.npy\n")
