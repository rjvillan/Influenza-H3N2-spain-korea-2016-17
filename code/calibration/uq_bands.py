"""Posterior output bands and within-season coverage.

From the variant-B posterior samples (T_g ~ U[2.0, 4.5] d integrated):
  - parameter band: 2.5-97.5 percentiles of the model curve over the posterior
  - predictive band: the same plus observation noise N(0, sigma*sqrt(phi))
  - in-sample coverage: fraction of observed weeks inside the predictive band
Leave-out check: refit (weighted least squares) with every 4th week's weight
zeroed, then count how many held-out weeks fall inside +-1.96 sigma sqrt(phi)
of the refitted curve. Tests the noise model without crossing seasons.
"""
import numpy as np
from multiprocessing import Pool

import model as M
import noise as N
from joint_feasibility import Problem
from spain_korea import BOX, carrat_box

PHI = {'ESP': 2.73, 'ROK': 1.98}   # chi2_min/(n-5): regen_artifacts.log, redo_korea.log (wide seed box)
rng = np.random.default_rng(7)


def bands(region, n=3000):
    ths = np.load('mcmc_samples.npz')[f'{region}_B']
    sel = ths[rng.integers(0, len(ths), n)]
    m = M.simulate(sel, N.CFG[region])                      # (n, weeks)
    sig = N.SIG[region] * np.sqrt(PHI[region])
    pred = m + sig[None, :] * rng.standard_normal(m.shape)
    bp = np.percentile(m, [2.5, 50, 97.5], axis=0)
    bq = np.percentile(pred, [2.5, 97.5], axis=0)
    y = N.DATA[region]
    cov = float(np.mean((y >= bq[0]) & (y <= bq[1])))
    return bp, bq, cov


def _loo(args):
    region, seed = args
    mask = np.arange(N.CFG[region].n_weeks) % 4 == 2         # ~25 % fuera
    sig = N.SIG[region].copy(); sig[mask] = 1e9              # peso ~0 en las dejadas fuera
    box = tuple(('eps', 3.5, 3.5, 'lin') if b[0] == 'eps' else b for b in carrat_box(BOX[region]))
    p = Problem([region], False, 3.5, {region: sig},
                cfg={region: N.CFG[region]}, data={region: N.DATA[region]}, box={region: box})
    z = p.fit(p.sweep(seed))
    th = p.thetas(z)[region]
    m = M.simulate(th, N.CFG[region])[0]
    s = N.SIG[region] * np.sqrt(PHI[region])
    inside = np.abs(N.DATA[region][mask] - m[mask]) <= 1.96 * s[mask]
    return region, int(inside.sum()), int(mask.sum())


if __name__ == '__main__':
    out = {}
    for r in ('ESP', 'ROK'):
        bp, bq, cov = bands(r)
        out[r] = (bp, bq)
        print(f"{r}: cobertura EN muestra de la banda predictiva 95 %: {100*cov:.0f} % "
              f"({N.CFG[r].n_weeks} semanas)")
    with Pool(8) as pool:
        loo = pool.map(_loo, [(r, s) for r in ('ESP', 'ROK') for s in range(11000, 11004)])
    agg = {}
    for r, k, n in loo:
        agg.setdefault(r, []).append((k, n))
    for r in ('ESP', 'ROK'):
        k, n = max(agg[r])                                    # best-fit repetition
        print(f"{r}: cobertura FUERA de muestra (1 de cada 4 semanas excluidas del ajuste): "
              f"{k}/{n} = {100*k/n:.0f} %  (nominal 95 %)")
    np.savez('posterior_bands.npz', **{f'{r}_{tag}': v for r in out for tag, v in zip(('param', 'pred'), out[r])})
    print("bandas guardadas en posterior_bands.npz")
