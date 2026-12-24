"""Regenerate the reference variant-B thetas and posterior bands after the
seed-box correction (wide box for both countries)."""
import numpy as np
from multiprocessing import Pool
from redo_korea import VB, problem
import noise as N
import model as M

def _fit(args):
    reg, sd = args
    p = problem(reg, VB[reg], 3.5)
    z = p.fit(p.sweep(sd))
    return reg, float(np.sum(p.residual(z) ** 2)), p.thetas(z)[reg][0]

if __name__ == '__main__':
    with Pool(16) as pool:
        out = pool.map(_fit, [(r, s) for r in ('ESP', 'ROK') for s in range(31, 39)])
    best = {}
    for r, c, th in out:
        if r not in best or c < best[r][0]:
            best[r] = (c, th)
    np.savez('../../figures/variant_B_thetas.npz', **{r: best[r][1] for r in best})
    for r in ('ESP', 'ROK'):
        c, th = best[r]
        print(f"{r}: chi2 {c:.1f}  Reff {th[0]:.4f}  r {M.derived(th, N.CFG[r])['r_per_week'][0]:.4f}  guardado")
