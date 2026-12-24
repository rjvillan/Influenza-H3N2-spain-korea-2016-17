"""Is the generation-interval disagreement between Spain and Korea significant?

Weighted chi2 (noise model of noise.py). Two tests:
  1. Profile over T_g per country, latency = infectious period = T_g/2, grid
     1.5-8 days. 95% interval where delta chi2 <= 3.84, and <= 3.84*phi.
     Overlap of the two intervals = the data are compatible with a common T_g.
  2. Likelihood-ratio test of common (eps, gam): chi2(joint, shared) minus the
     sum of the two free individual chi2, against 5.99 (2 df) and 5.99*phi.
"""
import time
from multiprocessing import Pool
import numpy as np
import noise as N
from joint_feasibility import Problem
from spain_korea import BOX, carrat_box

TG_GRID = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0)
WIDE = {k: tuple(('gam', 7/3, 21.0, 'lin') if b[0] == 'gam' else
                 ('eps', 7/4, 21.0, 'lin') if b[0] == 'eps' else b for b in bx)
        for k, bx in BOX.items()}


def box_tg(region, tg):
    k = 14.0 / tg
    return tuple(('eps', k, k, 'lin') if b[0] == 'eps' else b for b in carrat_box(BOX[region]))


def _tg(args):
    region, tg, seed = args
    k = 14.0 / tg
    p = Problem([region], False, k, {region: N.SIG[region]},
                cfg={region: N.CFG[region]}, data={region: N.DATA[region]}, box={region: box_tg(region, tg)})
    z = p.fit(p.sweep(seed))
    return region, tg, float(np.sum(p.residual(z) ** 2)), p.report(z)


def _free(args):
    tag, regions, shared, seed = args
    p = Problem(regions, shared, None, {r: N.SIG[r] for r in regions},
                cfg={r: N.CFG[r] for r in regions}, data={r: N.DATA[r] for r in regions},
                box={r: WIDE[r] for r in regions})
    z = p.fit(p.sweep(seed))
    return tag, float(np.sum(p.residual(z) ** 2)), p.report(z)


if __name__ == '__main__':
    print("\ntg_profile.py -- perfil sobre T_g y test de biologia comun (chi2 ponderado)\n" + "-" * 90, flush=True)
    t0 = time.perf_counter()
    jobs = [(r, tg, s) for r in N.CFG for tg in TG_GRID for s in range(7000, 7003)]
    with Pool(64) as pool:
        out = pool.map(_tg, jobs)
    print(f"  perfil T_g: {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s")
    phi = {'ESP': 2.73, 'ROK': 2.51}
    prof = {}
    for r in N.CFG:
        best = {}
        for rr, tg, c, rep in out:
            if rr == r and (tg not in best or c < best[tg][0]):
                best[tg] = (c, rep)
        tgs = np.array(sorted(best)); chi2 = np.array([best[t][0] for t in tgs]); d = chi2 - chi2.min()
        prof[r] = (tgs, chi2, best)
        def ci(thr):
            ok = tgs[d <= thr]; return ok.min(), ok.max()
        (a1, b1), (a2, b2) = ci(3.84), ci(3.84 * phi[r])
        print(f"\n  {r}: chi2 minimo {chi2.min():.1f} en T_g = {tgs[int(d.argmin())]:.1f} d")
        print(f"     T_g 95 %: nominal [{a1:.1f}, {b1:.1f}] d   inflado x phi [{a2:.1f}, {b2:.1f}] d")
        print("     T_g : delta chi2 : r : Reff  ->  " + "  ".join(
            f"{t:.1f}:{v:.1f}:{best[t][1][f'r_{r}']:.3f}:{best[t][1][f'Reff_{r}']:.3f}" for t, v in zip(tgs, d)), flush=True)

    t0 = time.perf_counter()
    jobs = ([('ESP', ['ESP'], False, s) for s in range(7100, 7108)]
            + [('ROK', ['ROK'], False, s) for s in range(7200, 7208)]
            + [('JOINT', ['ESP', 'ROK'], True, s) for s in range(7300, 7308)])
    with Pool(24) as pool:
        out = pool.map(_free, jobs)
    print(f"\n  test de biologia comun: {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s")
    best = {}
    for tag, c, rep in out:
        if tag not in best or c < best[tag][0]:
            best[tag] = (c, rep)
    for tag in ('ESP', 'ROK', 'JOINT'):
        c, rep = best[tag]
        print(f"     {tag:5}: chi2 = {c:8.1f}   eps = {rep['eps']:.3f}  gam = {rep['gam']:.3f}  T_g = {rep['Tg_days']:.2f} d" +
              "".join(f"  Reff_{r} = {rep[f'Reff_{r}']:.3f}" for r in ('ESP', 'ROK') if f'Reff_{r}' in rep))
    lr = best['JOINT'][0] - best['ESP'][0] - best['ROK'][0]
    phi_p = (76.4 + 120.6) / (28 + 48)
    print(f"\n     LR = chi2(conjunto) - chi2(ESP) - chi2(ROK) = {lr:.1f}   frente a 5,99 (nominal) y {5.99*phi_p:.1f} (inflado, phi conjunto {phi_p:.2f})")
    print(f"     -> biologia comun {'RECHAZADA' if lr > 5.99*phi_p else 'NO rechazada'} al 5 % con el umbral inflado; "
          f"{'rechazada' if lr > 5.99 else 'no rechazada'} con el nominal")
