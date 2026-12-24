"""Fine profile of chi2 over Reff (variant B, weighted), by continuation from the
optimum: each grid point starts from the optimum's coordinates, which is the
standard way to trace a profile and avoids the coarse-grid degeneracy of
noise.py's first pass."""
import time
from multiprocessing import Pool
import numpy as np
import noise as N

GRID = np.linspace(0.97, 1.03, 21)


def _fit_opt(region):
    p = N.make_problem(region, N.DATA[region])
    best = None
    for s in range(6000, 6008):
        z = p.fit(p.sweep(s)); c = float(np.sum(p.residual(z) ** 2))
        if best is None or c < best[0]:
            best = (c, z, p.report(z))
    return region, best


def _prof(args):
    region, reff, z0 = args
    p = N.make_problem(region, N.DATA[region], reff)
    z = p.fit(z0)
    return region, reff, float(np.sum(p.residual(z) ** 2))


if __name__ == '__main__':
    t0 = time.perf_counter()
    with Pool(2) as pool:
        opts = dict(pool.map(_fit_opt, list(N.CFG)))
    print(f"optimos en {time.perf_counter()-t0:.0f} s", flush=True)
    jobs = [(r, opts[r][2][f'Reff_{r}'] * x, opts[r][1]) for r in N.CFG for x in GRID]
    t0 = time.perf_counter()
    with Pool(48) as pool:
        out = pool.map(_prof, jobs)
    print(f"perfil fino: {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n")
    k = 14.0 / 4.0
    r_of = lambda R: k * (np.sqrt(R) - 1)
    for r in N.CFG:
        chi2_opt, _, rep = opts[r]
        n = N.CFG[r].n_weeks; phi = chi2_opt / (n - 5)
        pts = sorted((reff, c) for rr, reff, c in out if rr == r)
        reffs = np.array([p[0] for p in pts]); chi2 = np.array([p[1] for p in pts])
        d = chi2 - min(chi2.min(), chi2_opt)
        def ci(thr):
            ok = reffs[d <= thr]; return ok.min(), ok.max()
        (a1, b1), (a2, b2) = ci(3.84), ci(3.84 * phi)
        print(f"{r}: Reff_opt = {rep[f'Reff_{r}']:.4f}  r_opt = {rep[f'r_{r}']:.4f}  phi = {phi:.2f}")
        print(f"     Reff 95 %: nominal [{a1:.4f}, {b1:.4f}]   inflado x phi [{a2:.4f}, {b2:.4f}]")
        print(f"     r    95 %: nominal [{r_of(a1):.4f}, {r_of(b1):.4f}]   inflado x phi [{r_of(a2):.4f}, {r_of(b2):.4f}]")
        print("     delta chi2: " + "  ".join(f"{x:.3f}:{v:.1f}" for x, v in zip(GRID, d)), flush=True)
