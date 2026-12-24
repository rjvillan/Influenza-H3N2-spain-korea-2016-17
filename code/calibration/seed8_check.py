"""Is the Korean seed-8 end point a genuine local minimum or a stalled optimiser?"""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
from redo_korea import VB, problem
import model as M, noise as N

P = problem('ROK', VB['ROK'], 3.5)
names = [n for _, n in P.layout]
chi2 = lambda z: float(np.sum(P.residual(z) ** 2))

def info(tag, z):
    th = P.thetas(z)['ROK'][0]
    r = M.derived(th[None, :], N.CFG['ROK'])['r_per_week'][0]
    print(f"{tag}: chi2 {chi2(z):.4f}  Reff {th[0]:.5f}  r {r:.5f}  ell {th[3]:.2e} iota {th[4]:.2e} a {th[5]:.4f} Pi {th[6]:.2f}")
    print("    z =", "  ".join(f"{n}={v:.6f}" for n, v in zip(names, z)))

def restart(args):
    z, sd = args
    rng = np.random.default_rng(sd)
    zp = np.clip(z + 0.02 * rng.standard_normal(z.shape), 1e-6, 1 - 1e-6)
    zf = P.fit(zp)
    return sd, chi2(zp), chi2(zf), P.thetas(zf)['ROK'][0][0]

if __name__ == '__main__':
    t0 = time.perf_counter()
    z8 = P.fit(P.sweep(8)); zs = P.fit(P.sweep(1))
    print(f"ajustes de referencia en {time.perf_counter()-t0:.0f} s")
    info("semilla 8 (tal como la deja el protocolo)", z8)
    info("optimo global (semilla 1)", zs)

    # 1. first-order conditions at z8: TRF diagnostics and projected gradient
    res = least_squares(P.residual, z8, jac=P.jacobian, bounds=(0, 1), method='trf',
                        xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=400)
    print(f"\n[1] TRF desde z8: status {res.status} ({res.message}), nfev {res.nfev}, optimality {res.optimality:.3e}")
    print("    active_mask:", dict(zip(names, res.active_mask)))
    J = P.jacobian(z8); g = 2 * J.T @ P.residual(z8)
    proj = g.copy()
    for k in range(len(z8)):
        if z8[k] <= 1e-9 and g[k] > 0: proj[k] = 0
        if z8[k] >= 1 - 1e-9 and g[k] < 0: proj[k] = 0
    print("    gradiente de chi2 (por coordenada):", dict(zip(names, np.round(g, 4))))
    print(f"    norma del gradiente proyectado: {np.linalg.norm(proj):.3e}")

    # 2. keep optimising far beyond the protocol's budget
    z = z8.copy()
    for k in range(10):
        z = least_squares(P.residual, z, jac=P.jacobian, bounds=(0, 1), method='trf',
                          xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000).x
    info("[2] tras 10 x 5000 evaluaciones mas", z)

    # 3. curvature: Gauss-Newton J^T J and finite-difference Hessian of chi2 in free directions
    free = [k for k in range(len(z8)) if 1e-6 < z8[k] < 1 - 1e-6]
    h = 1e-4; H = np.zeros((len(free), len(free)))
    for a, i in enumerate(free):
        for b, j in enumerate(free):
            def f(di, dj):
                zz = z8.copy(); zz[i] += di; zz[j] += dj; return chi2(np.clip(zz, 0, 1))
            H[a, b] = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)
    print(f"\n[3] coordenadas libres (no en cota): {[names[k] for k in free]}")
    print("    autovalores Hessiano FD de chi2:", np.round(np.linalg.eigvalsh((H + H.T) / 2), 3))
    print("    autovalores 2 J^T J (Gauss-Newton):", np.round(np.linalg.eigvalsh(2 * J.T @ J), 3))

    # 4. perturbed restarts
    with Pool(24) as pool:
        out = pool.map(restart, [(z8, s) for s in range(100, 124)])
    print("\n[4] 24 reinicios perturbados (sigma 0.02 en z) desde z8:")
    back = sum(1 for o in out if abs(o[2] - chi2(z8)) < 0.05); glob = sum(1 for o in out if abs(o[2] - chi2(zs)) < 0.05)
    for sd, c0, c1, R in out:
        print(f"    seed {sd}: chi2 inicial {c0:9.3f} -> final {c1:9.4f}  Reff {R:.4f}")
    print(f"    vuelven a z8: {back}/24   llegan al optimo global: {glob}/24   otros: {24-back-glob}/24")

    # 5. chi2 along the straight segment z8 -> z*
    ts = np.linspace(0, 1, 41)
    seg = np.array([z8 + t * (zs - z8) for t in ts])
    cs = np.sum(P.residual_batch(np.clip(seg, 0, 1)) ** 2, axis=1)
    print("\n[5] chi2 a lo largo del segmento z8 -> z* (t = 0 es z8):")
    print("    " + "  ".join(f"{t:.3f}:{c:.1f}" for t, c in zip(ts, cs)))
    print(f"    maximo en el segmento {cs.max():.2f} en t = {ts[np.argmax(cs)]:.3f}; barrera sobre z8: {cs.max()-cs[0]:+.2f}")
    print(f"\ntotal {time.perf_counter()-t0:.0f} s")
