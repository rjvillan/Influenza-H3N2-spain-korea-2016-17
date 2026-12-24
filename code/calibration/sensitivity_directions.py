"""Loadings of every singular direction of the sensitivity matrix dy/dlog(theta).

The pre-flight check of the model: 16 simulations and one SVD, before any
calibration, and it tells you what to expect -- which combinations the data
will nail (direction 1 of the full model is essentially Reff(0) = beta*s0/gam),
which will wobble (the eps/gam directions, amplifications x2e4-x6e5: the whole
T_g story announced in advance), and which are dead (the exact scaling symmetry,
whose null vector comes out at +-1/sqrt(5) on I0, S0, L0, -beta, -p without
being told).

Panel B evaluates the reduced model at the CVA optimum, where ell = 1e-9 sits at
its bound: its direction shows as numerically dead -- a *local* rank drop from a
negligible parameter value, not a structural symmetry. The reminder that the
rank test is read together with the algebra.
"""
import numpy as np
import model as M


def loadings(theta, cfg, names, h=1e-6):
    theta = np.asarray(theta, float)
    n = len(theta)
    pts = np.repeat(theta[None, :], 2 * n, axis=0)
    for k in range(n):
        pts[2 * k, k] *= (1 + h)
        pts[2 * k + 1, k] *= (1 - h)
    y = M.simulate(pts, cfg)
    J = ((y[0::2] - y[1::2]) / (2 * h)).T
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    print(f"    {'dir':>4} {'sigma/sigma1':>12} {'amplif.':>9}   cargas |v| >= 0,15")
    for k in range(n):
        v = Vt[k]
        if abs(v.min()) > abs(v.max()):
            v = -v
        big = "  ".join(f"{names[j]} {v[j]:+.2f}" for j in np.argsort(-np.abs(v)) if abs(v[j]) >= 0.15)
        print(f"    {k+1:>4} {s[k]/s[0]:12.2e} {s[0]/s[k] if s[k] else np.inf:9.0e}   {big}")
    return s, Vt


if __name__ == '__main__':
    print("A) modelo completo de 8, optimo publicado (serie antigua, lambda = 0, mapa integral)")
    cfgA = M.Config(parametrisation='full', observation='integral', units='people',
                    series='superseded', population=4_950_738.0)
    loadings([11.19, 9.24, 6.45, 3_312_577.0, 9.0, 1.0, 263.004, 0.0579], cfgA,
             ['beta', 'eps', 'gam', 'S0', 'L0', 'I0', 'a', 'p'])
    print("\nB) modelo reducido de 7, optimo de la CVA (serie nueva)")
    loadings(np.load('optimum_cva.npy'), M.PRODUCTION,
             ['Reff', 'eps', 'gam', 'ell', 'iota', 'a', 'Pi'])
