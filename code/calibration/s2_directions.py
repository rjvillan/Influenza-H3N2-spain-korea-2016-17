"""S2 of the supplement: singular directions of the sensitivity matrix at the
reference optima (ESP and ROK, T_g = 4 d). Rows weighted by 1/sigma_k (the
metric of the chi^2), parameters in logarithms, so the loadings are
dimensionless and comparable.

  A. full 8-parameter model at the point of the orbit with s0 = 0.3, and at
     two more points of the same orbit (alpha = 0.5, 2): the null direction
     must be the same at all three, with loadings +-1/sqrt(5) on
     (S0, L0, I0, -beta, -p);
  B. reduced 7-parameter model at the optimum: full rank, and which
     directions are soft (eps, gam: the generation time) or locally dead
     (a seed sitting at its lower bound in Korea).
"""
import numpy as np
from dataclasses import replace

import model as M
import noise as N

TH = np.load('../../figures/variant_B_thetas.npz')
POP = {'ESP': 46_528_966.0, 'ROK': 51_269_554.0}
FULL = ['beta', 'eps', 'gam', 'S0', 'L0', 'I0', 'a', 'p']
RED = ['Reff', 'eps', 'gam', 'ell', 'iota', 'a', 'Pi']


def loadings(theta, cfg, names, sig, h=1e-6, show=0.15):
    theta = np.asarray(theta, float); n = len(theta)
    pts = np.repeat(theta[None, :], 2 * n, axis=0)
    for k in range(n):
        pts[2 * k, k] *= (1 + h); pts[2 * k + 1, k] *= (1 - h)
    y = M.simulate(pts, cfg)
    J = ((y[0::2] - y[1::2]) / (2 * h)).T / sig[:, None]      # d y_k / d log theta_j / sigma_k
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    print(f"    {'dir':>3} {'s_k/s_1':>9} {'s_1/s_k':>9}   loadings with |v_j| >= {show}")
    for k in range(n):
        v = Vt[k].copy()
        if abs(v.min()) > abs(v.max()):
            v = -v
        big = "  ".join(f"{names[j]} {v[j]:+.2f}" for j in np.argsort(-np.abs(v)) if abs(v[j]) >= show)
        print(f"    {k+1:>3} {s[k]/s[0]:9.1e} {s[0]/s[k] if s[k] > 0 else np.inf:9.1e}   {big}")
    return s, Vt


if __name__ == '__main__':
    print("S2 -- singular directions of the weighted sensitivity matrix at the reference optima (T_g = 4 d)\n")
    for region in ('ESP', 'ROK'):
        cfg, th, sig = N.CFG[region], TH[region], N.SIG[region]
        R, e, g, ell, iota, a, Pi = th
        print(f"[{region}]  Reff {R:.4f}, eps = gam = {e:.2f}, ell {ell:.2e}, iota {iota:.2e}, a {a:.4f}, Pi {Pi:.1f}")
        cfg_full = replace(cfg, parametrisation='full', population=POP[region])
        for alpha in (1.0, 0.5, 2.0):
            s0 = 0.3 * alpha; S0 = s0 * POP[region]
            th_full = np.array([R * g / s0, e, g, S0, ell * S0, iota * S0, a, Pi / S0])
            print(f"  A. full model, orbit point s0 = {s0:.2f} (alpha = {alpha}):")
            s, Vt = loadings(th_full, cfg_full, FULL, sig)
            v = Vt[-1]; v = v / np.sign(v[3])
            print(f"     null direction (S0, L0, I0, beta, p) = ({v[3]:+.4f}, {v[4]:+.4f}, {v[5]:+.4f}, {v[0]:+.4f}, {v[7]:+.4f});  1/sqrt(5) = {1/np.sqrt(5):.4f}")
            sym = np.zeros(8); sym[[3, 4, 5]] = 1; sym[[0, 7]] = -1; sym /= np.sqrt(5)
            for m in (1, 2):
                Q = Vt[-m:].T                                   # last m right singular vectors
                resid = np.linalg.norm(sym - Q @ (Q.T @ sym))
                print(f"     symmetry vector against the span of the last {m} direction(s): angle {np.degrees(np.arcsin(min(resid, 1))):.4f} deg")
        print(f"  B. reduced model at the optimum:")
        loadings(th, cfg, RED, sig)
        # second point of the valley: same total seed, split half and half between
        # latent and infectious, so that neither seed parameter is negligible
        th2 = th.copy(); tot = ell + iota; th2[3] = th2[4] = tot / 2
        chi2 = lambda t: float(np.sum(((M.simulate(t, cfg)[0] - N.DATA[region]) / sig) ** 2))
        print(f"  B'. reduced model at a second point: ell = iota = {tot/2:.2e} (chi2 {chi2(th2):.1f} against {chi2(th):.1f} at the optimum):")
        loadings(th2, cfg, RED, sig)
        s0 = 0.3; S0 = s0 * POP[region]
        th2_full = np.array([R * g / s0, e, g, S0, th2[3] * S0, th2[4] * S0, a, Pi / S0])
        print(f"  A'. full model at that second point (s0 = {s0}):")
        s, Vt = loadings(th2_full, cfg_full, FULL, sig)
        v = Vt[-1]; v = v / np.sign(v[3])
        print(f"     null direction (S0, L0, I0, beta, p) = ({v[3]:+.4f}, {v[4]:+.4f}, {v[5]:+.4f}, {v[0]:+.4f}, {v[7]:+.4f});  1/sqrt(5) = {1/np.sqrt(5):.4f}")
        print()
