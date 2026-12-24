"""S4 of the supplement: two checks that the main text quotes without detail.

  1. Parametric bootstrap of the Spanish series with the current pipeline
     (definitive seed box, ell and iota >= 1e-12; T_g = 4 d): A_k* ~
     Binomial(n_k, f~_k), cases* ~ Poisson(cases_k); refit from the optimum;
     sampling-only distribution of r and Reff, to set against the profile.
  2. Births and deaths switched on, Spain and Korea, in the full
     parametrisation (the reduced one cannot carry them), with S0 = s0 N
     fixed at two values of s0: effect on r and Reff.
"""
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

import model as M
import noise as N
from joint_feasibility import Problem

LO = 1e-12
N_BOOT = 500
PHI = {'ESP': 2.73, 'ROK': 1.98}
TH = np.load('../../figures/variant_B_thetas.npz')
POP = {'ESP': 46_528_966.0, 'ROK': 51_269_554.0}        # INE 1-I-2017; KOSIS resident registration end 2016
BIRTHS_YEAR = {'ESP': 410_583.0, 'ROK': 406_243.0}      # 2016 live births, INE and KOSIS
NAMES = ['Reff0', 'eps', 'gam', 'ell', 'iota', 'a', 'Pi']


def wide_box(region):
    return tuple((b[0], LO, b[2], 'log') if b[0] in ('ell', 'iota') else b for b in N.fixed_box(region))


def problem(region, data):
    return Problem([region], False, N.GAM_C, {region: N.SIG[region]},
                   cfg={region: N.CFG[region]}, data={region: data}, box={region: wide_box(region)})


def z_from_theta(p, region, th):
    box = {b[0]: b for b in p.box[region]}
    z = []
    for (_, name) in p.layout:
        _, lo, hi, kind = box[name]; v = th[NAMES.index(name)]
        if hi == lo:
            z.append(0.5)
        elif kind == 'log':
            z.append(np.log(v / lo) / np.log(hi / lo))
        else:
            z.append((v - lo) / (hi - lo))
    return np.clip(np.array(z), 0, 1)


def _boot(args):
    b, z0 = args
    rng = np.random.default_rng(20_000 + b)
    ili, f, ft, n, cases = N.base_series('ESP')
    a_star = rng.binomial(n.astype(int), ft)
    f_star = a_star / np.where(n > 0, n, 1)
    ili_star = ili * rng.poisson(cases) / np.maximum(cases, 1)
    p = problem('ESP', ili_star * f_star)
    z = p.fit(z0)
    rep = p.report(z)
    return rep['r_ESP'], rep['Reff_ESP'], float(np.sum(p.residual(z) ** 2))


def fit_full(region, s0, vital):
    """Full parametrisation, S0 = s0 N and eps = gam = 3.5 fixed; free: beta, L0, I0, a, p."""
    cfg = replace(N.CFG[region], parametrisation='full', vital_dynamics=vital, population=POP[region])
    M.BIRTHS_PER_WEEK = 7 * BIRTHS_YEAR[region] / 365
    R, e, g, ell, iota, a, Pi = TH[region]
    S0 = s0 * POP[region]
    y, sig = N.DATA[region], N.SIG[region]
    x0 = np.array([np.log(R * g / s0), np.log(max(ell, LO) * S0), np.log(max(iota, LO) * S0), a, np.log(Pi / S0)])

    def theta(x):
        return np.array([[np.exp(x[0]), e, g, S0, np.exp(x[1]), np.exp(x[2]), x[3], np.exp(x[4])]])

    def res(x):
        return (M.simulate(theta(x), cfg)[0] - y) / sig

    x = x0
    for _ in range(3):
        x = least_squares(res, x, method='trf', xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000).x
    chi2 = float(np.sum(res(x) ** 2))
    beta = np.exp(x[0]); L0, I0, p = np.exp(x[1]), np.exp(x[2]), np.exp(x[4])
    reff = beta * s0 / g
    th_red = np.array([reff, e, g, L0 / S0, I0 / S0, x[3], p * S0])
    r = M.derived(th_red, N.CFG[region])['r_per_week'][0]
    return chi2, reff, r, L0 / S0, I0 / S0


if __name__ == '__main__':
    print("S4 -- (1) parametric bootstrap of Spain, (2) births and deaths on\n", flush=True)
    # reference fit with the definitive box, from the stored optimum and from fresh sweeps
    p = problem('ESP', N.DATA['ESP'])
    z_ref = p.fit(z_from_theta(p, 'ESP', TH['ESP']))
    rep = p.report(z_ref); chi2_ref = float(np.sum(p.residual(z_ref) ** 2))
    print(f"  reference refit (box ell, iota >= 1e-12): chi2 = {chi2_ref:.2f}, phi = {chi2_ref/28:.3f}, r = {rep['r_ESP']:.4f}, Reff = {rep['Reff_ESP']:.4f}", flush=True)
    for s in (6000, 6001):
        z = p.fit(p.sweep(s)); rp = p.report(z)
        print(f"     fresh sweep seed {s}: chi2 = {np.sum(p.residual(z)**2):.2f}, r = {rp['r_ESP']:.4f}, Reff = {rp['Reff_ESP']:.4f}", flush=True)

    t0 = time.perf_counter()
    with Pool(32) as pool:
        out = pool.map(_boot, [(b, z_ref) for b in range(N_BOOT)])
    out = np.array(out); ok = np.isfinite(out).all(axis=1); out = out[ok]
    rs, Rs = out[:, 0], out[:, 1]
    q = lambda x, k: np.percentile(x, k)
    print(f"  bootstrap: {N_BOOT} refits in {time.perf_counter()-t0:.0f} s, {ok.sum()} usable", flush=True)
    print(f"    r    median {np.median(rs):.4f}  IC95 [{q(rs,2.5):.4f}, {q(rs,97.5):.4f}]  sd {rs.std(ddof=1):.4f}")
    print(f"    Reff median {np.median(Rs):.4f}  IC95 [{q(Rs,2.5):.4f}, {q(Rs,97.5):.4f}]  sd {Rs.std(ddof=1):.4f}")
    print(f"    (profile at T_g = 4 d, threshold 3.84 phi: Reff [1.42; 1.47], draft Table 4; nominal 3.84: noise.log [1.419; 1.461] with the 1e-9 box)")
    np.savez('s4_bootstrap_ESP.npz', r=rs, reff=Rs, chi2=out[:, 2])

    print("\n  births and deaths (full parametrisation, S0 = s0 N, eps = gam = 3.5):", flush=True)
    for region in ('ESP', 'ROK'):
        for s0 in (0.3, 0.6):
            off = fit_full(region, s0, False); on = fit_full(region, s0, True)
            print(f"    {region} s0 = {s0}:  off: chi2 {off[0]:.2f} Reff {off[1]:.4f} r {off[2]:.4f} | on: chi2 {on[0]:.2f} Reff {on[1]:.4f} r {on[2]:.4f} "
                  f"| dReff {100*(on[1]/off[1]-1):+.2f} %  dr {100*(on[2]/off[2]-1):+.2f} %", flush=True)
