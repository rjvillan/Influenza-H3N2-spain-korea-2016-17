"""Uncertainty on r and Reff(0), Spain and Korea, variant B (T_g = 4 d fixed).

Noise model, declared:
    sigma_k^2 = ILI_k^2 Var(f_k) + f_k^2 Var(ILI_k) + floor^2
    Var(f_k)   = f~(1-f~)/n_k,  f~ = (A_k + 1/2)/(n_k + 1)         (binomial)
    Var(ILI_k) = ILI_k^2 / cases_k   for Spain (Poisson on sentinel cases)
               = (REL_ROK * ILI_k)^2 for Korea (numerator not published: assumed)
    floor      = 0.005 * peak

Outputs per country:
  1. weighted fit, chi2_min, dispersion phi = chi2_min / (n - p)
  2. profile of chi2 over Reff (= over r, since T_g is fixed): 95% intervals with
     the nominal threshold 3.84 and with the phi-inflated one 3.84*phi
  3. parametric bootstrap (B replicates): A_k* ~ Binomial(n_k, f~_k), Spain
     cases* ~ Poisson, Korea ILI* with the assumed relative error; refit from the
     optimum; sampling-only distribution of r and Reff
"""
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

import model as M
from joint_feasibility import Problem
from spain_korea import CFG, BOX, carrat_box

REL_ROK = 0.03
EPS_C = GAM_C = 3.5
N_BOOT = 200
PROFILE_PTS = np.linspace(0.90, 1.10, 15)


def base_series(region):
    """Return (ILI, f_tilde, n, cases_or_None) for the region, plus data y = ILI*f."""
    cfg = CFG[region]
    raw = replace(cfg, weighting='none')
    ili = M.observed(raw)
    n, a = M.flu_a_counts(region)
    n, a = n[:cfg.n_weeks], a[:cfg.n_weeks]
    f = a / np.where(n > 0, n, 1)
    ft = (a + 0.5) / (n + 1)
    cases = M.load_esp_counts()[0] if region == 'ESP' else None
    return ili, f, ft, n, cases


def sigma(region):
    ili, f, ft, n, cases = base_series(region)
    y = ili * f
    var_f = ft * (1 - ft) / np.where(n > 0, n, 1)
    var_ili = ili ** 2 / np.maximum(cases, 1) if cases is not None else (REL_ROK * ili) ** 2
    return np.sqrt(ili ** 2 * var_f + f ** 2 * var_ili + (0.005 * y.max()) ** 2)


def fixed_box(region, reff=None):
    bx = carrat_box(BOX[region])
    out = []
    for b in bx:
        if b[0] == 'eps':
            out.append(('eps', EPS_C, EPS_C, 'lin'))
        elif b[0] == 'Reff0' and reff is not None:
            out.append(('Reff0', reff, reff, 'lin'))
        else:
            out.append(b)
    return tuple(out)


def make_problem(region, data, reff=None):
    return Problem([region], False, GAM_C, {region: SIG[region]},
                   cfg={region: CFG[region]}, data={region: data}, box={region: fixed_box(region, reff)})


SIG = {r: sigma(r) for r in CFG}
DATA = {r: M.observed(CFG[r]) for r in CFG}


def _fit(args):
    region, seed = args
    p = make_problem(region, DATA[region])
    z = p.fit(p.sweep(seed))
    return region, z, p.report(z)


def _profile(args):
    region, reff, seed = args
    p = make_problem(region, DATA[region], reff)
    z = p.fit(p.sweep(seed))
    return region, reff, float(np.sum(p.residual(z) ** 2))


def _boot(args):
    region, b, z0 = args
    rng = np.random.default_rng(10_000 + b)
    ili, f, ft, n, cases = base_series(region)
    a_star = rng.binomial(n.astype(int), ft)
    f_star = a_star / np.where(n > 0, n, 1)
    if cases is not None:
        ili_star = ili * rng.poisson(cases) / np.maximum(cases, 1)
    else:
        ili_star = ili * (1 + REL_ROK * rng.standard_normal(len(ili)))
    y_star = ili_star * f_star
    p = make_problem(region, y_star)
    z = p.fit(z0)                                    # local refit from the optimum
    rep = p.report(z)
    return region, rep[f'r_{region}'], rep[f'Reff_{region}']


if __name__ == '__main__':
    print("\nnoise.py -- incertidumbre de r y Reff(0), variante B\n" + "-" * 90, flush=True)
    for r in CFG:
        print(f"  {r}: sigma relativa mediana en la onda (y > 10 % del pico): "
              f"{100*np.median((SIG[r]/np.maximum(DATA[r],1e-9))[DATA[r] > 0.1*DATA[r].max()]):.1f} %")

    # 1. weighted fit
    t0 = time.perf_counter()
    with Pool(16) as pool:
        out = pool.map(_fit, [(r, s) for r in CFG for s in range(6000, 6008)])
    best = {}
    for r, z, rep in out:
        if r not in best or rep['chi2_per_point'] < best[r][1]['chi2_per_point']:
            best[r] = (z, rep)
    print(f"  ajuste ponderado: 16 ajustes en {time.perf_counter()-t0:.0f} s")
    phi = {}
    for r in CFG:
        z, rep = best[r]; n = CFG[r].n_weeks; p_ = 5
        chi2 = rep['chi2_per_point'] * n
        phi[r] = chi2 / (n - p_)
        print(f"    {r}: chi2_min = {chi2:.1f} con n - p = {n-p_}  ->  phi = {phi[r]:.2f}   "
              f"r = {rep[f'r_{r}']:.4f}  Reff = {rep[f'Reff_{r}']:.4f}  RMSE sin pesos = {rep[f'rmse_{r}']:.4f}", flush=True)

    # 2. profile over Reff
    t0 = time.perf_counter()
    jobs = [(r, best[r][1][f'Reff_{r}'] * x, s) for r in CFG for x in PROFILE_PTS for s in range(6100, 6103)]
    with Pool(64) as pool:
        out = pool.map(_profile, jobs)
    print(f"  perfiles: {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s")
    for r in CFG:
        pts = {}
        for rr, reff, chi2 in out:
            if rr == r:
                pts[reff] = min(chi2, pts.get(reff, np.inf))
        reffs = np.array(sorted(pts)); chi2 = np.array([pts[k] for k in reffs])
        d = chi2 - chi2.min()
        def ci(thr):
            ok = reffs[d <= thr]
            return ok.min(), ok.max()
        lo1, hi1 = ci(3.84); lo2, hi2 = ci(3.84 * phi[r])
        k = 14.0 / 4.0
        r_of = lambda R: k * (np.sqrt(R) - 1)          # Euler-Lotka inverted, eps = gam = k
        print(f"    {r}: Reff 95 % nominal [{lo1:.3f}, {hi1:.3f}]  inflado x phi [{lo2:.3f}, {hi2:.3f}]"
              f"   ->  r nominal [{r_of(lo1):.3f}, {r_of(hi1):.3f}]  inflado [{r_of(lo2):.3f}, {r_of(hi2):.3f}]")
        print("       perfil (Reff/Reff_opt : delta chi2): " + "  ".join(f"{x:.2f}:{v:.1f}" for x, v in zip(PROFILE_PTS, d)), flush=True)

    # 3. parametric bootstrap
    t0 = time.perf_counter()
    jobs = [(r, b, best[r][0]) for r in CFG for b in range(N_BOOT)]
    with Pool(64) as pool:
        out = pool.map(_boot, jobs)
    print(f"  bootstrap: {len(jobs)} reajustes en {time.perf_counter()-t0:.0f} s")
    for r in CFG:
        rs = np.array([x[1] for x in out if x[0] == r]); Rs = np.array([x[2] for x in out if x[0] == r])
        rs, Rs = rs[np.isfinite(rs)], Rs[np.isfinite(Rs)]
        print(f"    {r}: r = {np.median(rs):.4f} [{np.percentile(rs,2.5):.4f}, {np.percentile(rs,97.5):.4f}]   "
              f"Reff = {np.median(Rs):.4f} [{np.percentile(Rs,2.5):.4f}, {np.percentile(Rs,97.5):.4f}]   ({len(rs)} replicas)")
    rE = np.array([x[1] for x in out if x[0] == 'ESP']); rK = np.array([x[1] for x in out if x[0] == 'ROK'])
    RE = np.array([x[2] for x in out if x[0] == 'ESP']); RK = np.array([x[2] for x in out if x[0] == 'ROK'])
    m = min(len(rE), len(rK))
    ratio_r = rK[:m] / rE[:m]; ratio_R = RK[:m] / RE[:m]
    print(f"    cociente ROK/ESP:  r {np.median(ratio_r):.3f} [{np.percentile(ratio_r,2.5):.3f}, {np.percentile(ratio_r,97.5):.3f}]   "
          f"Reff {np.median(ratio_R):.3f} [{np.percentile(ratio_R,2.5):.3f}, {np.percentile(ratio_R,97.5):.3f}]")
