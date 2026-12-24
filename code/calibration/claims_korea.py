"""SLIR calibration of the Korean NHIS claims series (2016-17).

Purpose: apply the pre-declared rule of 0_resumenes/propuesta_claims_corea.md.
The claims series has a true population denominator (per 100,000 residents),
so it is immune to the consultation-denominator concern of the sentinel ILI.
If its r falls inside the sentinel interval, the sentinel analysis is
validated and the kappa sensitivity becomes a measurement; if not, the
population-denominator series prevails.

Design decisions (from the stored plan and the workbook README):
  * Main analysis: RAW claims (not multiplied by sentinel positivity), window
    ISO 36/2016 to the trough at ISO 9/2017 (26 weeks) -- the spring wave is
    influenza B and sits after the trough. Unlike the raw sentinel ILI, the
    out-of-season claims baseline is ~0.2 % of the peak, so truncating does
    not leave a mixture behind (the objection to sensitivity F does not
    carry over); the residual baseline goes to `a`.
  * Windows 24 and 28 weeks as window sensitivity.
  * Sensitivity: claims x sentinel flu-A fraction on 40 weeks (aligned by ISO
    date; sentinel series starts one week earlier, at ISO 35/2016).
  * Noise: Poisson on episode counts plus the usual floor of 0.5 % of the
    peak. Counts are huge (427,883 at the peak), so sampling noise is tiny
    and phi will measure model discrepancy almost alone; intervals x phi as
    everywhere else.
  * Variant B: T_g = 4 d, eps = gam = 3.5 / week; wide seed box (1e-12).
"""
import os
import time
from multiprocessing import Pool

import numpy as np

import model as M
from joint_feasibility import Problem

POP = 51_185_094
TROUGH_WEEKS = 26           # ISO 36/2016 .. ISO 9/2017
WINDOWS = (24, 26, 28)
GRID = np.linspace(0.90, 1.10, 21)
SEEDS = range(7000, 7008)

BOX = (('Reff0', 0.5, 5.0, 'lin'), ('eps', 3.5, 3.5, 'lin'),
       ('gam', M.GAM_BOUNDS[0], M.GAM_BOUNDS[1], 'lin'),
       ('ell', 1e-12, 1e-3, 'log'), ('iota', 1e-12, 1e-3, 'log'),
       # a up to 50: the first run hit a = 5.000 exactly (a box inherited from
       # the per-1,000 sentinel series) -- rule R1: widen until non-binding
       ('a', 0.0, 50.0, 'lin'), ('Pi', 1e2, 1e6, 'log'))


def load_claims():
    """(iso_year, iso_week, episodes, rate per 100k) for the 52 season weeks."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', '..', 'data', 'ROK_NHIS_claims.txt')
    rows = [l.split() for l in open(path, encoding='utf-8') if not l.startswith('#')]
    yr = np.array([int(r[0]) for r in rows])
    wk = np.array([int(r[1]) for r in rows])
    n = np.array([int(r[2]) for r in rows], float)
    rate = np.array([float(r[4]) for r in rows])
    return yr, wk, n, rate


def series(n_weeks, fluA=False):
    """Data and sigma for the first n_weeks claims weeks (optionally x flu-A
    fraction from the sentinel virology, aligned by ISO week: the sentinel
    series starts at ISO 35/2016, one week before the claims series)."""
    yr, wk, n, rate = load_claims()
    y, cnt = rate[:n_weeks], n[:n_weeks]
    var = cnt * (1e5 / POP) ** 2                       # Poisson on counts
    if fluA:
        f = M.flu_a_fraction('ROK')[0][1:n_weeks + 1]
        nlab, alab = M.flu_a_counts('ROK')
        nlab = nlab[1:n_weeks + 1].astype(float)
        ft = (alab[1:n_weeks + 1] + 0.5) / (nlab + 1)
        var = f ** 2 * var + y ** 2 * ft * (1 - ft) / np.where(nlab > 0, nlab, 1)
        y = y * f
    sig = np.sqrt(var + (0.005 * y.max()) ** 2)
    return y, sig


def problem(n_weeks, y, sig, reff=None):
    box = tuple(('Reff0', reff, reff, 'lin') if (reff and b[0] == 'Reff0') else b
                for b in BOX)
    cfg = M.Config(region='ROK', n_weeks=n_weeks, weighting='none')
    return Problem(['ROK'], False, 3.5, {'ROK': sig},
                   cfg={'ROK': cfg}, data={'ROK': y}, box={'ROK': box})


def _fit(args):
    n_weeks, fluA, reff, sd = args
    y, sig = series(n_weeks, fluA)
    p = problem(n_weeks, y, sig, reff)
    z = p.fit(p.sweep(sd))
    th = p.thetas(z)['ROK'][0]
    cfg = M.Config(region='ROK', n_weeks=n_weeks, weighting='none')
    r = M.derived(th, cfg)['r_per_week'][0]
    return n_weeks, fluA, reff, float(np.sum(p.residual(z) ** 2)), th, r


if __name__ == '__main__':
    print("\nclaims_korea.py -- SLIR sobre los claims NHIS coreanos (variante B, T_g = 4 d)\n"
          + "-" * 96, flush=True)
    yr, wk, n, rate = load_claims()
    k = int(np.argmax(rate))
    print(f"  serie: 52 semanas ISO desde {yr[0]}-W{wk[0]}; pico {rate[k]:.1f} por 1e5 "
          f"en {yr[k]}-W{wk[k]}; base fuera de temporada ~{np.median(rate[-8:]):.2f}")

    # ---- fits: main window, window sensitivity, flu-A-weighted sensitivity --
    t0 = time.perf_counter()
    jobs = [(w, False, None, s) for w in WINDOWS for s in SEEDS]
    jobs += [(40, True, None, s) for s in SEEDS]
    with Pool(16) as pool:
        out = pool.map(_fit, jobs)
    best = {}
    for nw, fA, _, chi2, th, r in out:
        key = (nw, fA)
        if key not in best or chi2 < best[key][0]:
            best[key] = (chi2, th, r)
    print(f"  {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s")
    for (nw, fA), (chi2, th, r) in sorted(best.items()):
        n_, p_ = nw, 5
        phi = chi2 / (n_ - p_)
        tag = f"{nw} sem" + (" x fraccion A" if fA else "")
        print(f"    {tag:22s}: chi2 = {chi2:9.1f}  phi = {phi:7.1f}  Reff = {th[0]:.4f}  "
              f"r = {r:.4f}  a = {th[5]:.3f}  Pi = {th[6]:.3e}", flush=True)

    # ---- Reff profile on the main window --------------------------------------
    chi2_0, th_0, r_0 = best[(TROUGH_WEEKS, False)]
    t0 = time.perf_counter()
    jobs = [(TROUGH_WEEKS, False, th_0[0] * x, s) for x in GRID for s in range(7100, 7103)]
    with Pool(32) as pool:
        out = pool.map(_fit, jobs)
    pts = {}
    for _, _, reff, chi2, _, _ in out:
        pts[reff] = min(chi2, pts.get(reff, np.inf))
    reffs = np.array(sorted(pts)); chi2s = np.array([pts[x] for x in reffs])
    d = chi2s - chi2s.min()
    phi = chi2_0 / (TROUGH_WEEKS - 5)
    thr = 3.84 * phi
    ok = reffs[d <= thr]
    kk = 14.0 / 4.0
    r_of = lambda R: kk * (np.sqrt(R) - 1)
    print(f"  perfil Reff ({len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s), "
          f"umbral 3.84 x phi = {thr:.1f}:")
    print(f"    Reff = {th_0[0]:.4f}  IC95 x phi [{ok.min():.4f}, {ok.max():.4f}]")
    print(f"    r    = {r_0:.4f}  IC95 x phi [{r_of(ok.min()):.4f}, {r_of(ok.max()):.4f}]")
    print("    perfil (Reff : dchi2): " + "  ".join(f"{x:.3f}:{v:.0f}" for x, v in zip(reffs, d)))

    print("\n  referencia centinela (caja ancha, 4.9): r = 1.312 [1.215, 1.423]  "
          "Reff = 1.891 [1.815, 1.979]  pico ISO 51/2016")
