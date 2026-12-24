"""Spain-Korea, 2016-2017: the comparison on influenza-attributable ILI.

Decision of 28 August 2026: the comparison is made at national level, on
ILI x sentinel influenza-A positivity for both countries (WHO FluID/FluNet for
Spain; KDCA ILI + FluNet, which is the KDCA sentinel laboratory series, for
Korea). Korea keeps its full 53-week window: the weighting removes the spring
influenza-B wave, so no truncation is needed.

Stage 1  independent multi-start fit of each series on the Carrat box.
Stage 2  gamma profile -- fix gamma on a grid, refit the rest -- for Spain
         alone, Korea alone and the joint fit with (eps, gam) shared. Flat =
         the data do not see gamma; the ratio Reff_ROK/Reff_ESP along the
         profile is what survives if the levels do not.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np

import model as M
from joint_feasibility import Problem

CFG = {'ESP': M.Config(region='ESP', weighting='fluA'),
       'ROK': M.Config(region='ROK', n_weeks=53, weighting='fluA')}
DATA = {k: M.observed(c) for k, c in CFG.items()}
BOX = {
    'ESP': (('Reff0', 0.5, 5.0, 'lin'), ('eps', *M.EPS_BOUNDS, 'lin'),
            ('gam', M.GAM_BOUNDS[0], 21.0, 'lin'), ('ell', 1e-9, 1e-3, 'log'),
            ('iota', 1e-9, 1e-3, 'log'), ('a', 0.0, 20.0, 'lin'), ('Pi', 1e2, 1e5, 'log')),
    'ROK': (('Reff0', 0.5, 5.0, 'lin'), ('eps', *M.EPS_BOUNDS, 'lin'),
            ('gam', M.GAM_BOUNDS[0], 21.0, 'lin'), ('ell', 1e-9, 1e-3, 'log'),
            ('iota', 1e-9, 1e-3, 'log'), ('a', 0.0, 5.0, 'lin'), ('Pi', 1e1, 1e5, 'log')),
}
GAMMA_GRID = (7 / 3, 3.0, 4.0, 5.0, 7.0, 10.0, 14.0, 21.0)


def carrat_box(box):
    return tuple(('gam', M.GAM_BOUNDS[0], M.GAM_BOUNDS[1], 'lin') if b[0] == 'gam' else b
                 for b in box)


def _job(args):
    tag, regions, shared, gamma, scale, seed, boxes = args
    p = Problem(regions, shared, gamma, scale, cfg=CFG, data=DATA, box=boxes)
    return tag, gamma, p.report(p.fit(p.sweep(seed)))


def labels(region):
    wk, yr, _ = M.load_esp() if region == 'ESP' else M.load_rok()
    return [f"{w}/{y % 100:02d}" for w, y in zip(wk, yr)]


if __name__ == '__main__':
    print("\nspain_korea.py -- Espana y Corea, ILI x positividad A centinela\n" + "-" * 100, flush=True)

    # ---- Stage 1: individual fits, Carrat box --------------------------------
    boxes1 = {k: carrat_box(b) for k, b in BOX.items()}
    jobs = [(r, [r], False, None, None, s, boxes1) for r in CFG for s in range(3000, 3016)]
    t0 = time.perf_counter()
    with Pool(32) as pool:
        out = pool.map(_job, jobs)
    print(f"  etapa 1: {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n")
    best1, scale = {}, {}
    for tag, _, rep in out:
        if tag not in best1 or rep['chi2_per_point'] < best1[tag]['chi2_per_point']:
            best1[tag] = rep
    errs = {tag: sorted(rep['chi2_per_point'] for t, _, rep in out if t == tag) for tag in CFG}
    for r in CFG:
        b = best1[r]; t = b[f'theta_{r}']; d = DATA[r]; lab = labels(r)
        scale[r] = b[f'rmse_{r}']
        n_ok = sum(1 for e in errs[r] if e <= errs[r][0] * 1.0001)
        print(f"  {r}: n = {CFG[r].n_weeks}, RMSE {scale[r]:.4f} ({100*scale[r]/d.max():.1f} % del pico), "
              f"{n_ok}/16 arranques dentro del 0,01 %")
        print(f"       pico dato {d.max():.1f} en {lab[int(d.argmax())]}, pico modelo en {lab[b[f'peak_week_{r}']]}")
        print(f"       r = {b[f'r_{r}']:.4f} sem^-1 (T2 = {7*np.log(2)/b[f'r_{r}']:.2f} d)   "
              f"Reff = {t[0]:.4f}  eps = {t[1]:.3f}  gam = {t[2]:.3f}  T_g = {7*(1/t[1]+1/t[2]):.2f} d   "
              f"a = {t[5]:.3f}  Pi = {t[6]:.0f}")
        dd = M.derived(t, CFG[r])
        print(f"       ataque sobre susceptibles c(T) = {100*dd['attack_rate_susceptible'][0]:.2f} %")
        y = M.simulate(t, CFG[r])[0]
        print("       dato/modelo:", "  ".join(f"{lab[i]} {d[i]:.1f}/{y[i]:.1f}" for i in range(len(d)) if d[i] > 0.05 * d.max()))
        print(flush=True)

    # ---- Stage 2: gamma profiles ---------------------------------------------
    jobs = []
    for g in GAMMA_GRID:
        for s in range(4000, 4008):
            jobs.append(('ESP', ['ESP'], False, g, {'ESP': scale['ESP']}, s, BOX))
            jobs.append(('ROK', ['ROK'], False, g, {'ROK': scale['ROK']}, s, BOX))
            jobs.append(('JOINT', ['ESP', 'ROK'], True, g, dict(scale), s, BOX))
    t0 = time.perf_counter()
    with Pool(64) as pool:
        out = pool.map(_job, jobs)
    print(f"  etapa 2: {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n")
    best = {}
    for tag, g, rep in out:
        if (tag, g) not in best or rep['chi2_per_point'] < best[(tag, g)]['chi2_per_point']:
            best[(tag, g)] = rep

    print("  PERFIL SOBRE gamma (chi2/punto normalizado por el RMSE individual; 1,000 = mejor ajuste individual)\n")
    hdr = (f"  {'gamma':>6} {'1/gam d':>8} | {'ESP sola':>9} {'eps':>6} {'T_g':>6} {'Reff':>7} | "
           f"{'ROK sola':>9} {'eps':>6} {'T_g':>6} {'Reff':>7} | "
           f"{'CONJUNTO':>9} {'eps':>6} {'T_g':>6} {'ReffESP':>8} {'ReffROK':>8} {'ROK/ESP':>8} {'rmseESP':>8} {'rmseROK':>8}")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for g in GAMMA_GRID:
        e, k, j = best[('ESP', g)], best[('ROK', g)], best[('JOINT', g)]
        print(f"  {g:6.2f} {7/g:8.2f} | {e['chi2_per_point']:9.4f} {e['eps']:6.2f} {e['Tg_days']:6.2f} {e['Reff_ESP']:7.4f} | "
              f"{k['chi2_per_point']:9.4f} {k['eps']:6.2f} {k['Tg_days']:6.2f} {k['Reff_ROK']:7.4f} | "
              f"{j['chi2_per_point']:9.4f} {j['eps']:6.2f} {j['Tg_days']:6.2f} {j['Reff_ESP']:8.4f} {j['Reff_ROK']:8.4f} "
              f"{j['Reff_ROK']/j['Reff_ESP']:8.4f} {j['rmse_ESP']:8.4f} {j['rmse_ROK']:8.4f}")
    print(f"\n  RMSE individuales de referencia: ESP {scale['ESP']:.4f}, ROK {scale['ROK']:.4f}")
    np.save('spain_korea_stage1.npy', {r: best1[r][f'theta_{r}'] for r in CFG}, allow_pickle=True)
